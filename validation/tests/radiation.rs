//! Steady radiation to the surroundings against exact solutions.
//!
//! Temperature errors are relative to the range of the temperature in the body, never to its absolute value, and errors
//! of heat flows to the heat that enters.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::{BTreeMap, BTreeSet};

use thermo_fem::linsolve::{ConjugateGradients, SparseCholesky};
use thermo_fem::material::{Conductivity, Orientation};
use thermo_fem::mesh::{Mesh, MeshData};
use thermo_fem::thermal::{
    ConductionModel, HeatBalance, STEFAN_BOLTZMANN, SteadyConduction, SteadyTemperature, ThermalLoads, Value,
};
use validation::meshes::{Degree, add_part, ball, block, distorted_grid, divide};
use validation::quadrature::l2_error;

type Vector = [f64; 3];

/// Error of exactly representable solutions: precision of the direct solver with margin.
const SOLVER_PRECISION: f64 = 1e-10;
/// Largest imbalance of the heat flows relative to the total inflow.
const BALANCE: f64 = 1e-9;

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];
const FACES: [(&str, usize, f64); 6] =
    [("x0", 0, -1.0), ("x1", 0, 1.0), ("y0", 1, -1.0), ("y1", 1, 1.0), ("z0", 2, -1.0), ("z1", 2, 1.0)];

fn named<'a, T>(pairs: impl IntoIterator<Item = (&'a str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

fn names<const N: usize>(names: [&str; N]) -> BTreeSet<String> {
    names.map(str::to_owned).into()
}

fn isotropic(value: f64) -> Conductivity {
    Conductivity::isotropic(value).expect("positive")
}

fn short(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>().join(", ")
}

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |a: f64, b| if b.is_nan() { b } else { a.max(b.abs()) })
}

fn solve(mesh: &Mesh, model: &ConductionModel, loads: &ThermalLoads<'_>, case: &str) -> SteadyTemperature {
    let problem = SteadyConduction::new(mesh, model, &SparseCholesky).expect("valid model");
    problem.solve(loads).unwrap_or_else(|error| panic!("{case}: {error}"))
}

/// Largest difference in K at the nodes of every element from `exact`, a function of the region and the position.
fn largest_error(mesh: &Mesh, values: &[f64], exact: impl Fn(usize, Vector) -> f64) -> f64 {
    assert_eq!(values.len(), mesh.nodes().len(), "one value per node");
    largest((0..mesh.elements().len()).flat_map(|e| {
        let (exact, region) = (&exact, mesh.element_regions()[e]);
        mesh.elements().nodes(e).iter().map(move |&n| values[n] - exact(region, mesh.nodes()[n]))
    }))
}

/// Net flux in W/m² into a surface at the temperature `t`.
fn radiation(emissivity: f64, surroundings: f64, t: f64) -> f64 {
    emissivity * STEFAN_BOLTZMANN * (surroundings.powi(4) - t.powi(4))
}

/// Derivative of the flux out of a surface with respect to its temperature `t`, in W/(m² K).
fn film(emissivity: f64, t: f64) -> f64 {
    4.0 * emissivity * STEFAN_BOLTZMANN * t.powi(3)
}

/// Rounding in temperatures around `t` in K that vary by `range` and whose level only the film coefficient `h` holds.
///
/// Conduction sees only the differences of temperature. For elements of the size `ℓ`, the equation of a node contains terms of the size
/// `k ℓ range`. They cancel up to some units of `ε k ℓ range`, and the heat lost by this changes the level through the film `h ℓ²`. The
/// result itself is absolute and rounded to units of `ε t`. So the error is a multiple of `ε (t + range (1 + k / (h ℓ)))`. A
/// calculation with absolute temperatures, or relative to one far from the solution, has the much larger error `ε t k / (h ℓ)`.
fn rounding(t: f64, range: f64, k: f64, cell: f64, h: f64) -> f64 {
    16.0 * f64::EPSILON * (t + range * (1.0 + k / (h * cell)))
}

const CELL: f64 = 0.01;
const LENGTH: f64 = 0.05;
/// Cross-section of the walls in m².
const SECTION: f64 = 4e-4;

/// Wall of 50 x 20 x 20 mm in cells of 10 mm. Elements are distorted, but nodes at the coordinates `flat` stay in their plane.
fn wall(degree: Degree, flat: &[f64]) -> MeshData {
    let x = [0.0, 0.01, 0.02, 0.03, 0.04, LENGTH];
    let y = [0.0, 0.01, 0.02];
    distorted_grid(degree, [&x, &y, &y], 0.15, flat)
}

/// Bar of NAFEMS T2: 0.1 m, k = 55.6 W/(m K), 1000 K at one end and radiation to 300 K at the other one, with ε = 0.98 and the
/// Stefan-Boltzmann constant 5.67e-8 W/(m² K⁴). The product of both is kept with the more precise constant of the library.
const T2_EMISSIVITY: f64 = 0.98 * 5.67e-8 / STEFAN_BOLTZMANN;
const T2_LINK: f64 = 55.6 / 0.1;

/// Temperature of the radiating end: the root of `k / L (T_0 - T) = ε σ (T⁴ - T_s⁴)`, whose left side falls and whose right side
/// rises with `T`.
fn t2_exact(hot: f64, surroundings: f64) -> f64 {
    let (mut low, mut high) = (surroundings.min(hot), surroundings.max(hot));
    for _ in 0..100 {
        let middle = 0.5 * (low + high);
        if T2_LINK * (hot - middle) + radiation(T2_EMISSIVITY, surroundings, middle) > 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

fn t2_problem(degree: Degree) -> (Mesh, ConductionModel) {
    let mesh = Mesh::new(block(degree, [0.1, 0.02, 0.02], [5, 2, 2], 0.15)).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(55.6))]),
        emissivities: named([("x1", T2_EMISSIVITY)]),
        prescribed: names(["x0"]),
        ..Default::default()
    };
    (mesh, model)
}

fn t2_loads(hot: f64, surroundings: f64) -> ThermalLoads<'static> {
    ThermalLoads {
        temperatures: named([("x0", Value::Uniform(hot))]),
        surroundings: named([("x1", Value::Uniform(surroundings))]),
        ..Default::default()
    }
}

/// The published target is 927 K, the exact value 927.008 K. The temperature is linear along the bar, so every mesh gives the
/// exact value up to rounding.
#[test]
fn nafems_t2_within_a_hundredth_of_a_kelvin() {
    let exact = t2_exact(1000.0, 300.0);
    assert!((exact - 927.008).abs() < 5e-4, "{exact}");
    let flux = T2_LINK * (1000.0 - exact);
    assert!((flux + radiation(T2_EMISSIVITY, 300.0, exact)).abs() < 1e-9 * flux);
    for degree in DEGREES {
        let (mesh, model) = t2_problem(degree);
        let found = solve(&mesh, &model, &t2_loads(1000.0, 300.0), "T2");
        let at_end = |n: &usize| mesh.nodes()[*n][0] == 0.1;
        let end = largest((0..mesh.nodes().len()).filter(at_end).map(|n| found.values[n] - 927.008));
        let error = largest_error(&mesh, &found.values, |_, x| 1000.0 + (exact - 1000.0) * x[0] / 0.1);
        let heat = flux * SECTION;
        println!("{degree:?}: end {end:.1e} K from 927.008 K, field {error:.1e} K, {:?}", found.corrections);
        assert!(end <= 0.01, "{degree:?}: {end} K from the exact value");
        assert!(error <= SOLVER_PRECISION * (1000.0 - exact), "{degree:?}: {error:e} K");
        assert!((found.heat.radiation["x1"] / heat + 1.0).abs() <= BALANCE, "{degree:?}: {:?}", found.heat);
        assert!((found.heat.prescribed["x0"] / heat - 1.0).abs() <= BALANCE, "{degree:?}: {:?}", found.heat);
    }
}

/// Derivative of T2: with `h = 4 ε σ T³` at the radiating end, changes `a` of the hot end and `s` of the surroundings change
/// the temperature there by
///
/// ```text
/// b = (k / L a + 4 ε σ T_s³ s) / (k / L + h) ,
/// ```
///
/// and linearly in between. The heat through the bar changes by `k / L (a - b)`.
#[test]
fn response_of_nafems_t2() {
    let end = t2_exact(1000.0, 300.0);
    for degree in DEGREES {
        let (mesh, model) = t2_problem(degree);
        let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let loads = t2_loads(1000.0, 300.0);
        let state = problem.solve(&loads).expect("valid loads");
        for (a, s) in [(1.0, 0.0), (0.0, 1.0), (-3.0, 20.0)] {
            let into = film(T2_EMISSIVITY, 300.0) * s;
            let b = (T2_LINK * a + into) / (T2_LINK + film(T2_EMISSIVITY, end));
            let found = problem.respond(&loads, &state.values, &t2_loads(a, s)).expect("valid change");
            let error = largest_error(&mesh, &found.values, |_, x| a + (b - a) * x[0] / 0.1);
            let scale = a.abs().max(b.abs());
            println!("{degree:?}, {a}, {s}: {b} K, error {:.1e}", error / scale);
            assert!(error <= SOLVER_PRECISION * scale, "{degree:?}, {a}, {s}: {error:e} K");
            let heat = T2_LINK * (a - b) * SECTION;
            // The heat is a small difference of large numbers if the end follows the change closely.
            let limit = SOLVER_PRECISION * T2_LINK * scale * SECTION;
            assert!((found.heat.prescribed["x0"] - heat).abs() <= limit, "{degree:?}: {:?}", found.heat);
            assert!((found.heat.radiation["x1"] + heat).abs() <= limit, "{degree:?}: {:?}", found.heat);
        }
    }
}

/// Wall between two radiating ends, with nothing else to hold it. The heat flux `q` along x and the colder surroundings `T_2` give
/// everything else in closed form:
///
/// ```text
/// T_b⁴ = T_2⁴ + q / (ε_2 σ) ,   T_a = T_b + q L / k ,   T_1⁴ = T_a⁴ + q / (ε_1 σ) .
/// ```
///
/// The cases reach from surroundings of 4 K to 5600 K, and from insulation to copper. A start at some mean of the surroundings
/// is far from many of these solutions.
#[test]
fn wall_between_two_surroundings() {
    let emissivities = [0.05, 0.9];
    let mut steps = 0;
    for degree in DEGREES {
        let mesh = Mesh::new(wall(degree, &[])).expect("valid mesh");
        for (flux, cold, k) in [1e-2, 1e2, 1e5]
            .iter()
            .flat_map(|&q| [4.0, 293.15, 3000.0].map(|cold| (q, cold)))
            .flat_map(|(q, cold)| [0.02, 15.0, 400.0].map(|k| (q, cold, k)))
            .filter(|(q, _, k)| q * LENGTH / k <= 5000.0)
        {
            let case = format!("{degree:?}, {flux} W/m², {cold} K, {k} W/(m K)");
            let [e1, e2] = emissivities;
            let above = |t: f64, e: f64| (t.powi(4) + flux / (e * STEFAN_BOLTZMANN)).sqrt().sqrt();
            let end = above(cold, e2);
            let start = end + flux * LENGTH / k;
            let hot = above(start, e1);
            let model = ConductionModel {
                conductivities: named([("body", isotropic(k))]),
                emissivities: named([("x0", e1), ("x1", e2)]),
                ..Default::default()
            };
            let loads = ThermalLoads {
                surroundings: named([("x0", Value::Uniform(hot)), ("x1", Value::Uniform(cold))]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads, &case);
            let error = largest_error(&mesh, &found.values, |_, x| start + (end - start) * x[0] / LENGTH);
            let h = film(e1, start) + film(e2, end);
            let limit = SOLVER_PRECISION * (start - end) + rounding(hot, start - end, k, CELL, h);
            println!(
                "{case}: {hot:.1} | {start:.1} {end:.1} K, error {error:.1e} of {limit:.1e} K, {} steps",
                found.corrections.len()
            );
            assert!(error <= limit, "{case}: {error:e} K");
            let uncertain = h * limit + 16.0 * f64::EPSILON * STEFAN_BOLTZMANN * hot.powi(4);
            for (name, expected) in [("x0", flux), ("x1", -flux)] {
                let difference = (found.heat.radiation[name] / SECTION - expected).abs();
                assert!(difference <= BALANCE * flux + uncertain, "{case}: {name} {difference:e} W/m²");
            }
            steps = steps.max(found.corrections.len());
        }
    }
    println!("at most {steps} steps");
}

/// Slab with the uniform source `Q`, insulated at x = 0 and radiating at x = L:
///
/// ```text
/// T = T_b + Q (L² - x²) / (2 k) ,   T_b⁴ = T_s⁴ + Q L / (ε σ) .
/// ```
///
/// Quadratic elements contain this field. The strongest source brings the surface to 11 500 K.
#[test]
fn slab_with_sources_of_any_strength() {
    const K: f64 = 300.0;
    let mesh = Mesh::new(wall(Degree::Quadratic, &[])).expect("valid mesh");
    let model = |emissivity| ConductionModel {
        conductivities: named([("body", isotropic(K))]),
        emissivities: named([("x1", emissivity)]),
        ..Default::default()
    };
    for emissivity in [0.1, 1.0] {
        let model = model(emissivity);
        let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        for surroundings in [4.0_f64, 293.15, 2000.0] {
            for flux in [1e-3, 1.0, 1e3, 1e6, 1e8] {
                let case = format!("ε = {emissivity}, {surroundings} K, {flux} W/m²");
                let source = flux / LENGTH;
                let end = (surroundings.powi(4) + flux / (emissivity * STEFAN_BOLTZMANN)).sqrt().sqrt();
                let centre = end + flux * LENGTH / (2.0 * K);
                let loads = ThermalLoads {
                    surroundings: named([("x1", Value::Uniform(surroundings))]),
                    sources: named([("body", Value::Uniform(source))]),
                    ..Default::default()
                };
                let found = problem.solve(&loads).unwrap_or_else(|error| panic!("{case}: {error}"));
                let error = largest_error(&mesh, &found.values, |_, x| {
                    end + source * (LENGTH * LENGTH - x[0] * x[0]) / (2.0 * K)
                });
                let uncertain = rounding(centre, centre - end, K, CELL, film(emissivity, end));
                let limit = SOLVER_PRECISION * (centre - end) + uncertain;
                println!(
                    "{case}: {end:.1} K, error {error:.1e} of {limit:.1e} K, {} steps",
                    found.corrections.len()
                );
                assert!(error <= limit, "{case}: {error:e} K");
                let (imbalance, inflow) = (found.heat.net_flow(), found.heat.total_inflow());
                // The heat that rounding of the temperature can hide.
                let uncertain = uncertain * film(emissivity, end) * SECTION;
                assert!(imbalance.abs() <= BALANCE * inflow + uncertain, "{case}: {imbalance:e} W");
            }
        }
    }
}

/// A wall that receives 1 MW/m² at x = L, where it radiates with an emissivity of 1e-4 only, while the end at x = 0 has 1 and emits nearly
/// nothing because hardly any heat gets there. The temperatures `a` at x = 0 and `b` at x = L follow from
///
/// ```text
/// k (b - a) / L = ε₀ σ (a⁴ - T_s⁴) = q - ε₁ σ (b⁴ - T_s⁴) .
/// ```
///
/// The hot end has 20 000 K, but no uniform temperature tells that beforehand. From one at which both ends together would emit the heat, 2000 K,
/// the first step of Newton's method alone is `q / (4 ε₁ σ T³)`, 5e6 K. From there each step divides the temperature by 4/3 only, which
/// takes 19 steps to come back. A step control must do better.
#[test]
fn heat_entering_a_weakly_emitting_surface() {
    const K: f64 = 0.02;
    const FLUX: f64 = 1e6;
    const WEAK: f64 = 1e-4;
    const SURROUNDINGS: f64 = 293.15;
    // `b` by bisection: with `a` from the second equation, the heat conducted increases with `b`, the heat left over decreases.
    let far = |b: f64| {
        (SURROUNDINGS.powi(4) + FLUX / STEFAN_BOLTZMANN + WEAK * (SURROUNDINGS.powi(4) - b.powi(4)))
            .sqrt()
            .sqrt()
    };
    let surplus = |b: f64| K * (b - far(b)) / LENGTH - radiation(-1.0, SURROUNDINGS, far(b));
    let [mut low, mut high] =
        [SURROUNDINGS, (SURROUNDINGS.powi(4) + FLUX / (WEAK * STEFAN_BOLTZMANN)).sqrt().sqrt()];
    for _ in 0..200 {
        let middle = low.midpoint(high);
        if surplus(middle) < 0.0 { low = middle } else { high = middle }
    }
    let [a, b] = [far(low), low];
    for degree in DEGREES {
        let mesh = Mesh::new(wall(degree, &[])).expect("valid mesh");
        let model = ConductionModel {
            conductivities: named([("body", isotropic(K))]),
            emissivities: named([("x0", 1.0), ("x1", WEAK)]),
            ..Default::default()
        };
        let both = || named([("x0", Value::Uniform(SURROUNDINGS)), ("x1", Value::Uniform(SURROUNDINGS))]);
        let loads = ThermalLoads {
            surroundings: both(),
            fluxes: named([("x1", Value::Uniform(FLUX))]),
            ..Default::default()
        };
        let case = format!("{degree:?}");
        let found = solve(&mesh, &model, &loads, &case);
        let error = largest_error(&mesh, &found.values, |_, x| a + (b - a) * x[0] / LENGTH);
        println!("{case}: {a:.1} to {b:.1} K, error {error:.1e} K, {}", short(&found.corrections));
        // The bisection determines `a` from a small difference of large flows.
        assert!(error <= 1e-8 * (b - a), "{case}: {error:e} K");
        assert!(found.corrections.len() <= 15, "{case}: {}", short(&found.corrections));
        // No temperature on the way is far above the solution.
        assert!(
            largest(found.corrections.iter().copied()) < 3.0 * b,
            "{case}: {}",
            short(&found.corrections)
        );
    }
}

/// The small differences of precision instruments: a wall heated through x = 0 that ends up `d` above its surroundings of
/// 293.15 K at the radiating end. The flux is
///
/// ```text
/// q = ε σ ((T_s + d)⁴ - T_s⁴) = ε σ d (4 T_s³ + 6 T_s² d + 4 T_s d² + d³) ,
/// ```
///
/// without a difference of large numbers. Copper with ε = 0.1 has `k / (h ℓ)` = 7e4, so rounding of the absolute temperature would cost
/// `ε T` times this number, 4.6e-9 K or 5e-7 of the difference per unit. The limit of 1e-8 therefore needs a calculation with differences
/// of temperature. Heat flows have the same relative precision.
#[test]
fn small_differences_keep_their_accuracy() {
    const SURROUNDINGS: f64 = 293.15;
    const EMISSIVITY: f64 = 0.1;
    for degree in DEGREES {
        let mesh = Mesh::new(wall(degree, &[])).expect("valid mesh");
        for (k, difference, held) in
            [(400.0, 0.01, false), (400.0, 1.0, false), (0.5, 0.01, false), (0.5, 0.01, true)]
        {
            let case = format!("{degree:?}, k = {k}, {difference} K, held: {held}");
            let t = SURROUNDINGS;
            let d = (t + difference) - t;
            let cubic = 4.0 * t.powi(3) + 6.0 * t * t * d + 4.0 * t * d * d + d.powi(3);
            let flux = EMISSIVITY * STEFAN_BOLTZMANN * d * cubic;
            let start = SURROUNDINGS + (d + flux * LENGTH / k);
            let model = ConductionModel {
                conductivities: named([("body", isotropic(k))]),
                emissivities: named([("x1", EMISSIVITY)]),
                prescribed: if held { names(["x0"]) } else { BTreeSet::new() },
                ..Default::default()
            };
            let value = |value| named([("x0", Value::Uniform(value))]);
            let loads = ThermalLoads {
                surroundings: named([("x1", Value::Uniform(SURROUNDINGS))]),
                temperatures: if held { value(start) } else { BTreeMap::new() },
                fluxes: if held { BTreeMap::new() } else { value(flux) },
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads, &case);
            let above = |x: Vector| d + flux * (LENGTH - x[0]) / k;
            let error =
                largest(found.values.iter().zip(mesh.nodes()).map(|(t, &x)| (t - SURROUNDINGS) - above(x)));
            let radiated = -found.heat.radiation["x1"] / SECTION;
            println!("{case}: {:.1e} of the difference, heat {:.1e}", error / d, radiated / flux - 1.0);
            // The values as returned are absolute, so a few units of `ε T` remain.
            assert!(error <= 1e-8 * d + 4.0 * f64::EPSILON * SURROUNDINGS, "{case}: {error:e} K");
            assert!((radiated / flux - 1.0).abs() <= 1e-8, "{case}: {radiated} instead of {flux} W/m²");
        }
    }
}

/// Copper strip of 100 x 20 x 1 mm that receives 10 W/m² at one narrow end and radiates with ε = 0.02 at the other one, the only
/// thing that fixes its temperature. The temperature is linear, with `T_b⁴ = T_s⁴ + q / (ε σ)`.
///
/// The film `h = 4 ε σ T³` = 0.13 W/(m² K) on 20 mm² conducts 2.6e-6 W/K, while cells of 10 x 10 x 1 mm conduct `k a² / t` = 40 W/K through
/// their thickness. Relative to the solution, whose range is 2.5 mK, rounding multiplied by the ratio 1.5e7 stays below 2e-10 K; some units of
/// `ε T` would become 1.7e-5 K. Near 4 K the film is even weaker
/// by a factor of 4e5, so a start with this temperature gives a matrix that cannot be told from a singular one.
#[test]
fn thin_strip_held_by_weak_radiation() {
    const K: f64 = 400.0;
    const EMISSIVITY: f64 = 0.02;
    const FLUX: f64 = 10.0;
    for degree in DEGREES {
        for surroundings in [4.0_f64, 293.15] {
            let mesh = Mesh::new(block(degree, [0.1, 0.02, 0.001], [10, 2, 1], 0.1)).expect("valid mesh");
            let model = ConductionModel {
                conductivities: named([("body", isotropic(K))]),
                emissivities: named([("x1", EMISSIVITY)]),
                ..Default::default()
            };
            let loads = ThermalLoads {
                surroundings: named([("x1", Value::Uniform(surroundings))]),
                fluxes: named([("x0", Value::Uniform(FLUX))]),
                ..Default::default()
            };
            let case = format!("{degree:?}, {surroundings} K");
            let found = solve(&mesh, &model, &loads, &case);
            let end = (surroundings.powi(4) + FLUX / (EMISSIVITY * STEFAN_BOLTZMANN)).sqrt().sqrt();
            let exact = |x: Vector| end + FLUX * (0.1 - x[0]) / K;
            let error = largest_error(&mesh, &found.values, |_, x| exact(x));
            let ratio = K * 0.01 * 0.01 / 0.001 / (film(EMISSIVITY, end) * 2e-5);
            let limit = 16.0 * f64::EPSILON * (end + FLUX * 0.1 / K * ratio);
            println!("{case}: {end:.2} K, error {error:.1e} of {limit:.1e} K, {:?}", found.corrections);
            assert!(error <= limit, "{case}: {error:e} K");
            let radiated = -found.heat.radiation["x1"] / 2e-5;
            let uncertain = film(EMISSIVITY, end) * limit;
            assert!((radiated - FLUX).abs() <= BALANCE * FLUX + uncertain, "{case}: {radiated} W/m²");
        }
    }
}

/// Foils of copper whose only link to the surroundings is weak radiation at a narrow edge. Heat enters at the opposite edge.
///
/// The film `h = 4 ε σ T³` at the edge conducts 1e-11 to 4e-11 times as much as a cell through its thickness, `k a² / t`. Rounding relative to
/// a temperature `D` K away from the solution changes the level by some units of `ε D` times the inverse, which can be more than 1e-4 of `T`. Newton's
/// method then never comes to rest if it counts from the given temperature. Counting from the solution, `D` is the range of the solution, at most 0.25 mK.
/// A start at the uniform temperature that emits the heat is exact up to this range, so few steps must do.
///
/// The heat hidden by rounding, some units of `ε D k a² / t` at each node, adds up over the foil like the steps of a random walk, with the square root of
/// the number of nodes.
#[test]
fn foils_held_by_weak_radiation() {
    const K: f64 = 400.0;
    for (cells, thickness, emissivity, surroundings, flux) in
        [(40, 5e-6, 0.003, 4.0_f64, 1.0), (60, 5e-6, 0.003, 4.0, 1.0), (50, 5e-6, 0.003, 20.0, 1.0)]
    {
        let mesh = Mesh::new(block(Degree::Linear, [0.1, 0.1, thickness], [cells, cells, 1], 0.1))
            .expect("valid mesh");
        let model = ConductionModel {
            conductivities: named([("body", isotropic(K))]),
            emissivities: named([("x1", emissivity)]),
            ..Default::default()
        };
        let loads = ThermalLoads {
            surroundings: named([("x1", Value::Uniform(surroundings))]),
            fluxes: named([("x0", Value::Uniform(flux))]),
            ..Default::default()
        };
        let case = format!("{cells} cells, {thickness} m, {surroundings} K");
        let found = solve(&mesh, &model, &loads, &case);
        let end = (surroundings.powi(4) + flux / (emissivity * STEFAN_BOLTZMANN)).sqrt().sqrt();
        let error = largest_error(&mesh, &found.values, |_, x| end + flux * (0.1 - x[0]) / K);
        let cell = 0.1 / cells as f64;
        let ratio = K * cell * cell / thickness / (film(emissivity, end) * 0.1 * thickness);
        let nodes = mesh.nodes().len() as f64;
        let limit = 4.0 * f64::EPSILON * (end + flux * 0.1 / K * ratio * nodes.sqrt());
        println!("{case}: {end:.2} K, error {error:.1e} of {limit:.1e} K, {}", short(&found.corrections));
        assert!(error <= limit, "{case}: {error:e} K");
        assert!(found.corrections.len() <= 4, "{case}: {}", short(&found.corrections));
    }
}

/// A thin heated strip next to a large cold panel, both radiating to 4 K and separated by a joint. The strip receives all heat and needs its
/// 20 µW to leave through 4 mm² with ε = 0.002, at 458 K. The panel emits 7.5e5 times as well, so a uniform temperature at which both
/// together would emit the heat is 15.6 K. There the film of the strip is 2.5e4 times weaker, and its matrix cannot be told from a singular one.
/// Without conduction through the joint, the strip has the temperature that it would have alone. With a weak one, it stays below that.
///
/// The parts differ by 450 K, so no reference temperature is close to both. Rounding of `ε T` in the conduction through the thickness of the strip,
/// `k a² / t` = 200 W/K for cells of 10 x 10 x 0.2 mm, then hides up to 16 ε T k a² / t = 3e-10 W, 1.6e-5 of the heat. Quadratic elements have a node at half the thickness, with an
/// entry of 16/3 k a² / t.
///
/// Temperatures of the panel near 16 K change by more than 1e-4 of their value through rounding alone. Whether the iteration ends must not depend on
/// luck, so the flux takes many values that differ by 1e-5 of it.
#[test]
fn heated_strip_beside_a_cold_panel() {
    const K: f64 = 400.0;
    const EMISSIVITY: f64 = 0.002;
    const SECTION: f64 = 0.02 * 2e-4;
    const SURROUNDINGS: f64 = 4.0;
    let strip: Vec<f64> = (0..=10).map(|i| f64::from(i) * 0.01).collect();
    let x = [&strip[..], &[0.15, 0.2, 0.25]].concat();
    let mut steps = 0;
    for degree in DEGREES {
        let mut data = distorted_grid(degree, [&x, &[0.0, 0.01, 0.02], &[0.0, 2e-4]], 0.0, &[]);
        // Only the panel's faces across z.
        add_part(&mut data, "z0", "below", |c| c[0] > 0.1);
        add_part(&mut data, "z1", "above", |c| c[0] > 0.1);
        let data = divide(data, ["strip", "panel"], "joint", |c| c[0] > 0.1);
        let mesh = Mesh::new(data).expect("valid mesh").split(&["joint"]).expect("internal surface");
        for (conductance, i) in [0.0, 1e-6].iter().flat_map(|&h| (0..40).map(move |i| (h, i))) {
            let flux = 5.0 * (1.0 + 1e-5 * f64::from(i));
            let model = ConductionModel {
                conductivities: named([("strip", isotropic(K)), ("panel", isotropic(K))]),
                emissivities: named([("x0", EMISSIVITY), ("below", 1.0), ("above", 1.0)]),
                conductances: named([("joint", conductance)]),
                ..Default::default()
            };
            let all = ["x0", "below", "above"].map(|name| (name, Value::Uniform(SURROUNDINGS)));
            let loads = ThermalLoads {
                surroundings: named(all),
                sources: named([("strip", Value::Uniform(flux / 0.1))]),
                ..Default::default()
            };
            let case = format!("{degree:?}, {conductance} W/(m² K), {flux} W/m²");
            let found = solve(&mesh, &model, &loads, &case);
            let end = (SURROUNDINGS.powi(4) + flux / (EMISSIVITY * STEFAN_BOLTZMANN)).sqrt().sqrt();
            let radiated = -found.heat.radiation["x0"] / SECTION;
            let through = found.heat.interfaces["joint"].abs() / SECTION;
            steps = steps.max(found.corrections.len());
            let across =
                if matches!(degree, Degree::Linear) { 1.0 } else { 16.0 / 3.0 } * K * 0.01 * 0.01 / 2e-4;
            let uncertain = 16.0 * f64::EPSILON * end * across / SECTION;
            assert!(
                (radiated + through - flux).abs() <= BALANCE * flux + uncertain,
                "{case}: {radiated} and {through} W/m²"
            );
            // Conduction along the strip, and what the heat through the joint and rounding change at the film of its end.
            let limit = flux * 0.1 / K + (conductance * end + uncertain) / film(EMISSIVITY, end);
            let strip: Vec<_> = (0..mesh.nodes().len())
                .filter(|&n| mesh.nodes()[n][0] < 0.05)
                .map(|n| found.values[n])
                .collect();
            assert!(strip.iter().all(|t| (t - end).abs() <= limit), "{case}: {end} K, {strip:?}");
        }
    }
    println!("at most {steps} steps");
    // From 458 K down to 16 K with a factor of 3/4 at each step, 12 steps, and as many again to come to rest.
    assert!(steps <= 24, "{steps} steps");
}

/// Two layers with an interface at x = 30 mm. One end is heated by `q`, the other one radiates, and the heated layer is held only
/// through the interface. From the radiating end on, the temperature rises by `q s / k` in each layer and by `q / h_c` at the joint.
#[test]
fn layer_behind_an_interface_is_held_through_it() {
    const JOINT: f64 = 0.03;
    const FLUX: f64 = 400.0;
    const SURROUNDINGS: f64 = 250.0;
    let k = [15.0, 167.0];
    for degree in DEGREES {
        let data = divide(wall(degree, &[JOINT]), ["left", "right"], "joint", |x| x[0] > JOINT);
        let mesh = Mesh::new(data).expect("valid mesh").split(&["joint"]).expect("internal surface");
        for (conductance, radiating, heated) in
            [(2000.0, "x1", "x0"), (2000.0, "x0", "x1"), (0.8, "x1", "x0"), (0.8, "x0", "x1")]
        {
            let case = format!("{degree:?}, {conductance} W/(m² K), {radiating} radiates");
            let model = ConductionModel {
                conductivities: named([("left", isotropic(k[0])), ("right", isotropic(k[1]))]),
                conductances: named([("joint", conductance)]),
                emissivities: named([(radiating, 0.85)]),
                ..Default::default()
            };
            let loads = ThermalLoads {
                surroundings: named([(radiating, Value::Uniform(SURROUNDINGS))]),
                fluxes: named([(heated, Value::Uniform(FLUX))]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads, &case);
            let end = (SURROUNDINGS.powi(4) + FLUX / (0.85 * STEFAN_BOLTZMANN)).sqrt().sqrt();
            let to_right = radiating == "x1";
            let exact = |region: usize, x: Vector| {
                let (near, x) = if to_right { (1, LENGTH - x[0]) } else { (0, x[0]) };
                let joint = if to_right { LENGTH - JOINT } else { JOINT };
                if region == near {
                    end + FLUX * x / k[near]
                } else {
                    end + FLUX * (joint / k[near] + 1.0 / conductance + (x - joint) / k[1 - near])
                }
            };
            let error = largest_error(&mesh, &found.values, exact);
            let range = FLUX * (JOINT / k[0] + (LENGTH - JOINT) / k[1] + 1.0 / conductance);
            let held = 1.0 / (1.0 / film(0.85, end) + 1.0 / conductance);
            let limit = SOLVER_PRECISION * range + rounding(end + range, range, k[1], CELL, held);
            println!("{case}: range {range:.1} K, error {error:.1e} of {limit:.1e} K");
            assert!(error <= limit, "{case}: {error:e} K");
            let expected = if to_right { FLUX } else { -FLUX } * SECTION;
            assert!(
                (found.heat.interfaces["joint"] / expected - 1.0).abs() <= 1e-8,
                "{case}: {:?}",
                found.heat
            );
            assert!((found.heat.radiation[radiating] / (FLUX * SECTION) + 1.0).abs() <= 1e-8, "{case}");
        }
    }
}

/// Convergence of Newton's method in a block with a strong source whose faces radiate to very different surroundings.
///
/// Let `e` be the error of an iterate. The next error `e'` solves the linear problem of the tangent, with the second-order rest of
/// `T⁴`, `6 T² e² + ...`, as its load:
///
/// ```text
/// ∫ ∇N·k∇e' dV + ∫ 4 ε σ T³ N e' dA = ∫ ε σ (6 T² e² + ...) N dA .
/// ```
///
/// This is conduction with convection to an "ambient temperature" of `1.5 e² / T`. By the maximum principle, `e'` is between 0 and the
/// largest value of it, so `max |e'| ≤ 1.5 / T_min · max e²`. The corrections `d = e - e'` follow the same law up to the
/// factor `(1 + 0.05)²` as long as `d ≤ 0.03 T_min`. Quadratic elements keep the maximum principle only nearly, which the rest of the
/// constant 2 allows for. A tangent that does not belong to the residual gives corrections in a constant ratio instead.
#[test]
fn newton_converges_quadratically() {
    let turned =
        Orientation::from_matrix([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]).expect("rotation");
    let model = ConductionModel {
        conductivities: named([(
            "body",
            Conductivity::orthotropic([20.0, 5.0, 0.8], &turned).expect("positive"),
        )]),
        emissivities: named([("x0", 0.9), ("x1", 0.4), ("y0", 1.0), ("z1", 0.7)]),
        ..Default::default()
    };
    for degree in DEGREES {
        let mesh = Mesh::new(block(degree, [0.08, 0.06, 0.04], [6, 5, 4], 0.15)).expect("valid mesh");
        let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        for (surroundings, source) in
            [([1100.0, 300.0, 80.0, 500.0], 2e6), ([4.0; 4], 5e5), ([1800.0, 4.0, 293.15, 293.15], 0.0)]
        {
            let case = format!("{degree:?}, {surroundings:?} K, {source} W/m³");
            let faces = ["x0", "x1", "y0", "z1"];
            let loads = ThermalLoads {
                surroundings: named(faces.into_iter().zip(surroundings.map(Value::Uniform))),
                sources: named([("body", Value::Uniform(source))]),
                ..Default::default()
            };
            let found = problem.solve(&loads).unwrap_or_else(|error| panic!("{case}: {error}"));
            let coldest = found.values.iter().copied().fold(f64::MAX, f64::min);
            let hottest = found.values.iter().copied().fold(0.0, f64::max);
            println!("{case}: {coldest:.1} to {hottest:.1} K, corrections {}", short(&found.corrections));
            let (imbalance, inflow) = (found.heat.net_flow(), found.heat.total_inflow());
            assert!(
                inflow > 0.0 && imbalance.abs() <= BALANCE * inflow,
                "{case}: {imbalance:e} of {inflow} W"
            );

            // Below 1e-9 K, rounding decides: `ε T` is 2e-13 K and `k / (h ℓ)` up to 100.
            let near: Vec<_> = found
                .corrections
                .iter()
                .copied()
                .skip_while(|&d| d > 0.03 * coldest)
                .take_while(|&d| d > 1e-9)
                .collect();
            assert!(
                near.len() >= 2,
                "{case}: too few corrections near the solution, {:?}",
                found.corrections
            );
            for d in near.windows(2) {
                assert!(d[1] <= 2.0 / coldest * d[0] * d[0], "{case}: {} K after {} K", d[1], d[0]);
            }
            // Where three corrections are left, they also show the order.
            if let [.., a, b, c] = near[..] {
                let order = (c / b).ln() / (b / a).ln();
                println!("  order {order:.3}");
                assert!(order > 1.8, "{case}: order {order}");
            }
            let last = found.corrections[found.corrections.len() - 1];
            assert!(2.0 / coldest * last * last <= 1e-9, "{case}: stopped at a correction of {last} K");
        }
    }
}

/// Manufactured field in a block of 100 x 80 x 60 mm with k = 0.5 W/(m K): `T = 700 + 100 s₀ s₁ s₂` K with
/// `s_d = sin(a_d x_d + φ_d)` and `c_d = cos(a_d x_d + φ_d)`, so that
///
/// ```text
/// ∂T/∂x_i = 100 a_i c_i s_j s_k ,   Q = -k ∇²T = 100 k (a₀² + a₁² + a₂²) s₀ s₁ s₂ .
/// ```
///
/// Every face radiates, and nothing else holds the block. The flux `q = k n·∇T` into the body is supplied in two ways. On x0, y1 and
/// z0 the surroundings vary, `T_s⁴ = T⁴ + q / (ε σ)`. On the other faces they have 400 K, and the flux `q - ε σ (T_s⁴ - T⁴)` is added.
/// `|q|` is below 0.5 · 100 · 30 = 1500 W/m², or 5.3e10 K⁴ with ε = 0.5, less than `T⁴` ≥ 1.3e11 K⁴, so `T_s` exists. With
/// `4 ε σ T³ L / k` ≈ 10, radiation determines the field near the faces.
mod manufactured {
    use super::Vector;

    pub const SIZE: Vector = [0.1, 0.08, 0.06];
    pub const K: f64 = 0.5;
    /// Emissivities of the faces x0, x1, y0, y1, z0, z1.
    pub const EMISSIVITIES: [f64; 6] = [0.9, 0.5, 0.7, 0.6, 1.0, 0.8];
    const WAVE: Vector = [18.0, 22.0, 30.0];
    const PHASE: Vector = [0.4, 0.9, -0.3];
    const AMPLITUDE: f64 = 100.0;

    fn sines(x: Vector) -> [(f64, f64); 3] {
        std::array::from_fn(|d| (WAVE[d] * x[d] + PHASE[d]).sin_cos())
    }

    pub fn temperature(x: Vector) -> f64 {
        700.0 + AMPLITUDE * sines(x).iter().map(|(s, _)| s).product::<f64>()
    }

    pub fn gradient(x: Vector) -> Vector {
        let [(s0, c0), (s1, c1), (s2, c2)] = sines(x);
        let [a0, a1, a2] = WAVE.map(|a| AMPLITUDE * a);
        [a0 * c0 * s1 * s2, a1 * s0 * c1 * s2, a2 * s0 * s1 * c2]
    }

    pub fn source(x: Vector) -> f64 {
        K * WAVE.iter().map(|a| a * a).sum::<f64>() * (temperature(x) - 700.0)
    }
}

/// Manufactured field in the ball of radius 1 m with k = 8 W/(m K): `T = 600 + 50 s c + 30 z² - 20 x z` with
/// `s = sin(1.2 x + 0.4)`, `c = cos(0.9 y - 0.3)`. Then
///
/// ```text
/// ∇T = (60 cos(1.2 x + 0.4) c - 20 z,  -45 s sin(0.9 y - 0.3),  60 z - 20 x) ,
/// Q = -k ∇²T = k (50 (1.2² + 0.9²) s c - 60) = k (112.5 s c - 60) .
/// ```
///
/// The surface sees `T_s⁴ = T⁴ + k n·∇T / (ε σ)` with the normal `n = x / |x|`, which also defines `T_s` next to the sphere, where the
/// elements have their quadrature points. With `|∇T|` < 110 K/m, `T_s⁴` stays above 6e10 - 2.0e10 K⁴.
mod curved {
    use super::{STEFAN_BOLTZMANN, Vector};

    pub const K: f64 = 8.0;
    pub const EMISSIVITY: f64 = 0.8;

    pub fn temperature([x, y, z]: Vector) -> f64 {
        600.0 + 50.0 * (1.2 * x + 0.4).sin() * (0.9 * y - 0.3).cos() + 30.0 * z * z - 20.0 * x * z
    }

    pub fn gradient([x, y, z]: Vector) -> Vector {
        let ((s, ds), (c, dc)) = ((1.2 * x + 0.4).sin_cos(), {
            let (sine, cosine) = (0.9 * y - 0.3).sin_cos();
            (cosine, -sine)
        });
        [60.0 * ds * c - 20.0 * z, 45.0 * s * dc, 60.0 * z - 20.0 * x]
    }

    pub fn source([x, y, _]: Vector) -> f64 {
        K * (112.5 * (1.2 * x + 0.4).sin() * (0.9 * y - 0.3).cos() - 60.0)
    }

    pub fn surroundings(x: Vector) -> f64 {
        let radius = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        let slope = gradient(x).iter().zip(x).map(|(g, x)| g * x).sum::<f64>() / radius;
        (temperature(x).powi(4) + K * slope / (EMISSIVITY * STEFAN_BOLTZMANN)).sqrt().sqrt()
    }
}

/// Both hand derivations against central differences: the gradient from `T`, and `Q = -k ∇·∇T` from the gradient. With a step `δ`,
/// their relative error is about `(a δ)² / 6` for the wave number `a`: 1.5e-9 with 3 µm in the block, and 2e-9 with 0.1 mm in the ball.
#[test]
fn manufactured_data_satisfy_the_heat_equation() {
    type Field = (fn(Vector) -> f64, fn(Vector) -> Vector, fn(Vector) -> f64, f64);
    let fields: [(Field, Vector, Vector, f64); 2] = [
        (
            (manufactured::temperature, manufactured::gradient, manufactured::source, manufactured::K),
            [0.0; 3],
            manufactured::SIZE,
            3e-6,
        ),
        ((curved::temperature, curved::gradient, curved::source, curved::K), [-0.55; 3], [1.1; 3], 1e-4),
    ];
    for ((temperature, gradient, source, k), corner, size, step) in fields {
        let derivative = |f: &dyn Fn(Vector) -> f64, x: Vector, d: usize| {
            let shifted = |step: f64| f(std::array::from_fn(|i| if i == d { x[i] + step } else { x[i] }));
            (shifted(step) - shifted(-step)) / (2.0 * step)
        };
        let points: Vec<Vector> = (0..64)
            .map(|i| std::array::from_fn(|d| corner[d] + size[d] * ((i >> (2 * d)) % 4) as f64 / 3.0))
            .collect();
        let slopes = points.iter().flat_map(|&x| (0..3).map(move |d| (x, d)));
        let gradient_error = largest(slopes.map(|(x, d)| derivative(&temperature, x, d) - gradient(x)[d]))
            / largest(points.iter().flat_map(|&x| gradient(x)));
        let source_error =
            largest(points.iter().map(|&x| {
                source(x) + k * (0..3).map(|d| derivative(&|x| gradient(x)[d], x, d)).sum::<f64>()
            })) / largest(points.iter().map(|&x| source(x)));
        println!("relative differences {gradient_error:.1e} and {source_error:.1e}");
        assert!(gradient_error < 1e-7 && source_error < 1e-7, "{gradient_error:e}, {source_error:e}");
    }
}

/// Error in K, averaged over the block, of the field [`manufactured`] on a distorted mesh with `cells` per direction.
fn manufactured_error(degree: Degree, cells: usize) -> f64 {
    use manufactured::{EMISSIVITIES, K, SIZE, gradient, source, temperature};
    let mesh = Mesh::new(block(degree, SIZE, [cells; 3], 0.15)).expect("valid mesh");
    let inflow = |face: usize, x: Vector| FACES[face].2 * K * gradient(x)[FACES[face].1];
    let varying: [_; 6] = std::array::from_fn(|face| {
        move |x: Vector| {
            let rise = inflow(face, x) / (EMISSIVITIES[face] * STEFAN_BOLTZMANN);
            (temperature(x).powi(4) + rise).sqrt().sqrt()
        }
    });
    let added: [_; 6] = std::array::from_fn(|face| {
        move |x: Vector| inflow(face, x) - radiation(EMISSIVITIES[face], 400.0, temperature(x))
    });
    let model = ConductionModel {
        conductivities: named([("body", isotropic(K))]),
        emissivities: named((0..6).map(|face| (FACES[face].0, EMISSIVITIES[face]))),
        ..Default::default()
    };
    let is_varying = |face: &usize| [0, 3, 4].contains(face);
    let loads = ThermalLoads {
        surroundings: named((0..6).map(|face| {
            let value =
                if is_varying(&face) { Value::Function(&varying[face]) } else { Value::Uniform(400.0) };
            (FACES[face].0, value)
        })),
        fluxes: named(
            (0..6).filter(|f| !is_varying(f)).map(|face| (FACES[face].0, Value::Function(&added[face]))),
        ),
        sources: named([("body", Value::Function(&source))]),
        ..Default::default()
    };
    let found = solve(&mesh, &model, &loads, &format!("{degree:?}, {cells} cells"));
    let (imbalance, inflow) = (found.heat.net_flow(), found.heat.total_inflow());
    assert!(imbalance.abs() <= BALANCE * inflow, "{degree:?}, {cells} cells: {imbalance:e} of {inflow} W");
    l2_error(&mesh, &found.values, temperature) / SIZE.iter().product::<f64>().sqrt()
}

/// The same for the field [`curved`] on the ball refined `level` times.
fn curved_error(degree: Degree, level: usize) -> f64 {
    let mesh = Mesh::new(ball(degree, level)).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("ball", isotropic(curved::K))]),
        emissivities: named([("sphere", curved::EMISSIVITY)]),
        ..Default::default()
    };
    let loads = ThermalLoads {
        surroundings: named([("sphere", Value::Function(&curved::surroundings))]),
        sources: named([("ball", Value::Function(&curved::source))]),
        ..Default::default()
    };
    let found = solve(&mesh, &model, &loads, &format!("{degree:?}, level {level}"));
    l2_error(&mesh, &found.values, curved::temperature) / (4.0 / 3.0 * std::f64::consts::PI).sqrt()
}

/// Checks the observed order on the finest pair of meshes. `refinements` are proportional to the number of cells per direction.
#[track_caller]
fn assert_order(case: &str, order: f64, refinements: &[f64], errors: &[f64]) {
    let orders: Vec<_> = (1..errors.len())
        .map(|i| (errors[i - 1] / errors[i]).ln() / (refinements[i] / refinements[i - 1]).ln())
        .collect();
    println!("{case}: errors {} K, orders {orders:.3?}", short(errors));
    assert!((orders[orders.len() - 1] - order).abs() < 0.15, "{case}: orders {orders:?}");
}

fn assert_order_in_block(degree: Degree, order: f64, cells: &[usize]) {
    let errors: Vec<_> = cells.iter().map(|&n| manufactured_error(degree, n)).collect();
    let refinements: Vec<_> = cells.iter().map(|&n| n as f64).collect();
    assert_order(&format!("{degree:?}, {cells:?} cells"), order, &refinements, &errors);
}

/// The nodes of the surface lie on the sphere. Flat triangles deviate from it by O(h²) and quadratic ones by O(h³), no more than the error of
/// the interpolation, so the orders are those of a body with flat faces.
fn assert_order_in_ball(degree: Degree, order: f64, levels: &[usize]) {
    let errors: Vec<_> = levels.iter().map(|&level| curved_error(degree, level)).collect();
    let refinements: Vec<_> = levels.iter().map(|&level| (1 << level) as f64).collect();
    assert_order(&format!("ball, {degree:?}, levels {levels:?}"), order, &refinements, &errors);
}

#[test]
fn linear_elements_converge_with_order_two() {
    assert_order_in_block(Degree::Linear, 2.0, &[3, 6, 12, 20]);
}

#[test]
fn quadratic_elements_converge_with_order_three() {
    assert_order_in_block(Degree::Quadratic, 3.0, &[2, 3, 6, 10]);
}

#[test]
fn linear_elements_converge_with_order_two_on_a_curved_surface() {
    assert_order_in_ball(Degree::Linear, 2.0, &[1, 2, 3, 4]);
}

#[test]
fn quadratic_elements_converge_with_order_three_on_a_curved_surface() {
    assert_order_in_ball(Degree::Quadratic, 3.0, &[0, 1, 2, 3]);
}

#[test]
#[ignore = "slow: factorizes more than 100 000 unknowns several times"]
fn orders_hold_under_further_refinement() {
    assert_order_in_block(Degree::Linear, 2.0, &[10, 20, 40]);
    assert_order_in_block(Degree::Quadratic, 3.0, &[5, 10, 20]);
    assert_order_in_ball(Degree::Linear, 2.0, &[3, 4, 5]);
    assert_order_in_ball(Degree::Quadratic, 3.0, &[2, 3, 4]);
}

/// Two materials with an interface between them and every kind of load at once. Each load is its base value plus a multiple of a
/// change that varies over the surface or region where it can.
struct Assembly {
    mesh: Mesh,
    model: ConductionModel,
}

impl Assembly {
    /// Factors for the changes of: prescribed temperature, ambient temperature, surroundings, flux, sources. A factor of 1
    /// changes the temperature by some kelvins.
    const CHANGES: [(&'static str, [f64; 5]); 6] = [
        ("temperature", [1.0, 0.0, 0.0, 0.0, 0.0]),
        ("ambient", [0.0, 1.0, 0.0, 0.0, 0.0]),
        ("surroundings", [0.0, 0.0, 1.0, 0.0, 0.0]),
        ("flux", [0.0, 0.0, 0.0, 1.0, 0.0]),
        ("source", [0.0, 0.0, 0.0, 0.0, 1.0]),
        ("all", [-0.7, 1.3, 0.4, -1.1, 0.9]),
    ];

    fn new(degree: Degree) -> Self {
        let data = divide(wall(degree, &[0.03]), ["left", "right"], "joint", |x| x[0] > 0.03);
        let model = ConductionModel {
            conductivities: named([("left", isotropic(3.0)), ("right", isotropic(0.6))]),
            conductances: named([("joint", 150.0)]),
            film_coefficients: named([("y1", 30.0)]),
            emissivities: named([("x1", 0.9), ("y0", 0.6), ("y1", 0.8)]),
            prescribed: names(["x0"]),
            enclosures: BTreeMap::new(),
        };
        Self {
            mesh: Mesh::new(data).expect("valid mesh").split(&["joint"]).expect("internal surface"),
            model,
        }
    }

    /// Calls `use_loads` with `base` times the base values plus the changes with the given factors.
    fn with_loads<R>(
        base: f64,
        [t, a, s, q, p]: [f64; 5],
        use_loads: impl FnOnce(&ThermalLoads<'_>) -> R,
    ) -> R {
        let along = |x: Vector| x[0] / LENGTH;
        let temperature = move |x: Vector| base * 500.0 + t * (6.0 + 200.0 * x[1]);
        let ambient = move |x: Vector| base * 300.0 + a * (30.0 - 20.0 * along(x));
        let of_side = move |x: Vector| base * (700.0 - 300.0 * along(x)) + s * (15.0 + 20.0 * along(x));
        let of_end = move |_: Vector| base * 80.0 + s * 25.0;
        let flux = move |x: Vector| base * 2000.0 + q * (150.0 + 300.0 * along(x));
        let loads = ThermalLoads {
            temperatures: named([("x0", Value::Function(&temperature))]),
            ambient: named([("y1", Value::Function(&ambient))]),
            surroundings: named([
                ("x1", Value::Function(&of_end)),
                ("y0", Value::Function(&of_side)),
                ("y1", Value::Uniform(base * 350.0 - s * 10.0)),
            ]),
            fluxes: named([("z1", Value::Function(&flux))]),
            sources: named([
                ("left", Value::Uniform(base * 1e5 + p * 4e4)),
                ("right", Value::Uniform(base * 3e5 - p * 2e4)),
            ]),
        };
        use_loads(&loads)
    }

    /// Temperatures, then heat flows in the order of their names.
    fn all_values(temperature: &[f64], heat: &HeatBalance) -> [Vec<f64>; 2] {
        let flows = [
            &heat.prescribed,
            &heat.convection,
            &heat.radiation,
            &heat.fluxes,
            &heat.sources,
            &heat.interfaces,
        ];
        let flows: Vec<_> = flows.into_iter().flat_map(|flows| flows.values().copied()).collect();
        assert_eq!(flows.len(), 1 + 1 + 3 + 1 + 2 + 1, "every heat flow is reported");
        [temperature.to_vec(), flows]
    }
}

/// The response is the derivative of the nonlinear solution. Central differences with the step `δ` approach it with an error
/// proportional to `δ²`, so half the step has a quarter of the error, and `(4 D(δ/2) - D(δ)) / 3` an error of the order `δ⁴`.
///
/// The changes are up to 10 K for a factor of 1. The step is 1/8 of this, or about 0.0025 of the absolute temperatures, and 0.04 of the 80 K on
/// one surface. So the errors are of the order 1e-5 to 1e-3 before and 1e-10 to 1e-6 after the extrapolation. The upper ends belong to the surface at
/// 80 K, whose heat is a small part of the whole: 4 σ 80³ is 1/240 of the film at 500 K. That leaves 1e-10 to 4e-9. Rounding adds about `ε T / (δ |dT|)` = 1e-13 · 500 / 1 = 5e-11.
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
            let (imbalance, inflow) = (found.heat.net_flow(), found.heat.total_inflow());
            assert!(
                inflow > 0.0 && imbalance.abs() <= BALANCE * inflow,
                "{case}: {imbalance:e} of {inflow} W"
            );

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
            for (i, (what, exact)) in ["temperatures", "heat flows"]
                .into_iter()
                .zip(Assembly::all_values(&found.values, &found.heat))
                .enumerate()
            {
                let scale = largest(exact.iter().copied());
                let error = |f: &dyn Fn(f64, f64) -> f64| {
                    let found = whole[i].iter().zip(&half[i]).map(|(&w, &h)| f(w, h));
                    largest(found.zip(&exact).map(|(d, e)| d - e)) / scale
                };
                let errors = [error(&|w, _| w), error(&|_, h| h), error(&|w, h| (4.0 * h - w) / 3.0)];
                println!("{case}: {what} up to {scale:.3}, differences {}", short(&errors));
                assert!(errors[2] <= LIMIT, "{case}: {what} {errors:?}");
                // Smaller errors are close to rounding and say nothing about the order.
                if errors[1] > LIMIT {
                    assert!((3.8..4.2).contains(&(errors[0] / errors[1])), "{case}: {what} {errors:?}");
                }
            }
        }
    }
}

/// The response is linear: that to a combination of changes is the combination of responses, and nothing follows from no change.
#[test]
fn responses_add_up() {
    let assembly = Assembly::new(Degree::Quadratic);
    let problem =
        SteadyConduction::new(&assembly.mesh, &assembly.model, &SparseCholesky).expect("valid model");
    let state = Assembly::with_loads(1.0, [0.0; 5], |loads| problem.solve(loads)).expect("valid loads");
    let respond = |factors: [f64; 5]| {
        let found = Assembly::with_loads(1.0, [0.0; 5], |loads| {
            Assembly::with_loads(0.0, factors, |change| problem.respond(loads, &state.values, change))
        });
        let found = found.expect("valid change");
        Assembly::all_values(&found.values, &found.heat)
    };
    let (_, combined) = Assembly::CHANGES[5];
    let parts: Vec<_> = Assembly::CHANGES[..5].iter().map(|&(_, factors)| respond(factors)).collect();
    // Changes a million times as large as those before: only the ratio counts.
    let whole = respond(combined.map(|f| 1e6 * f));
    for i in [0, 1] {
        let scale = largest(whole[i].iter().copied());
        let error = largest(whole[i].iter().enumerate().map(|(n, w)| {
            w - 1e6 * parts.iter().zip(combined).map(|(part, factor)| factor * part[i][n]).sum::<f64>()
        }));
        println!("sum: {:.1e}", error / scale);
        assert!(error <= SOLVER_PRECISION * scale, "{:e}", error / scale);
    }
    let none = respond([0.0; 5]);
    assert!(none.iter().flatten().all(|&value| value == 0.0), "{:?}", none[1]);
}

/// Without radiation, the response to a change is the difference of two solutions, whatever the state. A wall of k = 2 W/(m K) between
/// a prescribed temperature `T_0` and convection with h = 50 W/(m² K) to `T_a`, with the flux `q` at the cooled end, has there
/// `T = (k / L T_0 + h T_a + q) / (k / L + h)`, and a linear temperature in between.
#[test]
fn response_without_radiation_is_a_difference_of_solutions() {
    const LINK: f64 = 2.0 / LENGTH;
    const FILM: f64 = 50.0;
    let model = ConductionModel {
        conductivities: named([("body", isotropic(2.0))]),
        film_coefficients: named([("x1", FILM)]),
        prescribed: names(["x0"]),
        ..Default::default()
    };
    let loads = |[t, a, q]: [f64; 3]| ThermalLoads {
        temperatures: named([("x0", Value::Uniform(t))]),
        ambient: named([("x1", Value::Uniform(a))]),
        fluxes: named([("x1", Value::Uniform(q))]),
        ..Default::default()
    };
    let base = [350.0, 290.0, 1000.0];
    for degree in DEGREES {
        let mesh = Mesh::new(wall(degree, &[])).expect("valid mesh");
        let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let state = problem.solve(&loads(base)).expect("valid loads");
        for change in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 100.0], [-20.0, 30.0, -400.0], [0.0; 3]] {
            let found = problem.respond(&loads(base), &state.values, &loads(change)).expect("valid change");
            let [t, a, q] = change;
            let end = (LINK * t + FILM * a + q) / (LINK + FILM);
            let scale = t.abs().max(a.abs()).max(q.abs() / FILM);
            let error = largest_error(&mesh, &found.values, |_, x| t + (end - t) * x[0] / LENGTH);
            assert!(error <= SOLVER_PRECISION * scale, "{degree:?}, {change:?}: {error:e} K");

            let changed = problem.solve(&loads([0, 1, 2].map(|i| base[i] + change[i]))).expect("valid loads");
            let differences = changed.values.iter().zip(&state.values).map(|(a, b)| a - b);
            let error = largest(differences.zip(&found.values).map(|(d, r)| d - r));
            assert!(error <= SOLVER_PRECISION * 350.0, "{degree:?}, {change:?}: {error:e} K");
            let heat = LINK * (t - end) * SECTION;
            let limit = SOLVER_PRECISION * (LINK + FILM) * scale * SECTION;
            for (value, expected) in [
                (found.heat.prescribed["x0"], heat),
                (found.heat.convection["x1"], FILM * (a - end) * SECTION),
                (found.heat.fluxes["x1"], q * SECTION),
            ] {
                assert!((value - expected).abs() <= limit, "{degree:?}, {change:?}: {:?}", found.heat);
            }
        }
    }
}

/// One problem solves cases with very different solutions, one after the other and at the same time, as if each were alone.
/// The last digits may differ, because parallel sums run in a different order.
#[test]
fn load_cases_are_independent() {
    let assembly = Assembly::new(Degree::Quadratic);
    let build =
        || SteadyConduction::new(&assembly.mesh, &assembly.model, &SparseCholesky).expect("valid model");
    let cases =
        [[0.0; 5], [-20.0, 0.0, -2.5, 0.0, 0.0], [0.0, 0.0, 20.0, 50.0, 60.0], [30.0, 5.0, 0.0, 0.0, 0.0]];
    let run = |problem: &SteadyConduction<'_>, factors: [f64; 5]| {
        let state = Assembly::with_loads(1.0, factors, |loads| problem.solve(loads)).expect("valid loads");
        let response = Assembly::with_loads(1.0, factors, |loads| {
            Assembly::with_loads(0.0, [1.0; 5], |change| problem.respond(loads, &state.values, change))
        })
        .expect("valid change");
        [
            Assembly::all_values(&state.values, &state.heat),
            Assembly::all_values(&response.values, &response.heat),
        ]
    };
    let alone = cases.map(|factors| run(&build(), factors));
    let hottest = alone.each_ref().map(|[state, _]| largest(state[0].iter().copied()));
    println!("largest temperatures {hottest:.0?} K");
    for i in 1..cases.len() {
        assert!((hottest[i] - hottest[i - 1]).abs() > 50.0, "the cases should differ: {hottest:?}");
    }
    let shared = build();
    let compare = |order: &[usize]| {
        for &case in order {
            let found = run(&shared, cases[case]);
            for (found, expected) in found.iter().flatten().zip(alone[case].iter().flatten()) {
                let scale = largest(expected.iter().copied());
                let error = largest(found.iter().zip(expected).map(|(a, b)| a - b));
                assert!(error <= 1e-11 * scale, "{order:?}, case {case}: {:e}", error / scale);
            }
        }
    };
    compare(&[2, 0, 1, 1, 3, 0, 2]);
    std::thread::scope(|scope| {
        for order in [[0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2]] {
            scope.spawn(move || compare(&order));
        }
    });
}

/// A foil at 4 K that conducts heat so well that rounding errors of its conductances hold its temperature as strongly as radiation does. Each step of the iteration then covers only a part of the distance.
/// Steps that are small and similar must not be taken for the solution: the calculation has to end with the right temperature or with an error.
///
/// The foil is uniform and emits the heat on both sides: `2 T⁴ = T_0⁴ + T_1⁴ + q d / (ε σ)`.
#[test]
fn rounding_never_passes_for_a_solution() {
    const LEVEL: f64 = 4.0;
    const THICKNESS: f64 = 4e-6;
    const EMISSIVITY: f64 = 0.02;
    let mesh = Mesh::new(block(Degree::Linear, [0.1, 0.1, THICKNESS], [4, 4, 1], 0.0)).expect("valid");
    let (warm, cold) = (1.1 * LEVEL, 0.5 * LEVEL);
    let source = -(radiation(EMISSIVITY, warm, LEVEL) + radiation(EMISSIVITY, cold, LEVEL)) / THICKNESS;
    let loads = ThermalLoads {
        surroundings: named([("z0", Value::Uniform(warm)), ("z1", Value::Uniform(cold))]),
        sources: named([("body", Value::Uniform(source))]),
        ..Default::default()
    };
    let solver = ConjugateGradients { max_iterations: 20_000 };
    for conductivity in [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9] {
        let model = ConductionModel {
            conductivities: named([("body", isotropic(conductivity))]),
            emissivities: named([("z0", EMISSIVITY), ("z1", EMISSIVITY)]),
            ..Default::default()
        };
        let problem = SteadyConduction::new(&mesh, &model, &solver).expect("valid model");
        match problem.solve(&loads) {
            Ok(found) => {
                let error = largest_error(&mesh, &found.values, |_, _| LEVEL) / LEVEL;
                println!("{conductivity:e} W/(m K): {error:.1e}");
                assert!(error <= 1e-6, "{conductivity:e} W/(m K): {error:e}");
            }
            Err(error) => {
                println!("{conductivity:e} W/(m K): {error}");
                assert!(conductivity > 1e3, "{conductivity:e} W/(m K): {error}");
            }
        }
    }
}

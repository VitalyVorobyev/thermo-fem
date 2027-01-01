//! Interfaces with a finite conductance against exact solutions.
//!
//! Temperature errors are relative to the range of the temperature in the body, never to its absolute value, and errors
//! of heat flows to the heat that enters.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::BTreeMap;
use std::f64::consts::PI;

use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, HeatCapacity};
use thermo_fem::mesh::{Mesh, MeshData};
use thermo_fem::thermal::{
    ConductionModel, Interval, SteadyConduction, SteadyTemperature, ThermalError, ThermalLoads, TimeMethod,
    TransientConduction, Value,
};
use validation::meshes::{Degree, add_faces, cored_octant, distorted_grid, divide};
use validation::quadrature::l2_error_by_region;

type Vector = [f64; 3];

/// Error of exactly representable solutions: precision of the direct solver with margin.
const SOLVER_PRECISION: f64 = 1e-10;

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];

/// Heat capacities in J/(m³ K) that do not depend on the temperature.
fn constant(values: &BTreeMap<String, f64>) -> BTreeMap<String, HeatCapacity> {
    values
        .iter()
        .map(|(name, &value)| (name.clone(), HeatCapacity::constant(value).expect("positive")))
        .collect()
}

fn named<T, const N: usize>(pairs: [(&str, T); N]) -> BTreeMap<String, T> {
    pairs.map(|(name, value)| (name.to_owned(), value)).into()
}

fn isotropic(value: f64) -> Conductivity {
    Conductivity::isotropic(value).expect("positive")
}

fn short(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>().join(", ")
}

fn solve(mesh: &Mesh, model: &ConductionModel, loads: &ThermalLoads<'_>) -> SteadyTemperature {
    let problem = SteadyConduction::new(mesh, model, &SparseCholesky).expect("valid model");
    problem.solve(loads).expect("valid loads")
}

fn split(data: MeshData, surfaces: &[&str]) -> Mesh {
    Mesh::new(data).expect("valid mesh").split(surfaces).expect("internal surfaces")
}

/// Largest difference in K between the temperature at every node of every element and `exact`, a function of the region
/// and the position. This reads both temperatures at an interface.
fn largest_error(mesh: &Mesh, values: &[f64], exact: impl Fn(usize, Vector) -> f64) -> f64 {
    assert_eq!(values.len(), mesh.nodes().len(), "one value per node");
    (0..mesh.elements().len())
        .flat_map(|e| mesh.elements().nodes(e).iter().map(move |&n| (e, n)))
        .map(|(e, n)| (values[n] - exact(mesh.element_regions()[e], mesh.nodes()[n])).abs())
        .fold(0.0, f64::max)
}

/// Temperatures on both sides of a surface, at every node of every facet; the side of [`Facet::face`] comes first.
///
/// [`Facet::face`]: thermo_fem::mesh::Facet::face
fn sides(mesh: &Mesh, values: &[f64], surface: &str) -> Vec<[f64; 2]> {
    let mut pairs = Vec::new();
    for facet in mesh.surface(surface).expect("existing surface").facets() {
        let opposite: Vec<_> = mesh.face_nodes(facet.opposite.expect("two sides")).collect();
        for a in mesh.face_nodes(facet.face) {
            let same_place = |&&b: &&usize| mesh.nodes()[b] == mesh.nodes()[a];
            let b = *opposite.iter().find(same_place).expect("a node at the same place");
            pairs.push([values[a], values[b]]);
        }
    }
    pairs
}

/// Wall of two layers: 30 mm with 15 W/(m K) and 50 mm with 167 W/(m K), in cells of 10 mm.
const LAYERS: [(f64, f64); 2] = [(0.03, 15.0), (0.05, 167.0)];
const CELL: f64 = 0.01;
/// Area of its cross-section in m².
const SECTION: f64 = 4e-4;
const HOT: f64 = 400.0;
const COLD: f64 = 300.0;

/// Elements are distorted, but the interface between the layers stays flat.
fn wall(degree: Degree) -> Mesh {
    let x = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08];
    let y = [0.0, 0.01, 0.02];
    let data = distorted_grid(degree, [&x, &y, &y], 0.15, &[LAYERS[0].0]);
    split(divide(data, ["left", "right"], "joint", |x| x[0] > LAYERS[0].0), &["joint"])
}

fn wall_model(conductance: f64) -> ConductionModel {
    ConductionModel {
        conductivities: named([("left", isotropic(LAYERS[0].1)), ("right", isotropic(LAYERS[1].1))]),
        conductances: named([("joint", conductance)]),
        prescribed: ["x0".to_owned(), "x1".to_owned()].into(),
        ..Default::default()
    }
}

fn wall_loads() -> ThermalLoads<'static> {
    let temperatures = named([("x0", Value::Uniform(HOT)), ("x1", Value::Uniform(COLD))]);
    ThermalLoads { temperatures, ..Default::default() }
}

/// Resistances in series: the flux is `q = ΔT / (L₁ / k₁ + 1 / h_c + L₂ / k₂)`, the temperature is linear in each layer, and
/// it jumps by `q / h_c`. Every element contains this field, so what remains is rounding.
///
/// The conductance runs from `h_c ℓ / k` = 1e-3 to 1e6 with the cell size ℓ and the conductivity of the first layer, the
/// smaller one, which gives the larger ratio. Temperatures and the heat through the wall are exact to 1e-8 of the
/// temperature difference and of the heat.
///
/// The equations of the nodes at a stiff interface contain terms `h_c A T`, which cancel up to some units of
/// `ε h_c A T`. This much heat can get lost there, in proportion to the conductance. If `T` is absolute, one unit is 3e-9 of
/// the heat for the largest conductance here.
///
/// For a stiff interface the temperatures say little about the jump itself, which is 3e-7 of the difference there, so it is
/// compared on its own: also to 1e-8, plus 16 units of `ε T` for the rounding just described. The heat through the
/// interface follows from the jump and has the same uncertainty.
#[test]
fn wall_is_exact_for_any_conductance() {
    let rounding = 16.0 * f64::EPSILON * HOT;
    let [(l1, k1), (l2, k2)] = LAYERS;
    for degree in DEGREES {
        let mesh = wall(degree);
        for exponent in -3..=6 {
            let conductance = 10.0_f64.powi(exponent) * k1 / CELL;
            let case = format!("{degree:?}, h l / k = 1e{exponent}");
            let flux = (HOT - COLD) / (l1 / k1 + 1.0 / conductance + l2 / k2);
            let found = solve(&mesh, &wall_model(conductance), &wall_loads());

            let exact = |region: usize, x: Vector| match region {
                0 => HOT - flux * x[0] / k1,
                _ => COLD + flux * (l1 + l2 - x[0]) / k2,
            };
            let error = largest_error(&mesh, &found.values, exact) / (HOT - COLD);
            let jump = flux / conductance;
            let pairs = sides(&mesh, &found.values, "joint");
            let of_jump = pairs.iter().map(|[a, b]| (a - b - jump).abs()).fold(0.0, f64::max);
            let heat = flux * SECTION;
            let through = found.heat.interfaces["joint"];
            let [inflow, outflow] = ["x0", "x1"].map(|name| found.heat.prescribed[name]);
            println!(
                "{case}: temperature {error:.1e}, jump {of_jump:.1e} of {jump:.2e} K, heat {}",
                short(&[inflow / heat - 1.0, outflow / heat + 1.0, through / heat - 1.0])
            );
            assert!(error <= 1e-8, "{case}: temperature error {error:e}");
            assert!(of_jump <= 1e-8 * jump + rounding, "{case}: {of_jump:e} of {jump:e} K");
            assert!((inflow - heat).abs() <= 1e-8 * heat, "{case}: {inflow} of {heat} W enter");
            assert!((outflow + heat).abs() <= 1e-8 * heat, "{case}: {outflow} of {heat} W leave");
            // Positive from the layer listed first to the other one. Computed from the jump.
            let limit = 1e-8 * heat + conductance * SECTION * rounding;
            assert!((through - heat).abs() <= limit, "{case}: {through} of {heat} W through the joint");
        }
    }
}

/// The same wall with the small differences of precision instruments. Rounding must follow the difference and not the absolute
/// temperature, which is up to 30000 times larger: the limits of 1e-8 are the same, with a few units of `ε T` for the
/// temperatures as they are returned.
#[test]
fn wall_is_exact_for_small_differences() {
    let [(l1, k1), (l2, k2)] = LAYERS;
    let conductance = 1e6 * k1 / CELL;
    for degree in DEGREES {
        let mesh = wall(degree);
        for difference in [1.0, 0.01] {
            let hot = COLD + difference;
            let temperatures = named([("x0", Value::Uniform(hot)), ("x1", Value::Uniform(COLD))]);
            let loads = ThermalLoads { temperatures, ..Default::default() };
            let found = solve(&mesh, &wall_model(conductance), &loads);
            // The difference as the program sees it.
            let flux = (hot - COLD) / (l1 / k1 + 1.0 / conductance + l2 / k2);
            let error = largest_error(&mesh, &found.values, |region, x| match region {
                0 => hot - flux * x[0] / k1,
                _ => COLD + flux * (l1 + l2 - x[0]) / k2,
            });
            let heat = flux * SECTION;
            let heats =
                [found.heat.prescribed["x0"], -found.heat.prescribed["x1"], found.heat.interfaces["joint"]];
            let errors = heats.map(|found| found / heat - 1.0);
            println!("{degree:?}, {difference} K: temperature {error:.1e} K, heat {}", short(&errors));
            assert!(
                error <= 1e-8 * difference + 4.0 * f64::EPSILON * hot,
                "{degree:?}, {difference} K: {error:e} K"
            );
            assert!(errors.iter().all(|error| error.abs() <= 1e-8), "{degree:?}, {difference} K: {errors:?}");
        }
    }
}

/// Without conductance, each layer has the temperature of its own end.
#[test]
fn zero_conductance_insulates() {
    for degree in DEGREES {
        let mesh = wall(degree);
        let found = solve(&mesh, &wall_model(0.0), &wall_loads());
        let error = largest_error(&mesh, &found.values, |region, _| [HOT, COLD][region]);
        assert!(error <= SOLVER_PRECISION * (HOT - COLD), "{degree:?}: {error:e} K");
        assert_eq!(found.heat.interfaces["joint"], 0.0);
        // The heat that would flow without any resistance at the joint is the scale.
        let scale = (HOT - COLD) / (LAYERS[0].0 / LAYERS[0].1 + LAYERS[1].0 / LAYERS[1].1) * SECTION;
        for (name, heat) in &found.heat.prescribed {
            assert!(heat.abs() <= SOLVER_PRECISION * scale, "{degree:?}: {heat} W through {name}");
        }
    }
}

/// Three layers with the resistances 0.02 / 10, 1 / 400, 0.01 / 5, 1 / 250 and 0.02 / 10, in 1e-3 m² K/W: 2 + 2.5 + 2 + 4 + 2 =
/// 12.5. For 125 K, the flux is 10⁴ W/m² and the temperatures fall by 20, 25, 20, 40, 20 K. The joints are named against
/// their order along the wall.
///
/// If one end is not held, the chain up to it has to conduct.
#[test]
fn joints_in_series() {
    let x: Vec<f64> = (0..=5).map(|i| 0.01 * f64::from(i)).collect();
    let y = [0.0, 0.01, 0.02];
    for degree in DEGREES {
        let mut data = distorted_grid(degree, [&x, &y, &y], 0.15, &[x[2], x[3]]);
        let layer = |e: usize| {
            let centre = data.elements.nodes(e)[..4].iter().map(|&n| data.nodes[n][0]).sum::<f64>() / 4.0;
            usize::from(centre > x[2]) + usize::from(centre > x[3])
        };
        let elements = |of: usize| (0..data.elements.len()).filter(|&e| layer(e) == of).collect();
        data.regions =
            vec![("one".into(), elements(0)), ("two".into(), elements(1)), ("three".into(), elements(2))];
        add_faces(&mut data, "joint_b", |p| p[0] == x[2]);
        add_faces(&mut data, "joint_a", |p| p[0] == x[3]);
        let mesh = split(data, &["joint_a", "joint_b"]);
        let mut model = ConductionModel {
            conductivities: named(
                [("one", 10.0), ("two", 5.0), ("three", 10.0)].map(|(n, k)| (n, isotropic(k))),
            ),
            conductances: named([("joint_b", 400.0), ("joint_a", 250.0)]),
            prescribed: ["x0".to_owned(), "x1".to_owned()].into(),
            ..Default::default()
        };
        let temperatures = named([("x0", Value::Uniform(425.0)), ("x1", Value::Uniform(300.0))]);
        let found = solve(&mesh, &model, &ThermalLoads { temperatures, ..Default::default() });
        let exact = |region: usize, p: Vector| match region {
            0 => 425.0 - 1000.0 * p[0],
            1 => 380.0 - 2000.0 * (p[0] - 0.02),
            _ => 320.0 - 1000.0 * (p[0] - 0.03),
        };
        let error = largest_error(&mesh, &found.values, exact) / 125.0;
        assert!(error <= SOLVER_PRECISION, "{degree:?}: {error:e}");
        assert_eq!(found.heat.interfaces.keys().collect::<Vec<_>>(), ["joint_a", "joint_b"]);
        for (name, heat) in &found.heat.interfaces {
            assert!((heat - 4.0).abs() <= SOLVER_PRECISION * 4.0, "{degree:?}: {heat} W through {name}");
        }

        model.prescribed.remove("x1");
        assert!(SteadyConduction::new(&mesh, &model, &SparseCholesky).is_ok(), "held through both joints");
        for (insulating, loose) in [("joint_a", &["three"][..]), ("joint_b", &["two", "three"])] {
            let mut model = model.clone();
            model.conductances.insert(insulating.into(), 0.0);
            match SteadyConduction::new(&mesh, &model, &SparseCholesky).err() {
                Some(ThermalError::Floating(region)) => assert!(loose.contains(&region.as_str()), "{region}"),
                other => panic!("{degree:?}, {insulating} insulates: {other:?}"),
            }
        }
    }
}

/// Block of 80 x 60 x 50 mm with an interface at x = 30 mm.
const BLOCK: Vector = [0.08, 0.06, 0.05];
const JOINT: f64 = 0.03;
const CONDUCTIVITIES: [f64; 2] = [4.0, 9.0];
const CONDUCTANCE: f64 = 250.0;

fn block() -> [Vec<f64>; 3] {
    let planes = |n: usize, size: f64| (0..=n).map(|i| size * i as f64 / n as f64).collect::<Vec<_>>();
    let mut x = planes(3, JOINT);
    x.extend([0.045, 0.06, BLOCK[0]]);
    [x, planes(3, BLOCK[1]), planes(3, BLOCK[2])]
}

/// Exact field with a heat flux that varies over a flat interface at `x = a`. With `s = x - a`, a temperature `U` on the
/// left side of the interface and a flux `q` along x there, both functions of y and z,
///
/// ```text
/// T₁ = U - q s / k₁ + c₁ s² ,     T₂ = U - q / h_c - q s / k₂ + c₂ s²
/// ```
///
/// have the same flux `-k ∂T/∂x = q` on both sides and the jump `q / h_c`. If `q` is linear and `U` quadratic, both are
/// quadratic, and the sources are `Q = -k (∂²U/∂y² + ∂²U/∂z² + 2 c)`, uniform in each part.
#[derive(Clone, Copy)]
struct Joined {
    /// `U = u[0] + u[1] y + u[2] z + u[3] y² + u[4] y z + u[5] z²`.
    u: [f64; 6],
    /// `q = q[0] + q[1] y + q[2] z`.
    q: Vector,
    c: [f64; 2],
}

impl Joined {
    fn flux(&self, [_, y, z]: Vector) -> f64 {
        self.q[0] + self.q[1] * y + self.q[2] * z
    }

    fn temperature(&self, side: usize, x: Vector) -> f64 {
        let ([_, y, z], u, s) = (x, self.u, x[0] - JOINT);
        let on_left = u[0] + u[1] * y + u[2] * z + u[3] * y * y + u[4] * y * z + u[5] * z * z;
        let jump = if side == 0 { 0.0 } else { self.flux(x) / CONDUCTANCE };
        on_left - jump - self.flux(x) * s / CONDUCTIVITIES[side] + self.c[side] * s * s
    }

    fn gradient(&self, side: usize, x: Vector) -> Vector {
        let ([_, y, z], u, s) = (x, self.u, x[0] - JOINT);
        let k = CONDUCTIVITIES[side];
        let by_flux = -s / k - if side == 0 { 0.0 } else { 1.0 / CONDUCTANCE };
        [
            -self.flux(x) / k + 2.0 * self.c[side] * s,
            u[1] + 2.0 * u[3] * y + u[4] * z + self.q[1] * by_flux,
            u[2] + u[4] * y + 2.0 * u[5] * z + self.q[2] * by_flux,
        ]
    }

    fn source(&self, side: usize) -> f64 {
        -CONDUCTIVITIES[side] * (2.0 * self.u[3] + 2.0 * self.u[5] + 2.0 * self.c[side])
    }
}

/// Fields that linear and quadratic elements contain. In the first one only the temperature varies over the interface, in
/// the second one also the jump, so that the loads of the interface are integrals of degree 3.
fn joined(degree: Degree) -> Joined {
    match degree {
        Degree::Linear => {
            Joined { u: [370.0, -400.0, 300.0, 0.0, 0.0, 0.0], q: [3000.0, 0.0, 0.0], c: [0.0; 2] }
        }
        Degree::Quadratic => Joined {
            u: [370.0, -400.0, 300.0, 5000.0, -3000.0, 2000.0],
            q: [3000.0, 60_000.0, -40_000.0],
            c: [3000.0, -2000.0],
        },
    }
}

/// The derivation of [`Joined`] by central differences, which are exact for quadratic functions: its gradient, the heat
/// equation, and both conditions at the interface.
#[test]
fn joined_field_satisfies_its_equations() {
    let field = joined(Degree::Quadratic);
    let shifted =
        |x: Vector, d: usize, by: f64| std::array::from_fn(|i| if i == d { x[i] + by } else { x[i] });
    const STEP: f64 = 1e-3;
    for (side, conductivity) in CONDUCTIVITIES.into_iter().enumerate() {
        for x in [[0.01, 0.02, 0.04], [0.03, 0.05, 0.01], [0.07, 0.0, 0.03]] {
            let t = |x| field.temperature(side, x);
            let mut bend = 0.0;
            for d in 0..3 {
                let (up, down) = (t(shifted(x, d, STEP)), t(shifted(x, d, -STEP)));
                let slope = (up - down) / (2.0 * STEP);
                assert!((slope - field.gradient(side, x)[d]).abs() < 1e-8 * 1e4, "{slope} along axis {d}");
                bend += (up - 2.0 * t(x) + down) / (STEP * STEP);
            }
            let source = -conductivity * bend;
            assert!((source - field.source(side)).abs() < 1e-6 * 1e5, "{source} W/m³");
        }
    }
    for x in [[JOINT, 0.0, 0.0], [JOINT, 0.05, 0.01], [JOINT, 0.02, 0.05]] {
        let [left, right] = [0, 1].map(|side| -CONDUCTIVITIES[side] * field.gradient(side, x)[0]);
        let exchanged = CONDUCTANCE * (field.temperature(0, x) - field.temperature(1, x));
        for flux in [left, right, exchanged] {
            assert!((flux - field.flux(x)).abs() < 1e-10 * 6000.0, "{flux} instead of {}", field.flux(x));
        }
    }
}

/// Both parts must reproduce [`Joined`] on distorted meshes, with convection at one end, a prescribed temperature at the
/// other, and heat fluxes on the sides, which cross the interface. All heat flows follow from the field: the interface
/// passes its area times the flux at its centre.
///
/// If the faces on both sides were joined with their nodes in another order, the jump would vary in the wrong direction. If
/// the regions are listed the other way round, the normal of the interface and the sign of its heat change.
#[test]
fn varying_flux_through_a_flat_interface() {
    const FILM: f64 = 60.0;
    let planes = block();
    for degree in DEGREES {
        let field = joined(degree);
        for reversed in [false, true] {
            let data = distorted_grid(degree, [&planes[0], &planes[1], &planes[2]], 0.15, &[JOINT]);
            let mut data = divide(data, ["left", "right"], "joint", |x| x[0] > JOINT);
            if reversed {
                data.regions.reverse();
            }
            let mesh = split(data, &["joint"]);
            let side = |x: Vector| usize::from(x[0] > JOINT);
            let fluxes = [("y0", 1, -1.0), ("y1", 1, 1.0), ("z0", 2, -1.0), ("z1", 2, 1.0)].map(
                |(name, axis, sign)| {
                    (name, move |x: Vector| sign * CONDUCTIVITIES[side(x)] * field.gradient(side(x), x)[axis])
                },
            );
            // Into the body at x = 0: h (T_∞ - T) = -k ∂T/∂x.
            let ambient =
                |x: Vector| field.temperature(0, x) - CONDUCTIVITIES[0] * field.gradient(0, x)[0] / FILM;
            let end = |x: Vector| field.temperature(1, x);
            let model = ConductionModel {
                emissivities: BTreeMap::new(),
                conductivities: named([
                    ("left", isotropic(CONDUCTIVITIES[0])),
                    ("right", isotropic(CONDUCTIVITIES[1])),
                ]),
                film_coefficients: named([("x0", FILM)]),
                conductances: named([("joint", CONDUCTANCE)]),
                prescribed: ["x1".to_owned()].into(),
                enclosures: BTreeMap::new(),
            };
            let mut loads = ThermalLoads {
                temperatures: named([("x1", Value::Function(&end))]),
                ambient: named([("x0", Value::Function(&ambient))]),
                sources: named([
                    ("left", Value::Uniform(field.source(0))),
                    ("right", Value::Uniform(field.source(1))),
                ]),
                ..Default::default()
            };
            for (name, flux) in &fluxes {
                loads.fluxes.insert((*name).into(), Value::Function(flux));
            }
            let found = solve(&mesh, &model, &loads);

            let case = format!("{degree:?}, reversed: {reversed}");
            let on_side = |region: usize, x| field.temperature(region ^ usize::from(reversed), x);
            let all: Vec<_> = (0..mesh.elements().len())
                .flat_map(|e| mesh.elements().nodes(e).iter().map(move |&n| (e, n)))
                .map(|(e, n)| on_side(mesh.element_regions()[e], mesh.nodes()[n]))
                .collect();
            let range =
                all.iter().fold(f64::MIN, |a, &b| a.max(b)) - all.iter().fold(f64::MAX, |a, &b| a.min(b));
            let error = largest_error(&mesh, &found.values, on_side) / range;
            println!("{case}: temperature error {error:.1e} of {range:.0} K");
            assert!(error <= SOLVER_PRECISION, "{case}: temperature error {error:e}");

            let inflow = found.heat.total_inflow();
            assert!(found.heat.net_flow().abs() <= 1e-9 * inflow, "{case}: {:e}", found.heat.net_flow());
            // The normal flux is linear on both ends and on the interface.
            let area = BLOCK[1] * BLOCK[2];
            let centre = |x: f64| [x, 0.5 * BLOCK[1], 0.5 * BLOCK[2]];
            let entering = -CONDUCTIVITIES[0] * field.gradient(0, centre(0.0))[0] * area;
            let leaving = CONDUCTIVITIES[1] * field.gradient(1, centre(BLOCK[0]))[0] * area;
            let through = field.flux(centre(JOINT)) * area * if reversed { -1.0 } else { 1.0 };
            for (heat, expected) in [
                (found.heat.convection["x0"], entering),
                (found.heat.prescribed["x1"], leaving),
                (found.heat.interfaces["joint"], through),
            ] {
                let error = (heat - expected).abs() / inflow;
                assert!(error <= SOLVER_PRECISION, "{case}: {heat} W instead of {expected} W");
            }
        }
    }
}

/// Heat that flows along interfaces does not notice them, however they end or meet inside the body. The field
/// `T = 300 + 800 z` is exact for insulated sides and any conductance, also zero, if every part of the body is a prism
/// along z: a slit that ends inside, and three cuts that meet at a line. The parts between the cuts are held by their own
/// ends.
#[test]
fn heat_flows_along_interfaces_unhindered() {
    let planes = [0.0, 0.25, 0.5, 0.75, 1.0].map(|v| 0.04 * v);
    let half = planes[2];
    for degree in DEGREES {
        let mut data = distorted_grid(degree, [&planes; 3], 0.0, &[]);
        add_faces(&mut data, "slit", |[x, y, _]| x == half && y <= half);
        add_faces(&mut data, "rest", |[x, y, _]| x == half && y >= half);
        add_faces(&mut data, "cross", |[x, y, _]| y == half && x >= half);
        let (area, height) = (0.04 * 0.04, 0.04);
        for surfaces in [&["slit"][..], &["slit", "rest", "cross"]] {
            for conductance in [0.0, 1000.0] {
                let mesh = split(data.clone(), surfaces);
                let model = ConductionModel {
                    conductivities: named([("body", isotropic(5.0))]),
                    conductances: surfaces.iter().map(|name| (name.to_string(), conductance)).collect(),
                    prescribed: ["z0".to_owned(), "z1".to_owned()].into(),
                    ..Default::default()
                };
                let temperatures =
                    named([("z0", Value::Uniform(300.0)), ("z1", Value::Uniform(300.0 + 800.0 * height))]);
                let found = solve(&mesh, &model, &ThermalLoads { temperatures, ..Default::default() });
                let case = format!("{degree:?}, {surfaces:?}, {conductance} W/(m² K)");
                let error = largest_error(&mesh, &found.values, |_, x| 300.0 + 800.0 * x[2]);
                assert!(error <= SOLVER_PRECISION * 800.0 * height, "{case}: {error:e} K");
                let heat = 5.0 * 800.0 * area;
                assert!((found.heat.prescribed["z1"] / heat - 1.0).abs() <= SOLVER_PRECISION, "{case}");
                for (name, through) in &found.heat.interfaces {
                    assert!(through.abs() <= SOLVER_PRECISION * heat, "{case}: {through} W through {name}");
                }
            }
        }
    }
}

/// A slit that ends inside the body does not separate it, so one held end is enough, even if the slit insulates. A cut
/// through the whole body does.
#[test]
fn a_slit_leaves_one_part() {
    let planes = [0.0, 0.5, 1.0];
    let mut data = distorted_grid(Degree::Quadratic, [&planes; 3], 0.0, &[]);
    add_faces(&mut data, "slit", |[x, y, _]| x == 0.5 && y <= 0.5);
    add_faces(&mut data, "cut", |[x, ..]| x == 0.5);
    for (name, floats) in [("slit", false), ("cut", true)] {
        let mut data = data.clone();
        data.surfaces.retain(|(surface, _)| surface == name || surface == "x0");
        let model = ConductionModel {
            conductivities: named([("body", isotropic(5.0))]),
            conductances: named([(name, 0.0)]),
            prescribed: ["x0".to_owned()].into(),
            ..Default::default()
        };
        let error = SteadyConduction::new(&split(data, &[name]), &model, &SparseCholesky).err();
        assert_eq!(error, floats.then(|| ThermalError::Floating("body".into())), "{name}");
    }
}

/// Sphere of the radius `a` in a uniform temperature gradient, with a resistance on its surface. Without sources,
///
/// ```text
/// T₁ = T₀ + A z ,     T₂ = T₀ + (B + C / r³) z
/// ```
///
/// satisfy the heat equation, because `z` and `z / r³` are harmonic. With `z = r cos θ`, the flux and the jump are
///
/// ```text
/// -k₁ A = -k₂ (B - 2 C / a³) ,     -k₁ A = h_c a (A - B - C / a³) .
/// ```
///
/// Eliminating `C` gives `A = 3 B / (2 + 2 k₁ / (h_c a) + k₁ / k₂)`. With `a = 1/2`, `k₁ = 4`, `k₂ = 1`, `h_c = 8` and `B` = 100 K/m,
/// this is `A = 300 / 8 = 37.5` K/m, and `C / a³ = 2 A - B = -25`, so `C = -3.125` K m².
mod sphere {
    use super::Vector;

    pub const CONDUCTIVITIES: [f64; 2] = [4.0, 1.0];
    pub const CONDUCTANCE: f64 = 8.0;
    pub const RADIUS: f64 = 0.5;
    pub const LEVEL: f64 = 300.0;
    pub const INSIDE: f64 = 37.5;
    const FAR: f64 = 100.0;
    const DIPOLE: f64 = -3.125;

    pub fn temperature(region: usize, x: Vector) -> f64 {
        if region == 0 {
            return LEVEL + INSIDE * x[2];
        }
        let r = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        LEVEL + (FAR + DIPOLE / r.powi(3)) * x[2]
    }
}

/// The derivation above by differences along the radius: equal fluxes, and the flux that belongs to the jump. The error of
/// the central differences is about `(δ / r)²` = 4e-8.
#[test]
fn sphere_solution_satisfies_its_equations() {
    use sphere::{CONDUCTANCE, CONDUCTIVITIES, RADIUS, temperature};
    const STEP: f64 = 1e-4;
    for direction in [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0]] {
        let at = |region, r: f64| temperature(region, direction.map(|v| r * v));
        let flux = [0, 1].map(|region| {
            let slope = (at(region, RADIUS + STEP) - at(region, RADIUS - STEP)) / (2.0 * STEP);
            -CONDUCTIVITIES[region] * slope
        });
        let exchanged = CONDUCTANCE * (at(0, RADIUS) - at(1, RADIUS));
        let expected = -CONDUCTIVITIES[0] * sphere::INSIDE * direction[2];
        for value in [flux[0], flux[1], exchanged] {
            assert!((value / expected - 1.0).abs() < 1e-6, "{value} instead of {expected} W/m²");
        }
    }
    // The outer field is harmonic: the sum of the second differences vanishes. Each one is about 100 K/m².
    let x: Vector = [0.4, 0.3, 0.5];
    let mut laplacian = 0.0;
    for d in 0..3 {
        let t = |by: f64| temperature(1, std::array::from_fn(|i| if i == d { x[i] + by } else { x[i] }));
        laplacian += (t(1e-3) - 2.0 * t(0.0) + t(-1e-3)) / 1e-6;
    }
    assert!(laplacian.abs() < 0.01, "{laplacian} K/m²");
}

/// Convergence on a curved interface whose jump varies from zero at the equator to 18.75 K at the pole. One eighth of the
/// sphere is enough: the planes x = 0 and y = 0 are insulated by symmetry, and z = 0 has the temperature `T₀` on both sides.
///
/// Theory gives the order 2 for linear and 3 for quadratic elements in the L2 norm, also with the interface approximated
/// by the element faces: flat ones deviate from the sphere by a distance of second order, curved ones of at least third
/// order. The heat through the interface is an integral over the interface, where the trace inequality guarantees half an
/// order less. Quadratic elements approach their order slowly from below here: 2.85 between 12 and 24 cells along the
/// radius, 2.90 between 18 and 36, 2.92 between 24 and 48.
///
/// What crosses the interface has to pass through the base of the core, to the precision of the solver on any mesh.
#[test]
fn curved_interface_with_varying_flux_converges() {
    use sphere::{CONDUCTANCE, CONDUCTIVITIES, INSIDE, LEVEL, RADIUS, temperature};
    // The flux -k₁ A cos θ over the eighth of the sphere: cos θ projects it onto a quarter of a circle.
    let through = -CONDUCTIVITIES[0] * INSIDE * PI * RADIUS * RADIUS / 4.0;
    let cells = [9, 15, 30];
    for (degree, order) in [(Degree::Linear, 2.0), (Degree::Quadratic, 3.0)] {
        let errors = cells.map(|n| {
            let mesh = split(cored_octant(degree, n), &["joint"]);
            let outside = |x: Vector| temperature(1, x);
            let model = ConductionModel {
                conductivities: named([
                    ("core", isotropic(CONDUCTIVITIES[0])),
                    ("shell", isotropic(CONDUCTIVITIES[1])),
                ]),
                conductances: named([("joint", CONDUCTANCE)]),
                prescribed: ["core_base", "shell_base", "outer"].map(str::to_owned).into(),
                ..Default::default()
            };
            let loads = ThermalLoads {
                temperatures: named([
                    ("core_base", Value::Uniform(LEVEL)),
                    ("shell_base", Value::Uniform(LEVEL)),
                    ("outer", Value::Function(&outside)),
                ]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads);
            let heat = found.heat.interfaces["joint"];
            let leak = (found.heat.prescribed["core_base"] - heat).abs() / through.abs();
            assert!(leak <= SOLVER_PRECISION, "{degree:?}, {n} cells: {leak:e} of the heat of the core lost");
            [l2_error_by_region(&mesh, &found.values, temperature), (heat - through).abs()]
        });
        let orders: Vec<_> = (1..cells.len())
            .map(|i| {
                let refinement = cells[i] as f64 / cells[i - 1] as f64;
                [0, 1].map(|k| (errors[i - 1][k] / errors[i][k]).ln() / refinement.ln())
            })
            .collect();
        println!(
            "{degree:?}, {cells:?} cells: errors {} K m^(3/2) and {} of {through:.3} W, orders {orders:.2?}",
            short(&errors.map(|e| e[0])),
            short(&errors.map(|e| e[1]))
        );
        let [in_field, in_heat] = orders[orders.len() - 1];
        assert!((in_field - order).abs() < 0.15, "{degree:?}: {orders:?}");
        assert!(in_heat > order - 0.5 - 0.15, "{degree:?}: heat {orders:?}");
    }
}

/// Transient field with an interface: `T_i = 350 + g(t) φ_i(x)` in the layers of [`wall`], with insulated ends and
///
/// ```text
/// φ₁ = cos(m₁ x) / (k₁ m₁ sin(m₁ L₁)) ,     φ₂ = -cos(m₂ (L - x)) / (k₂ m₂ sin(m₂ L₂)) ,     m_i² = λ c_i / k_i .
/// ```
///
/// Both have the flux 1 at the interface, `-k₁ φ₁' = -k₂ φ₂' = 1`. The jump `φ₁ - φ₂ = 1 / h_c` determines λ:
///
/// ```text
/// cot(m₁ L₁) / (k₁ m₁) + cot(m₂ L₂) / (k₂ m₂) = 1 / h_c .
/// ```
///
/// Since `-k_i φ_i'' = λ c_i φ_i`, the heat equation holds with the sources `Q_i = c_i φ_i (g' + λ g)`. With `g = G sin ω t`, the
/// body starts at a uniform temperature, and the flux `g` brings the heat `G (1 - cos ω t) / ω` per area through the
/// interface.
struct Exchange {
    waves: [f64; 2],
    rate: f64,
}

/// Heat capacities of the layers in J/(m³ K).
const CAPACITIES: [f64; 2] = [4e6, 2.4e6];
const EXCHANGE: f64 = 800.0;
/// Largest flux in W/m² and angular frequency in 1/s of [`Exchange`].
const PEAK: f64 = 1.5e4;
const OMEGA: f64 = 0.02;

impl Exchange {
    /// The slowest mode. Each cotangent falls from +∞ at zero, so their sum meets `1 / h_c` once before the first of them
    /// reaches its next pole.
    fn new() -> Self {
        let waves = |rate: f64| [0, 1].map(|i| (rate * CAPACITIES[i] / LAYERS[i].1).sqrt());
        let excess = |rate: f64| -> f64 {
            let terms = waves(rate).into_iter().zip(LAYERS).map(|(m, (l, k))| 1.0 / ((m * l).tan() * k * m));
            terms.sum::<f64>() - 1.0 / EXCHANGE
        };
        let pole = |i: usize| (PI / LAYERS[i].0).powi(2) * LAYERS[i].1 / CAPACITIES[i];
        let (mut low, mut high) = (0.0, pole(0).min(pole(1)));
        for _ in 0..100 {
            let middle = 0.5 * (low + high);
            if excess(middle) > 0.0 { low = middle } else { high = middle }
        }
        Self { waves: waves(low), rate: low }
    }

    fn mode(&self, layer: usize, x: f64) -> f64 {
        let ((l, k), m) = (LAYERS[layer], self.waves[layer]);
        let (sign, distance) = if layer == 0 { (1.0, x) } else { (-1.0, LAYERS[0].0 + LAYERS[1].0 - x) };
        sign * (m * distance).cos() / (k * m * (m * l).sin())
    }

    fn temperature(&self, layer: usize, x: f64, t: f64) -> f64 {
        350.0 + PEAK * (OMEGA * t).sin() * self.mode(layer, x)
    }

    fn source(&self, layer: usize, x: f64, t: f64) -> f64 {
        let (sin, cos) = (OMEGA * t).sin_cos();
        CAPACITIES[layer] * self.mode(layer, x) * PEAK * (OMEGA * cos + self.rate * sin)
    }
}

/// The derivation of [`Exchange`]: the heat equation, insulated ends, and both conditions at the interface, by central
/// differences with relative errors of about `(m δ)²` = 1e-6 at most.
#[test]
fn exchange_satisfies_its_equations() {
    let exact = Exchange::new();
    let (joint, end, time) = (LAYERS[0].0, LAYERS[0].0 + LAYERS[1].0, 30.0);
    const STEP: f64 = 1e-5;
    let slope = |i: usize, x: f64| {
        (exact.temperature(i, x + STEP, time) - exact.temperature(i, x - STEP, time)) / (2.0 * STEP)
    };
    let flux = PEAK * (OMEGA * time).sin();
    let jump = exact.temperature(0, joint, time) - exact.temperature(1, joint, time);
    for value in [-LAYERS[0].1 * slope(0, joint), -LAYERS[1].1 * slope(1, joint), EXCHANGE * jump] {
        assert!((value / flux - 1.0).abs() < 1e-5, "{value} instead of {flux} W/m²");
    }
    assert!((LAYERS[0].1 * slope(0, 0.0)).abs() < 1e-5 * flux);
    assert!((LAYERS[1].1 * slope(1, end)).abs() < 1e-5 * flux);
    for (i, x) in [(0, 0.004), (0, 0.025), (1, 0.035), (1, 0.07)] {
        let t = |x: f64, time: f64| exact.temperature(i, x, time);
        let rate = (t(x, time + 0.01) - t(x, time - 0.01)) / 0.02;
        let bend = (t(x + 1e-3, time) - 2.0 * t(x, time) + t(x - 1e-3, time)) / 1e-6;
        let source = CAPACITIES[i] * rate - LAYERS[i].1 * bend;
        let expected = exact.source(i, x, time);
        assert!((source / expected - 1.0).abs() < 1e-2, "{source} instead of {expected} W/m³ at {x} m");
    }
}

/// Linear elements and TR-BDF2 both have second order, so halving elements and steps together divides all errors by 4:
/// that of the temperature, and that of the heat that has crossed the interface, `A G (1 - cos ω t) / ω`.
#[test]
fn transient_heat_through_an_interface_converges() {
    const END: f64 = 100.0;
    let exact = Exchange::new();
    let layer = |x: Vector| usize::from(x[0] > LAYERS[0].0);
    let source = |x: Vector, t: f64| exact.source(layer(x), x[0], t);
    let crossed = SECTION * PEAK * (1.0 - (OMEGA * END).cos()) / OMEGA;
    let cells = [1, 2, 4];
    let errors = cells.map(|n| {
        let mut x: Vec<_> = (0..=3 * n).map(|i| LAYERS[0].0 * f64::from(i) / f64::from(3 * n)).collect();
        x.extend((1..=5 * n).map(|i| LAYERS[0].0 + LAYERS[1].0 * f64::from(i) / f64::from(5 * n)));
        let y: Vec<_> = (0..=2 * n).map(|i| 0.02 * f64::from(i) / f64::from(2 * n)).collect();
        let data = distorted_grid(Degree::Linear, [&x, &y, &y], 0.15, &[LAYERS[0].0]);
        let mesh = split(divide(data, ["left", "right"], "joint", |x| x[0] > LAYERS[0].0), &["joint"]);
        let mut model = wall_model(EXCHANGE);
        model.prescribed.clear();
        let capacities = named([("left", CAPACITIES[0]), ("right", CAPACITIES[1])]);
        let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
            .expect("valid model");
        let loads = ThermalLoads {
            sources: named([("left", Value::History(&source)), ("right", Value::History(&source))]),
            ..Default::default()
        };
        let mut last = None;
        let intervals = [Interval { end: END, steps: 5 * n as usize }];
        problem
            .solve(Value::Uniform(350.0), &loads, &intervals, TimeMethod::TrBdf2, |state| {
                last = Some(state.clone())
            })
            .expect("valid loads");
        let last = last.expect("outputs");
        let exact = |region: usize, x: Vector| exact.temperature(region, x[0], END);
        [l2_error_by_region(&mesh, &last.values, exact), (last.heat.interfaces["joint"] - crossed).abs()]
    });
    let orders: Vec<_> = errors.windows(2).map(|e| [0, 1].map(|i| (e[0][i] / e[1][i]).log2())).collect();
    println!(
        "errors {} K m^(3/2) and {} of {crossed:.3} J, orders {orders:.2?}",
        short(&errors.map(|e| e[0])),
        short(&errors.map(|e| e[1]))
    );
    for order in orders[orders.len() - 1] {
        assert!((order - 2.0).abs() < 0.15, "{orders:?}");
    }
}

//! Parts whose meshes do not match, tied at their common surfaces, against exact solutions of heat conduction.
//!
//! Temperature errors are relative to the range of the temperature in the body, never to its absolute value, and errors of heat flows to the sum of the
//! absolute values of all flows that enter or leave.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI};

use thermo_fem::element::quadrature::TRI_7;
use thermo_fem::element::{ReferenceElement, Tri3, Tri6, map_surface};
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, HeatCapacity};
use thermo_fem::mesh::{Elements, Facet, Mesh, MeshData, MeshError, TiedSurfaces, Triangles};
use thermo_fem::thermal::{
    ConductionModel, HeatBalance, Interval, SteadyConduction, SteadyTemperature, ThermalError, ThermalLoads,
    TimeMethod, TransientConduction, Value,
};
use validation::elasticity::{difference, scaled, sum};
use validation::exact::{orders, short};
use validation::meshes::{Degree, add_part, distorted_grid, divide, graded, grid, hollow_cylinder};
use validation::quadrature::l2_error_by_region;
use validation::ties::{
    Affine, Frame, HEIGHTS, Mounted, SECTION, Vector, both_ways, chip_in_one_piece, cross, cuboid, dot,
    for_all_directions, gradient_error_by_region, integrals_by_region, join, length, moved, part, ratio,
    separate, shells, stacked, stacked_smoothly, tie, tilted, unit, without,
};

/// Error of exactly representable solutions: precision of the direct solver with margin.
const SOLVER_PRECISION: f64 = 1e-10;

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];

fn named<T, const N: usize>(pairs: [(&str, T); N]) -> BTreeMap<String, T> {
    pairs.map(|(name, value)| (name.to_owned(), value)).into()
}

fn isotropic(value: f64) -> Conductivity {
    Conductivity::isotropic(value).expect("positive")
}

fn tied(data: MeshData, ties: &[TiedSurfaces]) -> Mesh {
    Mesh::with_ties(data, ties).expect("surfaces that touch")
}

/// Value of a load as a function of the position.
type Function<'a> = Box<dyn Fn(Vector) -> f64 + Sync + 'a>;

/// Solution of the heat equation in a body of several parts, which are the regions of the mesh in their order.
trait Exact: Sync {
    /// In W/(m K) at a temperature in K.
    fn conductivity(&self, part: usize, temperature: f64) -> f64;
    fn temperature(&self, part: usize, x: Vector) -> f64;
    fn gradient(&self, part: usize, x: Vector) -> Vector;
    /// In W/m³.
    fn source(&self, part: usize, x: Vector) -> f64;

    fn material(&self, part: usize) -> Conductivity {
        isotropic(self.conductivity(part, f64::NAN))
    }

    /// Heat flux `-k ∇T` in W/m².
    fn flux(&self, part: usize, x: Vector) -> Vector {
        let k = self.conductivity(part, self.temperature(part, x));
        self.gradient(part, x).map(|g| -k * g)
    }
}

/// Ties surfaces of which the user knows that gaps up to `max_gap` stand for one curved surface. Without this information, the library must either find the same faces or ask, but never leave some out.
#[track_caller]
fn tied_within(data: MeshData, ties: &TiedSurfaces, max_gap: f64) -> Mesh {
    let ties = [TiedSurfaces { max_gap: Some(max_gap), ..ties.clone() }];
    let mesh = Mesh::with_ties(data.clone(), &ties).unwrap_or_else(|error| panic!("{ties:?}: {error}"));
    let unknown = [TiedSurfaces { max_gap: None, ..ties[0].clone() }];
    match Mesh::with_ties(data, &unknown) {
        Ok(found) => assert_eq!(found.ties()[0].covered_area(), mesh.ties()[0].covered_area()),
        Err(MeshError::TieUnclear { gaps: [low, high], .. }) => {
            assert!(0.0 < low && low <= high && high <= max_gap, "{low}, {high}");
        }
        Err(error) => panic!("{error}"),
    }
    mesh
}

/// Distance between a chord and its arc.
fn sagitta(radius: f64, chord: f64) -> f64 {
    radius - (radius * radius - 0.25 * chord * chord).sqrt()
}

/// Index of the region to which a surface belongs, see [`validation::ties`].
fn part_of(mesh: &Mesh, surface: &str) -> usize {
    let is_part = |name: &str| surface.strip_prefix(name).is_some_and(|rest| rest.starts_with('_'));
    mesh.regions().iter().position(|region| is_part(region.name())).expect("name of a part")
}

fn is_tied(mesh: &Mesh, surface: &str) -> bool {
    mesh.ties().iter().any(|tie| [tie.dependent(), tie.independent()].contains(&surface))
}

/// Normal out of the body of a flat surface on its boundary.
fn normal(mesh: &Mesh, surface: &str) -> Vector {
    let surface = mesh.surface(surface).expect("existing surface");
    unit(mesh.area_vector(surface).expect("on the boundary"))
}

/// Solves for a field with its sources. Of the surfaces that are not tied, those that `is_held` accepts have the exact temperature, and the others, which
/// have to be flat, the exact heat flux.
fn solve_for(
    mesh: &Mesh,
    exact: &impl Exact,
    conductances: BTreeMap<String, f64>,
    is_held: impl Fn(&str) -> bool,
) -> SteadyTemperature {
    let mut model = ConductionModel { conductances, ..Default::default() };
    let mut sources: Vec<Function<'_>> = Vec::new();
    for (p, region) in mesh.regions().iter().enumerate() {
        model.conductivities.insert(region.name().into(), exact.material(p));
        sources.push(Box::new(move |x| exact.source(p, x)));
    }
    let mut conditions: Vec<(&str, bool, Function<'_>)> = Vec::new();
    for surface in mesh.surfaces().iter().filter(|surface| !is_tied(mesh, surface.name())) {
        let name = surface.name();
        let p = part_of(mesh, name);
        if is_held(name) {
            model.prescribed.insert(name.into());
            conditions.push((name, true, Box::new(move |x| exact.temperature(p, x))));
        } else {
            let n = normal(mesh, name);
            conditions.push((name, false, Box::new(move |x| -dot(exact.flux(p, x), n))));
        }
    }
    let mut loads = ThermalLoads::default();
    for (region, source) in mesh.regions().iter().zip(&sources) {
        loads.sources.insert(region.name().into(), Value::Function(source));
    }
    for (name, held, value) in &conditions {
        let values = if *held { &mut loads.temperatures } else { &mut loads.fluxes };
        values.insert((*name).into(), Value::Function(value));
    }
    solve(mesh, &model, &loads)
}

fn solve(mesh: &Mesh, model: &ConductionModel, loads: &ThermalLoads<'_>) -> SteadyTemperature {
    let problem = SteadyConduction::new(mesh, model, &SparseCholesky).expect("valid model");
    problem.solve(loads).expect("valid loads")
}

/// All heat flows that enter or leave through the boundary or from sources, by the name of the surface or region.
fn flows(heat: &HeatBalance) -> impl Iterator<Item = (&str, f64)> {
    [&heat.prescribed, &heat.convection, &heat.radiation, &heat.fluxes, &heat.sources]
        .into_iter()
        .flatten()
        .map(|(name, &flow)| (name.as_str(), flow))
}

/// Sum of the absolute values of all flows.
fn turnover(heat: &HeatBalance) -> f64 {
    flows(heat).map(|(_, flow)| flow.abs()).sum()
}

/// Heat that flows out of the faces of `surface` with the flux `q` in W/m², by a rule of degree 5.
fn flow_out(mesh: &Mesh, surface: &str, q: impl Fn(Vector) -> Vector) -> f64 {
    fn of_face<T: ReferenceElement<2, N>, const N: usize>(
        mesh: &Mesh,
        facet: &Facet,
        q: impl Fn(Vector) -> Vector,
    ) -> f64 {
        let nodes: Vec<_> = mesh.face_nodes(facet.face).map(|n| mesh.nodes()[n]).collect();
        let nodes: [Vector; N] = nodes.try_into().expect("nodes of a face");
        let flow = TRI_7.points.iter().map(|point| {
            let shape = T::values(point.xi);
            let x = std::array::from_fn(|d| shape.iter().zip(&nodes).map(|(n, x)| n * x[d]).sum());
            point.weight * dot(q(x), map_surface::<T, N>(&nodes, point.xi).area_vector)
        });
        flow.sum()
    }
    let facets = mesh.surface(surface).expect("existing surface").facets().iter();
    match mesh.elements() {
        Elements::Tet4(_) => facets.map(|facet| of_face::<Tri3, 3>(mesh, facet, &q)).sum(),
        Elements::Tet10(_) => facets.map(|facet| of_face::<Tri6, 6>(mesh, facet, &q)).sum(),
    }
}

/// Every mesh conserves heat exactly, whatever the error of the temperature: the heat that enters a part through its boundary and from its sources
/// leaves it through its ties. The constraint of a tie only redistributes heat between its two sides, because a uniform temperature satisfies it.
/// Returns the largest imbalance of a part and that of the body, relative to the [`turnover`].
fn imbalance(mesh: &Mesh, heat: &HeatBalance) -> f64 {
    let mut parts = vec![0.0; mesh.regions().len()];
    for (name, flow) in flows(heat) {
        let region = mesh.regions().iter().position(|region| region.name() == name);
        parts[region.unwrap_or_else(|| part_of(mesh, name))] += flow;
    }
    for tie in mesh.ties() {
        let through = heat.interfaces[tie.name()];
        parts[part_of(mesh, tie.dependent())] -= through;
        parts[part_of(mesh, tie.independent())] += through;
    }
    parts.iter().map(|rest| rest.abs()).fold(heat.net_flow().abs(), f64::max) / turnover(heat)
}

/// Checks a field that the elements contain: the temperature at every node of every element, which reads both sides of each tie, the heat through
/// each tie, and the balance of each part.
#[track_caller]
fn assert_exact(mesh: &Mesh, found: &SteadyTemperature, exact: &impl Exact, case: &str) {
    let (mut low, mut high, mut error) = (f64::INFINITY, f64::NEG_INFINITY, 0.0_f64);
    for e in 0..mesh.elements().len() {
        for &n in mesh.elements().nodes(e) {
            let value = exact.temperature(mesh.element_regions()[e], mesh.nodes()[n]);
            (low, high) = (low.min(value), high.max(value));
            error = error.max((found.values[n] - value).abs());
        }
    }
    let error = error / (high - low);
    let scale = turnover(&found.heat);
    let mut of_heat = imbalance(mesh, &found.heat);
    assert!(of_heat <= SOLVER_PRECISION, "{case}: imbalance of {of_heat:e}");
    assert_eq!(found.heat.interfaces.len(), mesh.ties().len(), "{case}");
    for tie in mesh.ties() {
        let p = part_of(mesh, tie.dependent());
        let expected = flow_out(mesh, tie.dependent(), |x| exact.flux(p, x));
        let through = found.heat.interfaces[tie.name()];
        let difference = (through - expected).abs() / scale;
        assert!(difference <= SOLVER_PRECISION, "{case}: {through} W, not {expected} W, at {}", tie.name());
        of_heat = of_heat.max(difference);
    }
    println!("{case}: temperature {error:.1e} of {:.0} K, heat {of_heat:.1e} of {scale:.1} W", high - low);
    assert!(error <= SOLVER_PRECISION, "{case}: temperature error {error:e}");
}

/// Checks the derivation of a field at some points of a part by central differences: its gradient, and `-∇·(k ∇T) = Q`. `step` is in m.
#[track_caller]
fn assert_heat_equation(exact: &impl Exact, part: usize, points: &[Vector], step: f64) {
    for &x in points {
        let shifted = |d: usize, by: f64| std::array::from_fn(|i| if i == d { x[i] + by } else { x[i] });
        let gradient = exact.gradient(part, x);
        let (mut divergence, mut scale) = (0.0, exact.source(part, x).abs());
        for d in 0..3 {
            let [up, down] = [step, -step].map(|by| exact.temperature(part, shifted(d, by)));
            let slope = (up - down) / (2.0 * step);
            let largest = length(gradient);
            assert!((slope - gradient[d]).abs() <= 1e-5 * largest, "part {part}: {slope}, {gradient:?}");
            let [up, down] = [step, -step].map(|by| exact.flux(part, shifted(d, by))[d]);
            divergence += (up - down) / (2.0 * step);
            scale += ((up - down) / (2.0 * step)).abs();
        }
        let source = exact.source(part, x);
        assert!((divergence - source).abs() <= 1e-5 * scale, "part {part}: {divergence}, {source} W/m³");
    }
}

/// Checks the conditions at a point of an interface with the unit normal `n` from the part `a` to the part `b`: the same normal flux on both sides,
/// and a jump of this flux times `resistance` in m² K/W.
#[track_caller]
fn assert_interface(exact: &impl Exact, [a, b]: [usize; 2], x: Vector, n: Vector, resistance: f64) {
    let [before, after] = [a, b].map(|part| dot(exact.flux(part, x), n));
    let scale = length(exact.flux(a, x)) + length(exact.flux(b, x));
    assert!((before - after).abs() <= 1e-12 * scale, "{before} and {after} W/m² at {x:?}");
    let jump = exact.temperature(a, x) - exact.temperature(b, x);
    assert!((jump - resistance * before).abs() <= 1e-11 * 500.0, "jump of {jump} K at {x:?}");
}

// Fields that the elements contain.

/// Two materials that meet at the plane `s = 0` of a [`Frame`] with the coordinates `ξ`, `η` and `s`. For a temperature `U(ξ, η)` on the lower side of the plane and a
/// flux `q(ξ, η)` through it from below,
///
/// ```text
/// T₁ = U - q s / k₁ + c₁ s² ,     T₂ = U - q R - q s / k₂ + c₂ s²
/// ```
///
/// have the flux `-k ∂T/∂s = q` on both sides of the plane and the jump `q R`. If `q` is linear and `U` quadratic, both are quadratic with the
/// sources `Q = -k (∂²U/∂ξ² + ∂²U/∂η² + 2 c)`, uniform in each part.
///
/// **Why a tie must reproduce these fields.** A tie demands `∫ λ (T₁ - T₂) dA = 0` for all multipliers λ instead of `T₁ = T₂`. For `R = 0` the field satisfies this,
/// and it satisfies the discrete equations if its flux `q` is one of the multipliers. Then it is the discrete solution, whatever the meshes on both sides. For linear elements,
/// `q` is uniform, so the constants are enough. For quadratic ones, `q` is linear: a space of multipliers without all linear functions gives an error here, on
/// every mesh, while it still reproduces uniform fluxes and converges only half an order more slowly. The multipliers near an edge with prescribed temperatures have to be
/// continued linearly for the same reason.
///
/// With a conductance `1/R`, the exchange `∫ (T₁ - T₂) (v₁ - v₂) / R dA` replaces the constraint, and the field is exact because it satisfies both conditions at the plane.
#[derive(Debug, Clone, Copy)]
struct Layered {
    frame: Frame,
    conductivities: [f64; 2],
    /// In m² K/W.
    resistance: f64,
    /// `U = u[0] + u[1] ξ + u[2] η + u[3] ξ² + u[4] ξ η + u[5] η²`.
    u: [f64; 6],
    /// `q = q[0] + q[1] ξ + q[2] η`.
    q: Vector,
    c: [f64; 2],
}

impl Layered {
    fn new(degree: Degree, frame: Frame) -> Self {
        let (u, q, c) = match degree {
            Degree::Linear => ([400.0, 500.0, -300.0, 0.0, 0.0, 0.0], [5000.0, 0.0, 0.0], [0.0; 2]),
            Degree::Quadratic => (
                [400.0, 500.0, -300.0, 6000.0, -9000.0, 4000.0],
                [5000.0, 90_000.0, -60_000.0],
                [20_000.0, -8000.0],
            ),
        };
        Self { frame, conductivities: [4.0, 30.0], resistance: 0.0, u, q, c }
    }

    /// Without heat through the plane.
    fn insulated(mut self) -> Self {
        self.q = [0.0; 3];
        self
    }

    /// Side of the plane on which a part lies. All parts after the first one lie above it.
    fn side(part: usize) -> usize {
        part.min(1)
    }

    fn through(&self, [xi, eta, _]: Vector) -> f64 {
        self.q[0] + self.q[1] * xi + self.q[2] * eta
    }
}

impl Exact for Layered {
    fn conductivity(&self, part: usize, _: f64) -> f64 {
        self.conductivities[Self::side(part)]
    }

    fn temperature(&self, part: usize, x: Vector) -> f64 {
        let (side, u) = (Self::side(part), self.u);
        let local @ [xi, eta, s] = self.frame.local(x);
        let below = u[0] + u[1] * xi + u[2] * eta + u[3] * xi * xi + u[4] * xi * eta + u[5] * eta * eta;
        let resistance = s / self.conductivities[side] + if side == 0 { 0.0 } else { self.resistance };
        below - self.through(local) * resistance + self.c[side] * s * s
    }

    fn gradient(&self, part: usize, x: Vector) -> Vector {
        let (side, u) = (Self::side(part), self.u);
        let local @ [xi, eta, s] = self.frame.local(x);
        let k = self.conductivities[side];
        let resistance = s / k + if side == 0 { 0.0 } else { self.resistance };
        self.frame.global([
            u[1] + 2.0 * u[3] * xi + u[4] * eta - self.q[1] * resistance,
            u[2] + u[4] * xi + 2.0 * u[5] * eta - self.q[2] * resistance,
            -self.through(local) / k + 2.0 * self.c[side] * s,
        ])
    }

    fn source(&self, part: usize, _: Vector) -> f64 {
        let side = Self::side(part);
        -2.0 * self.conductivities[side] * (self.u[3] + self.u[5] + self.c[side])
    }
}

#[test]
fn layered_field_satisfies_its_equations() {
    let (place, frame) = tilted();
    for resistance in [0.0, 2e-3] {
        let field = Layered { resistance, ..Layered::new(Degree::Quadratic, frame) };
        for (part, s) in [(0, -0.02), (1, 0.015)] {
            let points = [[0.01, 0.02, s], [0.05, 0.01, 0.5 * s]].map(|x| place.point(x));
            assert_heat_equation(&field, part, &points, 1e-4);
        }
        for x in [[0.0, 0.0, 0.0], [0.05, 0.01, 0.0], [0.03, 0.05, 0.0]] {
            assert_interface(&field, [0, 1], place.point(x), frame.axes[2], resistance);
        }
    }
}

/// Patch test across a tilted interface whose meshes have `cells`, with distorted elements. Nodes in both faces of the interface are shifted
/// independently of each other. Either side is the dependent one.
///
/// The sides of the body, which meet the edges of the interface, have prescribed temperatures or fluxes, in each part. Prescribed ones take the
/// multipliers from the edge of a dependent face. On the independent side, they make the other side follow given values.
fn check_patch(degree: Degree, cells: [[usize; 3]; 2], resistance: f64) {
    let (place, frame) = tilted();
    let linear = Layered::new(Degree::Linear, frame);
    let fields = match degree {
        Degree::Linear => vec![("linear", linear)],
        Degree::Quadratic => vec![("linear", linear), ("quadratic", Layered::new(degree, frame))],
    };
    let conductances = if resistance > 0.0 { named([("tie", 1.0 / resistance)]) } else { BTreeMap::new() };
    for ties in both_ways("lower_z1", "upper_z0") {
        let mesh = tied(stacked(degree, SECTION, HEIGHTS, cells, &place), std::slice::from_ref(&ties));
        for (name, field) in &fields {
            let field = Layered { resistance, ..*field };
            for held in [[false, false], [true, false], [false, true], [true, true]] {
                let is_held = |surface: &str| match surface {
                    "lower_z0" | "upper_z1" => true,
                    _ => held[part_of(&mesh, surface)],
                };
                let found = solve_for(&mesh, &field, conductances.clone(), is_held);
                let case = format!(
                    "{degree:?}, {name}, {cells:?}, {} depends, sides held: {held:?}, R = {resistance}",
                    ties.dependent
                );
                assert_exact(&mesh, &found, &field, &case);
            }
        }
    }
}

/// See [`Layered`] and [`check_patch`].
#[test]
fn linear_elements_reproduce_a_uniform_flux() {
    for (m, n) in [(3, 9), (9, 3), (4, 6)] {
        check_patch(Degree::Linear, ratio(m, n), 0.0);
    }
}

/// Uniform and linear fluxes, see [`Layered`] and [`check_patch`].
#[test]
fn quadratic_elements_reproduce_a_linear_flux() {
    for (m, n) in [(3, 9), (4, 6)] {
        check_patch(Degree::Quadratic, ratio(m, n), 0.0);
    }
}

/// See [`quadratic_elements_reproduce_a_linear_flux`].
#[test]
fn quadratic_elements_reproduce_a_linear_flux_from_a_finer_part() {
    check_patch(Degree::Quadratic, ratio(9, 3), 0.0);
}

/// The jump at a tie with a conductance follows the flux exactly, also where it varies: `T₁ - T₂ = q / h`. The conductances give `h ℓ / k` = 0.4, 40 and 4000 with the
/// larger cells of ℓ = 20 mm and the lower conductivity `k` = 4 W/(m K).
#[test]
fn jump_at_a_tie_with_a_conductance_is_exact() {
    for conductance in [80.0, 8e3, 8e5] {
        for degree in DEGREES {
            check_patch(degree, ratio(3, 5), 1.0 / conductance);
        }
    }
}

/// Resistances in series through two kinds of interfaces: `left` and `middle` share their nodes, and the mesh is split between them, while `right` is tied
/// to `middle`. In 1e-3 m² K/W, the layers have `0.02 / 10 = 2`, `0.01 / 5 = 2` and `0.03 / 20 = 1.5`, the joint `1 / 400 = 2.5` and the tie `1 / 500 = 2` or nothing. With 100 K for
/// the sum of 10 and 80 K for the sum of 8, the flux is 10⁴ W/m², and the temperature falls by 20, 25, 20, 20 or 0, and 15 K.
///
/// The region of the dependent surface is listed last, so that the heat through the tie is negative.
#[test]
fn tied_and_split_interfaces_in_series() {
    let y = [0.0, 0.01, 0.02, 0.03];
    for degree in DEGREES {
        let layers = distorted_grid(degree, [&[0.0, 0.01, 0.02, 0.03], &y, &y], 0.15, &[0.02]);
        let layers = divide(layers, ["left", "middle"], "joint", |x| x[0] > 0.02);
        let right = cuboid(degree, "right", [0.03, 0.0, 0.0], [0.06, 0.03, 0.03], [3, 5, 4]);
        let mesh = tied(join([layers, right]), &[tie("tie", "right_x0", "x1")]);
        let split = mesh.split(&["joint"]).expect("internal surface");
        assert_eq!(split.ties().len(), 1);
        for (conductance, jump) in [(Some(500.0), 20.0), (None, 0.0)] {
            let mut model = ConductionModel {
                conductivities: named(
                    [("left", 10.0), ("middle", 5.0), ("right", 20.0)].map(|(n, k)| (n, isotropic(k))),
                ),
                conductances: named([("joint", 400.0)]),
                prescribed: ["x0".to_owned(), "right_x1".to_owned()].into(),
                ..Default::default()
            };
            model.conductances.extend(conductance.map(|value| ("tie".to_owned(), value)));
            let hot = 380.0 + jump;
            let temperatures = named([("x0", Value::Uniform(hot)), ("right_x1", Value::Uniform(300.0))]);
            let found = solve(&split, &model, &ThermalLoads { temperatures, ..Default::default() });
            let exact = |part: usize, x: f64| match part {
                0 => hot - 1000.0 * x,
                1 => hot - 45.0 - 2000.0 * (x - 0.02),
                _ => 300.0 + 500.0 * (0.06 - x),
            };
            for e in 0..split.elements().len() {
                for &n in split.elements().nodes(e) {
                    let expected = exact(split.element_regions()[e], split.nodes()[n][0]);
                    let error = (found.values[n] - expected).abs() / (hot - 300.0);
                    assert!(error <= SOLVER_PRECISION, "{degree:?}, {conductance:?}: {error:e}");
                }
            }
            // 10⁴ W/m² on 9 cm².
            for (name, heat) in [("joint", 9.0), ("tie", -9.0)] {
                let through = found.heat.interfaces[name];
                assert!((through - heat).abs() <= SOLVER_PRECISION * 9.0, "{name}: {through} W");
            }
        }
    }
}

/// A tie holds the temperature of a part that has no other condition, unless its conductance is zero. Then each part has the temperature of its own end, and no
/// heat flows.
#[test]
fn a_tie_without_conductance_insulates() {
    let (place, _) = tilted();
    let mesh = tied(
        stacked(Degree::Quadratic, SECTION, HEIGHTS, ratio(3, 4), &place),
        &[tie("tie", "upper_z0", "lower_z1")],
    );
    let mut model = ConductionModel {
        conductivities: named([("lower", isotropic(4.0)), ("upper", isotropic(30.0))]),
        prescribed: ["lower_z0".to_owned()].into(),
        ..Default::default()
    };
    let loads =
        ThermalLoads { temperatures: named([("lower_z0", Value::Uniform(400.0))]), ..Default::default() };
    let found = solve(&mesh, &model, &loads);
    assert!(found.values.iter().all(|t| (t - 400.0).abs() <= SOLVER_PRECISION * 400.0), "uniform");

    model.conductances.insert("tie".into(), 0.0);
    let error = SteadyConduction::new(&mesh, &model, &SparseCholesky).err();
    assert_eq!(error, Some(ThermalError::Floating("upper".into())));

    model.prescribed.insert("upper_z1".into());
    let temperatures = named([("lower_z0", Value::Uniform(400.0)), ("upper_z1", Value::Uniform(300.0))]);
    let found = solve(&mesh, &model, &ThermalLoads { temperatures, ..Default::default() });
    for (e, &part) in mesh.element_regions().iter().enumerate() {
        for &n in mesh.elements().nodes(e) {
            let error = (found.values[n] - [400.0, 300.0][part]).abs();
            assert!(error <= SOLVER_PRECISION * 100.0, "{error:e} K in part {part}");
        }
    }
    assert_eq!(found.heat.interfaces["tie"], 0.0);
}

/// A tie reports what it joins: the common area, here `|a × b|` for a parallelogram, and the largest distance between the surfaces, which is only rounding
/// between planes. No node has to move then.
#[test]
fn a_tie_describes_its_geometry() {
    let (place, _) = tilted();
    let [a, b] = [[SECTION[0], 0.0, 0.0], [0.0, SECTION[1], 0.0]].map(|v| place.direction(v));
    let area = length(cross(a, b));
    for degree in DEGREES {
        let data = stacked(degree, SECTION, HEIGHTS, ratio(3, 4), &place);
        for ties in both_ways("lower_z1", "upper_z0") {
            let mesh = tied(data.clone(), std::slice::from_ref(&ties));
            let [found] = mesh.ties() else { panic!("one tie") };
            assert_eq!(
                [found.name(), found.dependent(), found.independent()],
                ["tie", &ties.dependent, &ties.independent]
            );
            assert!((found.covered_area() / area - 1.0).abs() <= 1e-10, "{} m²", found.covered_area());
            assert!(found.largest_gap() <= 1e-14, "{} m", found.largest_gap());
            for (before, after) in data.nodes.iter().zip(mesh.nodes()) {
                let by: Vector = std::array::from_fn(|d| after[d] - before[d]);
                assert!(length(by) <= 1e-14, "moved by {by:?}");
            }
        }
    }
}

/// Parts with a small gap of uniform width δ between them. The tie closes it by moving the vertices of its dependent side into the plane of the other one, so that
/// both parts touch there, and the field of [`Layered`] with its plane at the independent side is exact again.
#[test]
fn a_tie_closes_a_uniform_gap() {
    const GAP: f64 = 2e-5;
    for degree in DEGREES {
        let lower = cuboid(degree, "lower", [0.0, 0.0, -0.025], [0.06, 0.05, 0.0], [3, 3, 2]);
        let upper = cuboid(degree, "upper", [0.0, 0.0, GAP], [0.06, 0.05, 0.03], [5, 4, 2]);
        let data = join([lower, upper]);
        for (ties, plane) in both_ways("lower_z1", "upper_z0").into_iter().zip([GAP, 0.0]) {
            let mesh = tied(data.clone(), std::slice::from_ref(&ties));
            let found = mesh.ties()[0].largest_gap();
            assert!((found / GAP - 1.0).abs() <= 1e-9, "{degree:?}: gap of {found} m");
            let surface = mesh.surface(&ties.dependent).expect("existing surface");
            for node in surface.facets().iter().flat_map(|facet| mesh.face_nodes(facet.face)) {
                let z = mesh.nodes()[node][2];
                assert!((z - plane).abs() <= 1e-9 * GAP, "{degree:?}: node at {z} m, not {plane} m");
            }
            let frame = Frame::new([0.0, 0.0, plane], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
            let field = Layered::new(degree, frame);
            let is_held = |surface: &str| ["lower_z0", "upper_z1"].contains(&surface);
            let found = solve_for(&mesh, &field, BTreeMap::new(), is_held);
            assert_exact(&mesh, &found, &field, &format!("{degree:?}, gap, {} depends", ties.dependent));
        }
    }
}

// Several ties that meet.

/// Three parts that meet at one edge, with a tie between each two: `a` lies below the plane x = 30 mm, and above it `b` and `c` meet at y = 20 mm. Their field is that
/// of [`Layered`] with this plane. Above it, one smooth field continues through `b` and `c`, so that the plane between them also carries a flux that
/// quadratic elements contain.
///
/// A node on the common edge belongs to two ties on each part, but only one of them can determine it. Either side of each tie is the dependent one, also in a circle: `a` on `b`, `b` on
/// `c` and `c` on `a`.
#[test]
fn three_parts_meet_at_an_edge() {
    const PAIRS: [[&str; 2]; 3] = [["a_low", "b_x0"], ["a_high", "c_x0"], ["b_y1", "c_y0"]];
    let place = Affine { shift: [0.1, 0.0, -0.1], ..Affine::tilt([0.2, 0.3], [0.4, -0.6]) };
    let [along, up] = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|v| place.direction(v));
    let frame = Frame::new(place.point([0.03, 0.02, 0.0]), along, up);
    for degree in DEGREES {
        // The face of `a` is divided at y = 20 mm, so its elements are not distorted.
        let y = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05];
        let mut a = grid(degree, [&[0.0, 0.015, 0.03], &y, &[0.0, 0.012, 0.027, 0.04]]);
        add_part(&mut a, "x1", "low", |x| x[1] < 0.02);
        add_part(&mut a, "x1", "high", |x| x[1] > 0.02);
        a.surfaces.retain(|(name, _)| name != "x1");
        let b = cuboid(degree, "b", [0.03, 0.0, 0.0], [0.06, 0.02, 0.04], [3, 3, 4]);
        let c = cuboid(degree, "c", [0.03, 0.02, 0.0], [0.06, 0.05, 0.04], [4, 3, 5]);
        let data = moved(join([part(a, "a"), b, c]), |x| place.point(x));
        let field = Layered::new(degree, frame);
        for_all_directions(&PAIRS, |ties, directions| {
            let mesh = tied(data.clone(), ties);
            // The bottom is held, where the edge ends, and the top has fluxes.
            let is_held = |surface: &str| ["a_x0", "c_x1", "a_z0", "b_z0", "c_z0"].contains(&surface);
            let found = solve_for(&mesh, &field, BTreeMap::new(), is_held);
            assert_exact(&mesh, &found, &field, &format!("{degree:?}, three parts, {directions}"));
        });
    }
}

/// Up to four parts around the edge x = y = 0, one in each quadrant. With the conductivity `k = p(x) r(y)`, where `p` and `r` have one value on each side of zero,
///
/// ```text
/// T = T₀ + α x / p(x) + β y / r(y) + γ z
/// ```
///
/// is continuous. At the plane x = 0, the flux `-k ∂T/∂x = -α r(y)` is the same on both sides, and so is `-β p(x)` at y = 0. The heat equation holds without sources, because T is linear in each
/// quadrant.
///
/// A part is numbered by its quadrant: bit 0 for x > 0 and bit 1 for y > 0.
struct Quadrants {
    frame: Frame,
    parts: Vec<usize>,
}

impl Quadrants {
    const P: [f64; 2] = [2.0, 7.0];
    const R: [f64; 2] = [3.0, 1.0];
    const NAMES: [&str; 4] = ["sw", "se", "nw", "ne"];

    fn factors(&self, part: usize) -> [f64; 2] {
        let quadrant = self.parts[part];
        [Self::P[quadrant & 1], Self::R[quadrant >> 1]]
    }
}

impl Exact for Quadrants {
    fn conductivity(&self, part: usize, _: f64) -> f64 {
        let [p, r] = self.factors(part);
        p * r
    }

    fn temperature(&self, part: usize, x: Vector) -> f64 {
        let ([p, r], [x, y, z]) = (self.factors(part), self.frame.local(x));
        400.0 + 3000.0 * x / p - 2000.0 * y / r + 400.0 * z
    }

    fn gradient(&self, part: usize, _: Vector) -> Vector {
        let [p, r] = self.factors(part);
        self.frame.global([3000.0 / p, -2000.0 / r, 400.0])
    }

    fn source(&self, _: usize, _: Vector) -> f64 {
        0.0
    }
}

#[test]
fn quadrants_satisfy_their_equations() {
    let (place, _) = tilted();
    let frame = Frame::new(place.shift, place.direction([1.0, 0.0, 0.0]), place.direction([0.0, 1.0, 0.0]));
    let field = Quadrants { frame, parts: vec![0, 1, 2, 3] };
    for (planes, axis) in [([[0, 1], [2, 3]], 0), ([[0, 2], [1, 3]], 1)] {
        for (pair, along) in planes.into_iter().zip([-0.01, 0.02]) {
            let mut local = [along, along, 0.004];
            local[axis] = 0.0;
            let offset = frame.global(local);
            let x = std::array::from_fn(|i| frame.origin[i] + offset[i]);
            assert_interface(&field, pair, x, frame.axes[axis], 0.0);
        }
    }
    for part in 0..4 {
        assert_heat_equation(&field, part, &[[0.01, 0.02, 0.03]], 1e-3);
    }
}

/// Patch test for some of the [`Quadrants`]: `sw` with its two neighbours, so that two of its surfaces that share an edge are tied, and all four.
///
/// Parts in opposite quadrants touch only at the edge. Nodes of both can lie at the same place there, at least at its ends, without a tie between these parts. The ties to their
/// common neighbours connect them.
#[test]
fn ties_share_an_edge_of_one_part() {
    const TIES: [[&str; 2]; 4] =
        [["sw_x1", "se_x0"], ["sw_y1", "nw_y0"], ["se_y1", "ne_y0"], ["nw_x1", "ne_x0"]];
    const CELLS: [[usize; 3]; 4] = [[3, 3, 4], [2, 4, 3], [4, 2, 5], [3, 5, 2]];
    let place = Affine { shift: [0.1, -0.2, 0.3], ..Affine::tilt([0.0, 0.0], [0.5, 0.7]) };
    let frame = Frame::new(place.shift, place.direction([1.0, 0.0, 0.0]), place.direction([0.0, 1.0, 0.0]));
    for degree in DEGREES {
        for (parts, ties) in [(vec![0, 1, 2], &TIES[..2]), (vec![0, 1, 2, 3], &TIES[..])] {
            let quadrant = |&q: &usize| {
                let [x, y] = [q & 1, q >> 1].map(|above| if above == 1 { [0.0, 0.03] } else { [-0.02, 0.0] });
                cuboid(degree, Quadrants::NAMES[q], [x[0], y[0], 0.0], [x[1], y[1], 0.04], CELLS[q])
            };
            let data = moved(join(parts.iter().map(quadrant)), |x| place.point(x));
            let field = Quadrants { frame, parts };
            for_all_directions(ties, |ties, directions| {
                let mesh = tied(data.clone(), ties);
                let is_held =
                    |surface: &str| ["sw_x0", "sw_z0", "se_z0", "nw_z0", "ne_z0"].contains(&surface);
                let found = solve_for(&mesh, &field, BTreeMap::new(), is_held);
                let case = format!("{degree:?}, {} parts, {directions}", field.parts.len());
                assert_exact(&mesh, &found, &field, &case);
            });
        }
    }
}

// Surfaces of different size.

/// Plate of 60 x 50 x 10 mm with a turned chip of 24 x 18 x 8 mm, whose edges run across the faces of the plate.
const MOUNTED: Mounted =
    Mounted { plate: [0.06, 0.05, 0.01], chip: [0.024, 0.018, 0.008], centre: [0.032, 0.024], angle: 0.35 };

/// Fields of [`Layered`] without heat through the plane of the interface. The exposed part of the plate is insulated, and for these fields it may be, so they are
/// exact although the surfaces differ in size. The temperature varies along the interface, and heat flows past it.
///
/// The constraint holds for these fields with any multipliers, because both sides have the same temperature at every point. So this also holds if the larger surface is the dependent one. Its
/// vertices beside the chip must stay free, and the integrals over the partly covered faces must end at the edges of the chip: on both sides the same points.
///
/// The common area is that of the chip.
#[test]
fn chip_on_a_larger_plate_follows_its_temperature() {
    let frame = Frame::new([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    let area = MOUNTED.chip[0] * MOUNTED.chip[1];
    for degree in DEGREES {
        let field = Layered::new(degree, frame).insulated();
        for (cells, ties) in [
            ([[6, 5, 1], [5, 4, 2]], tie("tie", "chip_z0", "plate_z1")),
            ([[13, 11, 2], [4, 3, 1]], tie("tie", "chip_z0", "plate_z1")),
            ([[13, 11, 2], [4, 3, 1]], tie("tie", "plate_z1", "chip_z0")),
        ] {
            let mesh = tied(MOUNTED.mesh(degree, cells), std::slice::from_ref(&ties));
            let covered = mesh.ties()[0].covered_area();
            assert!((covered / area - 1.0).abs() <= 1e-10, "{covered} m²");
            let found = solve_for(&mesh, &field, BTreeMap::new(), |surface| surface == "plate_z0");
            let case = format!("{degree:?}, chip, {cells:?}, {} depends", ties.dependent);
            assert_exact(&mesh, &found, &field, &case);
        }
    }
}

/// The faces of this plate have 15 and 17 mm, and the chip covers all faces around a vertex nowhere. If the plate is the dependent side, such a tie could
/// lose all its multipliers, and with them its effect. It must either refuse this or still hold the temperature of the chip, which has no other condition.
#[test]
fn a_tie_never_loses_its_effect() {
    let frame = Frame::new([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    for degree in DEGREES {
        let data = MOUNTED.mesh(degree, [[4, 3, 1], [4, 3, 2]]);
        match Mesh::with_ties(data, &[tie("glue", "plate_z1", "chip_z0")]) {
            Err(error) => assert!(error.to_string().contains("glue"), "{error}"),
            Ok(mesh) => {
                let uniform = Layered {
                    u: [400.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    c: [0.0; 2],
                    ..Layered::new(degree, frame)
                };
                let uniform = uniform.insulated();
                let found = solve_for(&mesh, &uniform, BTreeMap::new(), |surface| surface == "plate_z0");
                let error = found.values.iter().map(|t| (t - 400.0).abs()).fold(0.0, f64::max);
                assert!(error <= SOLVER_PRECISION * 400.0, "{degree:?}: {error:e} K");
            }
        }
    }
}

/// Plate with a chip that releases 20 W. The bottom of the plate has 300 K.
fn heated(mesh: &Mesh) -> SteadyTemperature {
    let model = ConductionModel {
        conductivities: named([("plate", isotropic(20.0)), ("chip", isotropic(120.0))]),
        prescribed: ["plate_z0".to_owned()].into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: named([("plate_z0", Value::Uniform(300.0))]),
        sources: named([("chip", Value::Uniform(20.0 / MOUNTED.chip.iter().product::<f64>()))]),
        ..Default::default()
    };
    solve(mesh, &model, &loads)
}

/// Mean temperature of the chip above the bottom of the plate in K.
fn mean_rise(mesh: &Mesh, found: &SteadyTemperature) -> f64 {
    let chip = mesh.region("chip").expect("existing region");
    let index = mesh.regions().iter().position(|region| region == chip).expect("existing region");
    integrals_by_region(mesh, &found.values, |_, _| 1.0)[index] / mesh.volume(chip) - 300.0
}

/// The mesh of the plate and the chip in one piece, with cells of `2 mm / n`, for a chip that is not turned. Its edges lie between elements of the plate.
fn merged_chip(degree: Degree, n: usize) -> Mesh {
    let planes = |length: f64, cells: usize| {
        (0..=cells * n).map(|i| length * i as f64 / (cells * n) as f64).collect::<Vec<_>>()
    };
    let z: Vec<_> = planes(0.018, 9).iter().map(|z| z - 0.01).collect();
    let data = grid(degree, [&planes(0.06, 30), &planes(0.05, 25), &z]);
    let is_beside = |[x, y, z]: Vector| z > 0.0 && ((x - 0.032).abs() > 0.012 || (y - 0.025).abs() > 0.009);
    let mut mesh = divide(without(&data, is_beside), ["plate", "chip"], "contact", |x| x[2] > 0.0);
    validation::meshes::add_faces(&mut mesh, "plate_z0", |x| x[2] == -0.01);
    Mesh::new(mesh).expect("valid mesh")
}

/// The heat of the chip reaches the plate through the tie, `-20 W` from the plate to the chip, on any mesh. Its mean temperature agrees with that of a mesh in one piece.
///
/// **Limit.** At the edges of the chip, the flux grows like `r^(-1/3)` with the distance, so that energies converge like `h^(4/3)` in uniform meshes of any degree. The mean temperature of the chip is such an
/// energy, `∫ Q (T - T₀) dV / 20 W`. In one piece, it approaches its limit from below, because the solution minimizes the potential. Meshes with cells of 2 and 1 mm therefore bracket the error: with the ratio
/// `2^(4/3) = 2.52` of their errors, the limit lies `(fine - coarse) / 1.52` above the finer one. The tied meshes have cells of about 2 mm in the coarser part. The tie adds an error of the same order at the same edges, so
/// the limit is twice the error of the mesh of 2 mm in one piece.
#[test]
#[ignore = "slow: a fine mesh in one piece"]
fn heat_of_a_chip_enters_a_larger_plate() {
    let chip = Mounted { centre: [0.032, 0.025], angle: 0.0, ..MOUNTED };
    for degree in DEGREES {
        let [coarse, fine] = [1, 2].map(|n| {
            let mesh = merged_chip(degree, n);
            mean_rise(&mesh, &heated(&mesh))
        });
        let limit = fine + (fine - coarse) / (2.0_f64.powf(4.0 / 3.0) - 1.0);
        for cells in [[[31, 26, 5], [7, 5, 3]], [[31, 26, 5], [17, 13, 5]]] {
            for ties in both_ways("chip_z0", "plate_z1") {
                let mesh = tied(chip.mesh(degree, cells), std::slice::from_ref(&ties));
                let found = heated(&mesh);
                let case = format!("{degree:?}, {cells:?}, {} depends", ties.dependent);
                let through =
                    found.heat.interfaces["tie"] * if ties.dependent == "chip_z0" { 1.0 } else { -1.0 };
                assert!((through / 20.0 - 1.0).abs() <= SOLVER_PRECISION, "{case}: {through} W");
                assert!((found.heat.prescribed["plate_z0"] / 20.0 + 1.0).abs() <= SOLVER_PRECISION, "{case}");
                let rise = mean_rise(&mesh, &found);
                println!("{case}: {rise:.5} K; in one piece {coarse:.5} and {fine:.5} K, limit {limit:.5} K");
                assert!((rise - limit).abs() <= 2.0 * (limit - coarse), "{case}: {rise} K, limit {limit} K");
            }
        }
    }
}

// Meshes that match.

/// Sources `Q_i = S_i 2 y / L` in both parts of a body with matching meshes, in one piece or with a tie, where L is its length along y. The end `x0` has 300 K, and with `held` also the
/// side `y0`, which meets the interface. Returns the temperatures at the nodes of all elements, and the work `∫ Q (T - 300 K) dV`.
///
/// Q is linear, so that the rules of the load and of this work integrate its products with the temperature exactly.
fn matching(degree: Degree, cells: usize, held: bool, ties: Option<&TiedSurfaces>) -> (Vec<f64>, f64) {
    const SOURCES: [f64; 2] = [3e6, 1e6];
    const LENGTH: f64 = 0.05;
    let source = |part: usize, x: Vector| SOURCES[part] * 2.0 * x[1] / LENGTH;
    let [lower, upper] = [0, 1].map(|part| move |x: Vector| source(part, x));
    let planes = |length: f64, n: usize| (0..=n).map(|i| length * i as f64 / n as f64).collect::<Vec<_>>();
    let (x, y, z) = (planes(0.06, 2 * cells), planes(LENGTH, cells), planes(0.04, cells));
    let data = distorted_grid(degree, [&x, &y, &z], 0.15, &[x[cells]]);
    let data = divide(data, ["lower", "upper"], "joint", |p| p[0] > 0.03);
    let (mesh, names) = match ties {
        None => (Mesh::new(data).expect("valid mesh"), vec!["x0", "y0"]),
        Some(ties) => {
            (tied(separate(&data), std::slice::from_ref(ties)), vec!["lower_x0", "lower_y0", "upper_y0"])
        }
    };
    let names: Vec<_> = names.into_iter().filter(|name| held || name.ends_with("x0")).collect();
    let model = ConductionModel {
        conductivities: named([("lower", isotropic(4.0)), ("upper", isotropic(30.0))]),
        prescribed: names.iter().map(|&name| name.to_owned()).collect(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: names.iter().map(|&name| (name.to_owned(), Value::Uniform(300.0))).collect(),
        sources: named([("lower", Value::Function(&lower)), ("upper", Value::Function(&upper))]),
        ..Default::default()
    };
    let found = solve(&mesh, &model, &loads);
    let rises: Vec<_> = found.values.iter().map(|value| value - 300.0).collect();
    let work = integrals_by_region(&mesh, &rises, source).iter().sum();
    // The separate parts keep the order of the elements in each region.
    let elements = mesh.regions().iter().flat_map(|region| region.elements());
    (elements.flat_map(|&e| mesh.elements().nodes(e)).map(|&n| found.values[n]).collect(), work)
}

/// A tie between matching meshes gives the solution of the mesh in one piece: the jump is a linear combination of the shape functions of the nodes at the interface, and there is one condition for each of them.
/// At an edge with prescribed temperatures, the jump is zero anyway, and the other nodes keep their conditions.
#[test]
fn matching_meshes_are_joined_exactly() {
    for (degree, held) in DEGREES.into_iter().flat_map(|degree| [(degree, false), (degree, true)]) {
        let (expected, _) = matching(degree, 4, held, None);
        let highest = expected.iter().copied().fold(0.0, f64::max);
        for ties in both_ways("lower_joint", "upper_joint") {
            let (found, _) = matching(degree, 4, held, Some(&ties));
            assert_eq!(found.len(), expected.len());
            let error = found.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            let error = error / (highest - 300.0);
            let case = format!("{degree:?}, {} depends, held: {held}", ties.dependent);
            println!("{case}: {error:.1e}");
            assert!(error <= SOLVER_PRECISION, "{case}: {error:e}");
        }
    }
}

/// The same for a chip that covers only a part of the plate, whose whole upper face is tied. The edges beside the chip have no condition and must not disturb those at its rim.
#[test]
fn a_chip_on_matching_faces_is_joined_exactly() {
    for degree in DEGREES {
        let data = chip_in_one_piece(degree);
        let rises = |mesh: &Mesh, base: &str| {
            let model = ConductionModel {
                conductivities: named([("plate", isotropic(20.0)), ("chip", isotropic(120.0))]),
                prescribed: [base.to_owned()].into(),
                ..Default::default()
            };
            let loads = ThermalLoads {
                temperatures: named([(base, Value::Uniform(300.0))]),
                sources: named([("chip", Value::Uniform(1e7))]),
                ..Default::default()
            };
            let found = solve(mesh, &model, &loads).values;
            let elements = mesh.regions().iter().flat_map(|region| region.elements());
            elements.flat_map(|&e| mesh.elements().nodes(e)).map(|&n| found[n] - 300.0).collect::<Vec<_>>()
        };
        let expected = rises(&Mesh::new(data.clone()).expect("valid mesh"), "base");
        let highest = expected.iter().copied().fold(0.0, f64::max);
        for ties in both_ways("plate_top", "chip_top") {
            let found = rises(&tied(separate(&data), std::slice::from_ref(&ties)), "plate_base");
            let error = found.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / highest;
            assert!(error <= SOLVER_PRECISION, "{degree:?}, {} depends: {error:e}", ties.dependent);
        }
    }
}

// Smooth fields that no element contains.

/// Two materials that meet at the plane `s = 0` of a [`Frame`]. With `h = cos(a ξ + 0.3) cos(b η - 0.2)`,
///
/// ```text
/// T_i = 400 + A h (cos(w s) - κ sin(w s) / k_i)
/// ```
///
/// is continuous and has the flux `-k_i ∂T/∂s = A κ w h` through the plane, from both sides. Since `ΔT = -(a² + b² + w²) (T - 400)`, the sources are `Q_i = k_i (a² + b² + w²) (T_i - 400)`.
struct Wavy {
    frame: Frame,
    conductivities: [f64; 2],
}

impl Wavy {
    /// The wave numbers a, b and w in 1/m, A in K and κ in W/(m K).
    const WAVES: Vector = [20.0, 25.0, 22.0];
    const AMPLITUDE: f64 = 40.0;
    const KAPPA: f64 = 3.0;

    fn phases(&self, x: Vector) -> [(f64, f64); 3] {
        let [xi, eta, s] = self.frame.local(x);
        let [a, b, w] = Self::WAVES;
        [(a * xi + 0.3).sin_cos(), (b * eta - 0.2).sin_cos(), (w * s).sin_cos()]
    }
}

impl Exact for Wavy {
    fn conductivity(&self, part: usize, _: f64) -> f64 {
        self.conductivities[part]
    }

    fn temperature(&self, part: usize, x: Vector) -> f64 {
        let [(_, cos_a), (_, cos_b), (sin, cos)] = self.phases(x);
        400.0 + Self::AMPLITUDE * cos_a * cos_b * (cos - Self::KAPPA * sin / self.conductivities[part])
    }

    fn gradient(&self, part: usize, x: Vector) -> Vector {
        let [(sin_a, cos_a), (sin_b, cos_b), (sin, cos)] = self.phases(x);
        let ([a, b, w], share) = (Self::WAVES, Self::KAPPA / self.conductivities[part]);
        let along = cos - share * sin;
        let local = [
            -a * sin_a * cos_b * along,
            -b * cos_a * sin_b * along,
            -w * cos_a * cos_b * (sin + share * cos),
        ];
        self.frame.global(local.map(|g| Self::AMPLITUDE * g))
    }

    fn source(&self, part: usize, x: Vector) -> f64 {
        let squares: f64 = Self::WAVES.iter().map(|w| w * w).sum();
        self.conductivities[part] * squares * (self.temperature(part, x) - 400.0)
    }
}

#[test]
fn wavy_field_satisfies_its_equations() {
    let (place, frame) = tilted();
    let field = Wavy { frame, conductivities: [2.0, 9.0] };
    for (part, s) in [(0, -0.02), (1, 0.015)] {
        let points = [[0.01, 0.02, s], [0.05, 0.01, 0.5 * s]].map(|x| place.point(x));
        assert_heat_equation(&field, part, &points, 2e-5);
    }
    for x in [[0.0, 0.0, 0.0], [0.05, 0.01, 0.0], [0.03, 0.05, 0.0]] {
        assert_interface(&field, [0, 1], place.point(x), frame.axes[2], 0.0);
    }
}

/// Errors of the temperature and of its gradient in the L2 norm: of a solution, and of the field that has the exact temperature at every node.
fn l2_errors(mesh: &Mesh, found: &SteadyTemperature, exact: &impl Exact) -> [[f64; 2]; 2] {
    let mut at_nodes = vec![0.0; mesh.nodes().len()];
    for (e, &part) in mesh.element_regions().iter().enumerate() {
        for &n in mesh.elements().nodes(e) {
            at_nodes[n] = exact.temperature(part, mesh.nodes()[n]);
        }
    }
    [&found.values, &at_nodes].map(|values| {
        [
            l2_error_by_region(mesh, values, |part, x| exact.temperature(part, x)),
            gradient_error_by_region(mesh, values, |part, x| exact.gradient(part, x)),
        ]
    })
}

/// Checks the orders of the errors on meshes whose cells are `1 / cells` in size. Elements of degree p have the order `p + 1` for the temperature and `p` for its gradient, if the multipliers
/// contain all polynomials of degree `p - 1`.
///
/// On meshes that an ordinary test can afford, some terms of higher order still add to the leading one. The field with exact nodal values has the same ones, and its orders are those of
/// theory in the limit. An error that a tie adds appears in the comparison with this field: if the order of the gradient were lower by one half, its error would
/// grow in proportion to this reference by the factor √2 each time the cells are halved.
#[track_caller]
fn assert_orders(degree: Degree, errors: &[[[f64; 2]; 2]], cells: &[usize], case: &str) {
    let expected = if degree == Degree::Linear { [2.0, 1.0] } else { [3.0, 2.0] };
    for (i, quantity) in ["temperature", "gradient"].into_iter().enumerate() {
        let [solution, reference] = [0, 1].map(|j| errors.iter().map(|e| e[j][i]).collect::<Vec<_>>());
        let [found, best] = [&solution, &reference].map(|errors| orders(errors, cells));
        println!(
            "{case}: {quantity} {}, orders {found:.2?}; exact at nodes {}, {best:.2?}",
            short(&solution),
            short(&reference)
        );
        let last = found.len() - 1;
        assert!(found[last] >= expected[i] - 0.15, "{case}: orders of the {quantity} {found:?}");
        assert!(found[last] >= best[last] - 0.15, "{case}: {quantity} {found:?}, exact at nodes {best:?}");
    }
}

fn check_wavy(degree: Degree, [m, n]: [usize; 2], levels: &[usize], held: bool) {
    let (place, frame) = tilted();
    let field = Wavy { frame, conductivities: [2.0, 9.0] };
    for ties in both_ways("lower_z1", "upper_z0") {
        let errors: Vec<_> = levels
            .iter()
            .map(|&level| {
                let cells = [m, n].map(|n| [n * level, n * level, n * level / 2]);
                let data = stacked_smoothly(degree, SECTION, HEIGHTS, cells, &place);
                let mesh = tied(data, std::slice::from_ref(&ties));
                let ends = ["lower_z0", "upper_z1"];
                let found = solve_for(&mesh, &field, BTreeMap::new(), |name| held || ends.contains(&name));
                let rest = imbalance(&mesh, &found.heat);
                assert!(rest <= SOLVER_PRECISION, "imbalance of {rest:e}");
                l2_errors(&mesh, &found, &field)
            })
            .collect();
        let case = format!("{degree:?}, {m}:{n}, {} depends, sides held: {held}", ties.dependent);
        assert_orders(degree, &errors, levels, &case);
    }
}

/// Both choices of the dependent side. The coarser one is the critical choice: fewer multipliers, and the finer side can follow them less freely.
#[test]
fn linear_elements_converge_across_a_tie() {
    check_wavy(Degree::Linear, [1, 2], &[4, 6, 10], false);
}

/// See [`linear_elements_converge_across_a_tie`].
#[test]
fn quadratic_elements_converge_across_a_tie() {
    check_wavy(Degree::Quadratic, [1, 3], &[2, 4], false);
}

/// See [`linear_elements_converge_across_a_tie`]. With held sides, the multipliers at the edge of the interface are missing.
#[test]
#[ignore = "slow: 3 meshes for each of 4 cases"]
fn linear_elements_converge_across_a_tie_on_finer_meshes() {
    for held in [false, true] {
        check_wavy(Degree::Linear, [1, 3], &[4, 6, 10], held);
    }
}

/// See [`linear_elements_converge_across_a_tie_on_finer_meshes`].
#[test]
#[ignore = "slow: 3 meshes for each of 4 cases"]
fn quadratic_elements_converge_across_a_tie_on_finer_meshes() {
    for held in [false, true] {
        check_wavy(Degree::Quadratic, [1, 3], &[2, 4, 6], held);
    }
}

/// Field for a [`Mounted`] chip that carries heat into the plate only where both touch. In the coordinates X, Y along the chip with the lengths `2 a` and `2 b`, let
///
/// ```text
/// B = cos³(π X / 2 a) cos³(π Y / 2 b)  under the chip, 0 elsewhere,      G = A cos(u x + 0.3) cos(v y - 0.2) cos(w z) .
/// ```
///
/// Then `T_i = 400 + G + B (β - κ z / k_i)` has the same value on both sides of the plane z = 0, where the flux `-k ∂T/∂z` is `κ B` on both sides: zero outside the chip, where the plate is
/// insulated. B and its first two derivatives are zero at the edges of the chip, so the field is smooth enough for the full orders. The sources are
///
/// ```text
/// Q_i = k_i (u² + v² + w²) G - k_i ΔB (β - κ z / k_i) ,     (cos³ θ)'' = 6 cos θ sin² θ - 3 cos³ θ .
/// ```
struct Spot {
    body: Mounted,
}

impl Spot {
    const CONDUCTIVITIES: [f64; 2] = [20.0, 80.0];
    /// u, v and w in 1/m and A in K.
    const WAVES: Vector = [25.0, 30.0, 40.0];
    const AMPLITUDE: f64 = 30.0;
    /// β in K and κ in W/m².
    const BETA: f64 = 15.0;
    const KAPPA: f64 = 3e4;

    /// B, its gradient in global coordinates and `ΔB`.
    fn bump(&self, x: Vector) -> (f64, Vector, f64) {
        let [u, v, _] = self.body.in_chip(x);
        let [a, b] = [0, 1].map(|d| 0.5 * self.body.chip[d]);
        if u.abs() >= a || v.abs() >= b {
            return (0.0, [0.0; 3], 0.0);
        }
        let factor = |x: f64, half: f64| {
            let wave = FRAC_PI_2 / half;
            let (sin, cos) = (wave * x).sin_cos();
            let bend = wave * wave * (6.0 * cos * sin * sin - 3.0 * cos.powi(3));
            (cos.powi(3), -3.0 * wave * cos * cos * sin, bend)
        };
        let ((f, df, ddf), (g, dg, ddg)) = (factor(u, a), factor(v, b));
        let (sin, cos) = self.body.angle.sin_cos();
        let [along, across] = [df * g, f * dg];
        (f * g, [cos * along - sin * across, sin * along + cos * across, 0.0], ddf * g + f * ddg)
    }

    fn background(&self, [x, y, z]: Vector) -> (f64, Vector) {
        let [u, v, w] = Self::WAVES;
        let [(sin_u, cos_u), (sin_v, cos_v), (sin_w, cos_w)] =
            [u * x + 0.3, v * y - 0.2, w * z].map(f64::sin_cos);
        let gradient = [-u * sin_u * cos_v * cos_w, -v * cos_u * sin_v * cos_w, -w * cos_u * cos_v * sin_w];
        (Self::AMPLITUDE * cos_u * cos_v * cos_w, gradient.map(|g| Self::AMPLITUDE * g))
    }

    fn along_z(part: usize, z: f64) -> f64 {
        Self::BETA - Self::KAPPA * z / Self::CONDUCTIVITIES[part]
    }
}

impl Exact for Spot {
    fn conductivity(&self, part: usize, _: f64) -> f64 {
        Self::CONDUCTIVITIES[part]
    }

    fn temperature(&self, part: usize, x: Vector) -> f64 {
        400.0 + self.background(x).0 + self.bump(x).0 * Self::along_z(part, x[2])
    }

    fn gradient(&self, part: usize, x: Vector) -> Vector {
        let ((_, smooth), (bump, slope, _)) = (self.background(x), self.bump(x));
        let factor = Self::along_z(part, x[2]);
        let through = [0.0, 0.0, -Self::KAPPA / Self::CONDUCTIVITIES[part] * bump];
        std::array::from_fn(|d| smooth[d] + slope[d] * factor + through[d])
    }

    fn source(&self, part: usize, x: Vector) -> f64 {
        let squares: f64 = Self::WAVES.iter().map(|w| w * w).sum();
        let bend = self.bump(x).2 * Self::along_z(part, x[2]);
        Self::CONDUCTIVITIES[part] * (squares * self.background(x).0 - bend)
    }
}

const SPOT: Spot = Spot {
    body: Mounted {
        plate: [0.06, 0.05, 0.01],
        chip: [0.04, 0.032, 0.008],
        centre: [0.031, 0.024],
        angle: 0.2,
    },
};

#[test]
fn spot_satisfies_its_equations() {
    assert_heat_equation(
        &SPOT,
        0,
        &[[0.03, 0.02, -0.004], [0.04, 0.03, -0.001], [0.002, 0.002, -0.005]],
        1e-5,
    );
    assert_heat_equation(&SPOT, 1, &[[0.03, 0.02, 0.004], [0.04, 0.03, 0.001]], 1e-5);
    for x in [[0.03, 0.02, 0.0], [0.04, 0.03, 0.0]] {
        assert_interface(&SPOT, [0, 1], x, [0.0, 0.0, 1.0], 0.0);
    }
    // Beside the chip, the plate is insulated. At its corners and edges, all that depends on the chip vanishes.
    assert_eq!(SPOT.flux(0, [0.002, 0.002, 0.0])[2], 0.0);
}

/// Heat enters a larger plate through a part of its surface, with edges of this part that run across the faces of the plate, see [`Spot`]. Either surface is the dependent one. If it is that of the
/// plate, its outer vertices have no multipliers.
fn check_spot(degree: Degree, cells: [[usize; 3]; 2], levels: &[usize]) {
    for ties in both_ways("chip_z0", "plate_z1") {
        let errors: Vec<_> = levels
            .iter()
            .map(|&level| {
                let data = SPOT.body.mesh(degree, cells.map(|cells| cells.map(|n| n * level)));
                let mesh = tied(data, std::slice::from_ref(&ties));
                let found = solve_for(&mesh, &SPOT, BTreeMap::new(), |surface| surface == "plate_z0");
                let rest = imbalance(&mesh, &found.heat);
                assert!(rest <= SOLVER_PRECISION, "imbalance of {rest:e}");
                l2_errors(&mesh, &found, &SPOT)
            })
            .collect();
        assert_orders(
            degree,
            &errors,
            levels,
            &format!("{degree:?}, spot, {cells:?}, {} depends", ties.dependent),
        );
    }
}

#[test]
fn linear_elements_converge_at_a_partly_covered_surface() {
    check_spot(Degree::Linear, [[6, 5, 1], [5, 4, 1]], &[1, 2, 4]);
}

#[test]
fn quadratic_elements_converge_at_a_partly_covered_surface() {
    check_spot(Degree::Quadratic, [[6, 5, 1], [5, 4, 1]], &[1, 2, 3]);
}

// Curved interfaces.

/// Two [`shells`] that touch at the radius `b`, with the field
///
/// ```text
/// T₁ = 400 - p ln(r / b) / k₁ + A (r / b)² cos 2θ ,     T₂ = 400 - p ln(r / b) / k₂ + (C (r / b)² + D (r / b)⁻²) cos 2θ .
/// ```
///
/// All terms are harmonic. The flux `-k ∂T/∂r` at b is `p / b` from the first ones. Those with `cos 2θ` are continuous with the same flux on both sides if `C + D = A` and `k₂ (C - D) = k₁ A`. The
/// planes θ = 0 and θ = π/2 are insulated, because `sin 2θ` vanishes there. The heat through the quarter of the interface is `p π/2` for each metre of height, since `cos 2θ` has the mean zero.
struct Rings;

impl Rings {
    const RADII: [f64; 3] = [0.06, 0.1, 0.15];
    const HEIGHT: f64 = 0.04;
    const CONDUCTIVITIES: [f64; 2] = [20.0, 5.0];
    /// p in W/m and A in K.
    const FLOW: f64 = 600.0;
    const AMPLITUDE: f64 = 30.0;

    /// Factors of `(r / b)²` and `(r / b)⁻²`.
    fn waves(part: usize) -> [f64; 2] {
        let ratio = Self::CONDUCTIVITIES[0] / Self::CONDUCTIVITIES[1];
        let a = Self::AMPLITUDE;
        if part == 0 { [a, 0.0] } else { [0.5 * a * (1.0 + ratio), 0.5 * a * (1.0 - ratio)] }
    }
}

impl Exact for Rings {
    fn conductivity(&self, part: usize, _: f64) -> f64 {
        Self::CONDUCTIVITIES[part]
    }

    fn temperature(&self, part: usize, [x, y, _]: Vector) -> f64 {
        let (r, angle) = (x.hypot(y) / Self::RADII[1], y.atan2(x));
        let [c, d] = Self::waves(part);
        400.0 - Self::FLOW * r.ln() / Self::CONDUCTIVITIES[part]
            + (c * r * r + d / (r * r)) * (2.0 * angle).cos()
    }

    fn gradient(&self, part: usize, [x, y, _]: Vector) -> Vector {
        let (r, angle) = (x.hypot(y) / Self::RADII[1], y.atan2(x));
        let ([c, d], (sin, cos)) = (Self::waves(part), (2.0 * angle).sin_cos());
        let radial = -Self::FLOW / (Self::CONDUCTIVITIES[part] * r) + 2.0 * (c * r - d / r.powi(3)) * cos;
        let around = -2.0 * (c * r + d / r.powi(3)) * sin;
        let (sin, cos) = angle.sin_cos();
        [radial * cos - around * sin, radial * sin + around * cos, 0.0].map(|g| g / Self::RADII[1])
    }

    fn source(&self, _: usize, _: Vector) -> f64 {
        0.0
    }
}

#[test]
fn rings_satisfy_their_equations() {
    let at = |r: f64, angle: f64| [r * angle.cos(), r * angle.sin(), 0.01];
    for (part, r) in [(0, 0.07), (1, 0.13)] {
        for x in [at(r, 0.3), at(r, 1.2)] {
            assert_heat_equation(&Rings, part, &[x], 2e-5);
        }
    }
    for angle in [0.0_f64, 0.4, 1.3] {
        let n = [angle.cos(), angle.sin(), 0.0];
        assert_interface(&Rings, [0, 1], at(Rings::RADII[1], angle), n, 0.0);
    }
    for part in [0, 1] {
        assert!(Rings.gradient(part, [0.1, 0.0, 0.0])[1].abs() < 1e-12);
        assert!(Rings.gradient(part, [0.0, 0.1, 0.0])[0].abs() < 1e-9);
    }
}

/// The faces of both sides approximate the same cylinder in different ways. Flat ones deviate from it by a distance of the second order in their size, curved ones by at least the third, so that the orders
/// are those of a flat interface.
///
/// The error of the heat through the tie is `∫ k ∇e·∇w dV` with a smooth w that is 1 on one side of the part and 0 on the other, plus the error of the geometry. So its order is at least that
/// of the gradient.
fn check_rings(degree: Degree, cells: [[usize; 3]; 2], levels: &[usize]) {
    let through = Rings::FLOW * FRAC_PI_2 * Rings::HEIGHT;
    let order = if degree == Degree::Linear { 1.0 } else { 2.0 };
    for ties in both_ways("inside_outer", "outside_inner") {
        let case = format!("{degree:?}, rings, {cells:?}, {} depends", ties.dependent);
        let sign = if ties.dependent == "inside_outer" { 1.0 } else { -1.0 };
        let (mut errors, mut of_heat) = (Vec::new(), Vec::new());
        for &level in levels {
            let cells = cells.map(|cells| cells.map(|n| n * level));
            let data = shells(degree, Rings::RADII, Rings::HEIGHT, cells);
            // The coarsest chords of about 30° have 3.3 mm.
            let mesh = tied_within(data, &ties, 0.004);
            let conductivities =
                named([("inside", 0), ("outside", 1)].map(|(name, part)| (name, Rings.material(part))));
            let [inner, outer] = [0, 1].map(|part| move |x: Vector| Rings.temperature(part, x));
            let model = ConductionModel {
                conductivities,
                prescribed: ["inside_inner".to_owned(), "outside_outer".to_owned()].into(),
                ..Default::default()
            };
            let temperatures = named([
                ("inside_inner", Value::Function(&inner)),
                ("outside_outer", Value::Function(&outer)),
            ]);
            let found = solve(&mesh, &model, &ThermalLoads { temperatures, ..Default::default() });
            let rest = imbalance(&mesh, &found.heat);
            assert!(rest <= SOLVER_PRECISION, "{case}: imbalance of {rest:e}");
            errors.push(l2_errors(&mesh, &found, &Rings));
            of_heat.push((sign * found.heat.interfaces["tie"] / through - 1.0).abs());
        }
        assert_orders(degree, &errors, levels, &case);
        let found = orders(&of_heat, levels);
        println!("{case}: errors of the heat {}, orders {found:.2?}", short(&of_heat));
        assert!(found[found.len() - 1] >= order - 0.15, "{case}: orders of the heat {found:?}");
    }
}

#[test]
fn linear_elements_converge_at_a_curved_interface() {
    check_rings(Degree::Linear, [[2, 3, 1], [4, 8, 2]], &[1, 2, 4]);
}

#[test]
fn quadratic_elements_converge_at_a_curved_interface() {
    check_rings(Degree::Quadratic, [[1, 2, 1], [3, 6, 2]], &[1, 2, 3]);
}

/// Flat faces with the angle φ around the axis lie between the radii `b cos(φ / 2)` and b. Where the larger cells have three times this angle of the smaller ones and both begin at θ = 0, the
/// largest distance along the normal is `b (cos(φ / 6) - cos(φ / 2)) ≈ b φ² / 9`, in the middle of the larger faces. A tie can measure it only at some points, so that it may find less. The area is at most
/// that of the cylinder, and smaller by less than `φ² / 6`.
#[test]
fn a_tie_measures_the_gap_between_curved_surfaces() {
    let data = shells(Degree::Linear, Rings::RADII, Rings::HEIGHT, [[2, 4, 2], [3, 12, 3]]);
    let angle: f64 = FRAC_PI_2 / 4.0;
    let largest = Rings::RADII[1] * ((angle / 6.0).cos() - (angle / 2.0).cos());
    let area = Rings::RADII[1] * FRAC_PI_2 * Rings::HEIGHT;
    for ties in both_ways("inside_outer", "outside_inner") {
        let mesh = tied(data.clone(), std::slice::from_ref(&ties));
        let found = &mesh.ties()[0];
        let gap = found.largest_gap() / largest;
        assert!((0.5..=1.1).contains(&gap), "{} depends: {gap} of the largest gap", ties.dependent);
        let missing = 1.0 - found.covered_area() / area;
        assert!((0.0..=angle * angle / 6.0).contains(&missing), "{} depends: {missing}", ties.dependent);
    }
}

// Time and temperature.

/// Heat capacities of both parts in J/(m³ K).
const CAPACITIES: [f64; 2] = [2e6, 3.5e6];

fn capacities() -> BTreeMap<String, HeatCapacity> {
    named([("lower", CAPACITIES[0]), ("upper", CAPACITIES[1])])
        .into_iter()
        .map(|(name, value)| (name, HeatCapacity::constant(value).expect("positive")))
        .collect()
}

/// An insulated body keeps its heat. It starts with a temperature that is linear in the coordinates, `T = 400 + g·x`, which both sides of the tie contain, and ends at the uniform mean
///
/// ```text
/// T_∞ = (c₁ V₁ T(x₁) + c₂ V₂ T(x₂)) / (c₁ V₁ + c₂ V₂)
/// ```
///
/// with the centroids `x_i` and volumes `V_i` of the parts. The heat that has left the dependent part through the tie is then `c V (T(x) - T_∞)` of this part. At every step, it is the heat that the
/// temperatures of this part have lost. Both hold on any mesh, because the constraint admits uniform temperatures and a step of any Runge-Kutta method keeps linear invariants.
///
/// The slowest mode decays with a time of about `L² c / (π² k)` = 300 s at most, with the height L of a part and its k and c. Steps of 2 × 10⁴ s are long against it, and the stiffly accurate methods damp it in each step by at least a factor of 10, so that 30 of
/// them leave nothing above rounding.
#[test]
fn heat_is_conserved_across_a_tie() {
    const SLOPE: Vector = [700.0, -400.0, 900.0];
    let (place, _) = tilted();
    let initial = |x: Vector| 400.0 + dot(SLOPE, x) - dot(SLOPE, place.shift);
    let area =
        length(cross(place.direction([SECTION[0], 0.0, 0.0]), place.direction([0.0, SECTION[1], 0.0])));
    let n = unit(cross(place.direction([1.0, 0.0, 0.0]), place.direction([0.0, 1.0, 0.0])));
    let parts = [-HEIGHTS[0], HEIGHTS[1]].map(|height| {
        let centroid = place.point([0.5 * SECTION[0], 0.5 * SECTION[1], 0.5 * height]);
        (area * dot(place.direction([0.0, 0.0, height]), n).abs(), initial(centroid))
    });
    let heat = [0, 1].map(|i| CAPACITIES[i] * parts[i].0);
    let last = (heat[0] * parts[0].1 + heat[1] * parts[1].1) / (heat[0] + heat[1]);
    let exchanged = heat[0] * (parts[0].1 - last);
    assert!((exchanged + heat[1] * (parts[1].1 - last)).abs() <= 1e-9 * exchanged.abs());
    for degree in DEGREES {
        for (ties, conductance) in
            both_ways("lower_z1", "upper_z0").iter().flat_map(|ties| [(ties, None), (ties, Some(500.0))])
        {
            let case = format!("{degree:?}, {} depends, {conductance:?}", ties.dependent);
            let data = stacked(degree, SECTION, HEIGHTS, [[3, 3, 2], [5, 5, 2]], &place);
            let mesh = tied(data, std::slice::from_ref(ties));
            let model = ConductionModel {
                conductivities: named([("lower", isotropic(4.0)), ("upper", isotropic(30.0))]),
                conductances: conductance.map(|value| ("tie".to_owned(), value)).into_iter().collect(),
                ..Default::default()
            };
            let problem =
                TransientConduction::new(&mesh, &model, &capacities(), &SparseCholesky).expect("valid model");
            let depends = part_of(&mesh, &ties.dependent);
            let held = |values: &[f64]| {
                CAPACITIES[depends] * integrals_by_region(&mesh, values, |_, _| 1.0)[depends]
            };
            let (mut start, mut end) = (None, None);
            let intervals = [Interval { end: 100.0, steps: 4 }, Interval { end: 6e5, steps: 30 }];
            let output = |state: &_| {
                let state: &thermo_fem::thermal::TransientTemperature = state;
                let before = *start.get_or_insert_with(|| held(&state.values));
                let through = state.heat.interfaces["tie"];
                let lost = before - held(&state.values);
                let scale = SOLVER_PRECISION * before;
                assert!(
                    (through - lost).abs() <= scale,
                    "{case}: {through} J, lost {lost} J at {} s",
                    state.time
                );
                assert!(state.stored.abs() <= scale, "{case}: {} J stored at {} s", state.stored, state.time);
                end = Some(state.clone());
            };
            problem
                .solve(
                    Value::Function(&initial),
                    &ThermalLoads::default(),
                    &intervals,
                    TimeMethod::TrBdf2,
                    output,
                )
                .expect("valid loads");
            let end = end.expect("outputs");
            let error = end.values.iter().map(|t| (t - last).abs()).fold(0.0, f64::max);
            let through = end.heat.interfaces["tie"] * if depends == 0 { 1.0 } else { -1.0 };
            println!("{case}: {error:.1e} K from {last:.3} K, {through:.3} J of {exchanged:.3} J");
            assert!(error <= SOLVER_PRECISION * last, "{case}: {error:e} K from {last} K");
            // The difference of two large amounts of heat.
            let scale = SOLVER_PRECISION * heat[0].max(heat[1]) * last;
            assert!((through - exchanged).abs() <= scale, "{case}: {through} J, not {exchanged} J");
        }
    }
}

/// The steady field of [`Layered`] with a uniform rise, `T = T_steady(x) + v t`, has the sources `Q + c v`. Both methods of integration are exact for a field that is linear in time. The tie passes the
/// same heat flow at all times.
#[test]
fn a_steady_rise_is_exact_across_a_tie() {
    const RATE: f64 = 0.5;
    const END: f64 = 60.0;
    let (place, frame) = tilted();
    for degree in DEGREES {
        let field = Layered::new(degree, frame);
        for ties in both_ways("lower_z1", "upper_z0") {
            let mesh = tied(
                stacked(degree, SECTION, HEIGHTS, [[3, 3, 1], [5, 5, 2]], &place),
                std::slice::from_ref(&ties),
            );
            let case = format!("{degree:?}, {} depends", ties.dependent);
            // Each surface with its part. Two are held, and the others have the flux of the field.
            let [bottom, top] = [0, 1].map(|p| move |x: Vector, t: f64| field.temperature(p, x) + RATE * t);
            let sides: Vec<_> = mesh
                .surfaces()
                .iter()
                .map(|surface| surface.name())
                .filter(|name| !is_tied(&mesh, name) && !["lower_z0", "upper_z1"].contains(name))
                .map(|name| {
                    let (p, n) = (part_of(&mesh, name), normal(&mesh, name));
                    (name, move |x: Vector| -dot(field.flux(p, x), n))
                })
                .collect();
            let model = ConductionModel {
                conductivities: named([("lower", field.material(0)), ("upper", field.material(1))]),
                prescribed: ["lower_z0".to_owned(), "upper_z1".to_owned()].into(),
                ..Default::default()
            };
            let source = |p: usize| Value::Uniform(field.source(p, [0.0; 3]) + CAPACITIES[p] * RATE);
            let loads = ThermalLoads {
                temperatures: named([
                    ("lower_z0", Value::History(&bottom)),
                    ("upper_z1", Value::History(&top)),
                ]),
                sources: named([("lower", source(0)), ("upper", source(1))]),
                fluxes: sides.iter().map(|(n, flux)| ((*n).to_owned(), Value::Function(flux))).collect(),
                ..Default::default()
            };
            let side = |x: Vector| usize::from(frame.local(x)[2] > 0.0);
            let initial = |x: Vector| field.temperature(side(x), x);
            let problem =
                TransientConduction::new(&mesh, &model, &capacities(), &SparseCholesky).expect("valid model");
            for method in [TimeMethod::TrBdf2, TimeMethod::BackwardEuler] {
                let mut last = None;
                problem
                    .solve(
                        Value::Function(&initial),
                        &loads,
                        &[Interval { end: END, steps: 6 }],
                        method,
                        |state| {
                            last = Some(state.clone());
                        },
                    )
                    .expect("valid loads");
                let last = last.expect("outputs");
                let mut error = 0.0_f64;
                for (e, &p) in mesh.element_regions().iter().enumerate() {
                    for &n in mesh.elements().nodes(e) {
                        let exact = field.temperature(p, mesh.nodes()[n]) + RATE * END;
                        error = error.max((last.values[n] - exact).abs());
                    }
                }
                // The field covers more than 50 K.
                assert!(error <= SOLVER_PRECISION * 50.0, "{case}, {method:?}: {error:e} K");
                let p = part_of(&mesh, &ties.dependent);
                let expected = flow_out(&mesh, &ties.dependent, |x| field.flux(p, x)) * END;
                let through = last.heat.interfaces["tie"];
                let scale = SOLVER_PRECISION * turnover(&last.heat);
                assert!((through - expected).abs() <= scale, "{case}, {method:?}: {through}, {expected} J");
            }
        }
    }
}

/// Conductivities `k_i = K_i (1 + b (T - 300 K))` in two parts that meet at the plane s = 0 of a [`Frame`], with the same b. In the part i, the temperature is linear,
///
/// ```text
/// T = 400 + g·(ξ, η) - J s / K_i .
/// ```
///
/// With Kirchhoff's transformation, `Θ_i = K_i ((T - 300) + b (T - 300)² / 2)` has the flux `-∇Θ_i = -k_i ∇T`, and `ΔΘ_i = K_i b |∇T|²`. So the sources `Q_i = -K_i b |∇T_i|²` are uniform, although k varies. The flux through the plane,
/// `J (1 + b (T - 300))`, is the same on both sides, since both have the same temperature there.
///
/// This flux is linear in ξ and η, so [quadratic elements](Layered) contain the field. Linear ones do only if the flux is uniform, for g = 0. The integrals of the elements, `∫ k ∇T·∇N dV`, have at most the degree 2 for
/// linear temperatures, which their rules integrate exactly.
struct Warming {
    frame: Frame,
    along: [f64; 2],
}

impl Warming {
    /// K in W/(m K), b in 1/K and J in W/m².
    const CONDUCTIVITIES: [f64; 2] = [4.0, 30.0];
    const GROWTH: f64 = 4e-3;
    const FLUX: f64 = 5000.0;

    fn local(&self, part: usize) -> Vector {
        [self.along[0], self.along[1], -Self::FLUX / Self::CONDUCTIVITIES[part]]
    }
}

impl Exact for Warming {
    fn conductivity(&self, part: usize, temperature: f64) -> f64 {
        Self::CONDUCTIVITIES[part] * (1.0 + Self::GROWTH * (temperature - 300.0))
    }

    fn material(&self, part: usize) -> Conductivity {
        let point = |temperature: f64| (temperature, isotropic(self.conductivity(part, temperature)));
        Conductivity::table([250.0, 600.0].map(point)).expect("ascending temperatures")
    }

    fn temperature(&self, part: usize, x: Vector) -> f64 {
        400.0 + dot(self.local(part), self.frame.local(x))
    }

    fn gradient(&self, part: usize, _: Vector) -> Vector {
        self.frame.global(self.local(part))
    }

    fn source(&self, part: usize, _: Vector) -> f64 {
        let g = self.local(part);
        -Self::CONDUCTIVITIES[part] * Self::GROWTH * dot(g, g)
    }
}

/// See [`Warming`]. The heat through the tie is that of a flux which depends on the temperature.
#[test]
fn a_tie_joins_conductivities_that_depend_on_temperature() {
    let (place, frame) = tilted();
    for (degree, along) in [(Degree::Linear, [0.0; 2]), (Degree::Quadratic, [500.0, -300.0])] {
        let field = Warming { frame, along };
        for (part, s) in [(0, -0.02), (1, 0.015)] {
            assert_heat_equation(&field, part, &[place.point([0.01, 0.02, s])], 1e-4);
        }
        for x in [[0.0, 0.0, 0.0], [0.03, 0.05, 0.0]] {
            assert_interface(&field, [0, 1], place.point(x), frame.axes[2], 0.0);
        }
        for ties in both_ways("lower_z1", "upper_z0") {
            let data = stacked(degree, SECTION, HEIGHTS, [[3, 3, 1], [5, 5, 2]], &place);
            let mesh = tied(data, std::slice::from_ref(&ties));
            for held in [false, true] {
                let is_held = |surface: &str| held || ["lower_z0", "upper_z1"].contains(&surface);
                let found = solve_for(&mesh, &field, BTreeMap::new(), is_held);
                let case = format!("{degree:?}, k(T), {} depends, sides held: {held}", ties.dependent);
                assert_exact(&mesh, &found, &field, &case);
            }
        }
    }
}

// Input that makes no sense.

/// Two cubes of 10 mm with different meshes, the upper one shifted by `shift` from its place on top of the lower one.
fn cubes(degree: Degree, shift: Vector) -> MeshData {
    let lower = cuboid(degree, "lower", [0.0, 0.0, -0.01], [0.01, 0.01, 0.0], [2, 2, 2]);
    let upper = cuboid(degree, "upper", [0.0; 3], [0.01; 3], [3, 3, 3]);
    join([lower, moved(upper, |x| std::array::from_fn(|d| x[d] + shift[d]))])
}

/// Checks that a tie is refused, with a message that contains `word`.
#[track_caller]
fn assert_refused(data: MeshData, ties: &[TiedSurfaces], word: &str) {
    match Mesh::with_ties(data, ties) {
        Err(error) => assert!(error.to_string().contains(word), "`{error}` does not name `{word}`"),
        Ok(_) => panic!("accepted {ties:?}"),
    }
}

#[test]
fn ties_need_two_surfaces_that_touch() {
    for degree in DEGREES {
        // With a gap of 1/500 of the cells, no nodes coincide, so that the tie is the only fault.
        let data = || cubes(degree, [0.0, 0.0, 1e-5]);
        assert!(Mesh::with_ties(data(), &[tie("glue", "lower_z1", "upper_z0")]).is_ok());

        assert_refused(data(), &[tie("glue", "nothing", "upper_z0")], "nothing");
        assert_refused(data(), &[tie("glue", "lower_z1", "nothing")], "nothing");
        // Two sides of the body at a right angle, opposite ends, and the same side: none of them face each other.
        assert_refused(data(), &[tie("glue", "lower_x1", "upper_z0")], "glue");
        assert_refused(data(), &[tie("glue", "lower_z0", "upper_z1")], "glue");
        assert_refused(data(), &[tie("glue", "lower_x0", "upper_x0")], "glue");
        // One surface, and two that meet at an edge: both sides would have the same nodes.
        assert_refused(data(), &[tie("glue", "lower_z1", "lower_z1")], "glue");
        assert_refused(data(), &[tie("glue", "lower_z1", "lower_x1")], "glue");
        // Side by side in the same plane, and facing each other across a gap as wide as the parts.
        let ties = [tie("glue", "lower_z1", "upper_z0")];
        assert_refused(cubes(degree, [0.02, 0.0, 0.0]), &ties, "glue");
        assert_refused(cubes(degree, [0.0, 0.0, 0.01]), &ties, "glue");
    }
}

#[test]
fn ties_need_different_names() {
    let quadrants = || {
        let parts = [("a", [0.0, 0.0, 0.0]), ("b", [0.01, 0.0, 0.0]), ("c", [0.02, 0.0, 0.0])];
        join(
            parts
                .map(|(name, low)| cuboid(Degree::Linear, name, low, [low[0] + 0.01, 0.01, 0.01], [2, 2, 2])),
        )
    };
    let ties = |first: &str, second: &str| [tie(first, "a_x1", "b_x0"), tie(second, "b_x1", "c_x0")];
    assert!(Mesh::with_ties(quadrants(), &ties("one", "two")).is_ok());
    assert_refused(quadrants(), &ties("same", "same"), "same");
    assert!(Mesh::with_ties(quadrants(), &ties("one", "")).is_err());
}

/// Parts that touch without a tie would be insulated from each other, so this stays an error, also if other parts are tied.
#[test]
fn parts_that_touch_need_a_tie() {
    for degree in DEGREES {
        let data = cubes(degree, [0.0; 3]);
        assert!(matches!(Mesh::new(data.clone()), Err(MeshError::CoincidentNodes { .. })));
        assert!(matches!(Mesh::with_ties(data.clone(), &[]), Err(MeshError::CoincidentNodes { .. })));
        let third = cuboid(degree, "third", [0.0, 0.0, 0.01], [0.01, 0.01, 0.02], [4, 4, 2]);
        let data = join([data, third]);
        let below = tie("below", "lower_z1", "upper_z0");
        let found = Mesh::with_ties(data.clone(), std::slice::from_ref(&below));
        assert!(matches!(found, Err(MeshError::CoincidentNodes { .. })), "{found:?}");
        assert!(Mesh::with_ties(data, &[below, tie("above", "upper_z1", "third_z0")]).is_ok());
    }
}

/// Heat cannot enter between two tied surfaces. This also holds for a surface of another name that contains one of their faces.
#[test]
fn tied_surfaces_take_no_loads() {
    let mut data = cubes(Degree::Quadratic, [0.0; 3]);
    add_part(&mut data, "lower_z1", "patch", |x| x[0] < 0.005);
    let mesh = tied(data, &[tie("glue", "lower_z1", "upper_z0")]);
    let base = ConductionModel {
        conductivities: named([("lower", isotropic(4.0)), ("upper", isotropic(30.0))]),
        prescribed: ["lower_z0".to_owned()].into(),
        ..Default::default()
    };
    for name in ["lower_z1", "upper_z0", "patch"] {
        let film = ConductionModel { film_coefficients: named([(name, 10.0)]), ..base.clone() };
        let radiation = ConductionModel { emissivities: named([(name, 0.5)]), ..base.clone() };
        for model in [film, radiation] {
            let error = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect_err("a tied surface");
            assert!(error.to_string().contains(name), "{error}");
        }
        let problem = SteadyConduction::new(&mesh, &base, &SparseCholesky).expect("valid model");
        let loads = ThermalLoads {
            temperatures: named([("lower_z0", Value::Uniform(300.0))]),
            fluxes: named([(name, Value::Uniform(100.0))]),
            ..Default::default()
        };
        let error = problem.solve(&loads).expect_err("a tied surface");
        assert!(error.to_string().contains(name), "{error}");
    }
}

#[test]
fn conductances_of_ties_are_checked() {
    let mesh = tied(cubes(Degree::Linear, [0.0; 3]), &[tie("glue", "lower_z1", "upper_z0")]);
    for (name, value) in [("glue", -1.0), ("glue", f64::NAN), ("glue", f64::INFINITY), ("other", 10.0)] {
        let model = ConductionModel {
            conductivities: named([("lower", isotropic(4.0)), ("upper", isotropic(30.0))]),
            conductances: named([(name, value)]),
            prescribed: ["lower_z0".to_owned()].into(),
            ..Default::default()
        };
        let error = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect_err("not valid");
        assert!(error.to_string().contains(name), "{error}");
    }
}

// Ties together with other conditions at the same nodes.

/// Temperatures prescribed at some nodes of a tied surface take their vertices away from the tie. The exact solution satisfies both, so it is found again.
#[test]
fn prescribed_temperatures_at_a_tie_are_exact() {
    let (place, frame) = tilted();
    for degree in DEGREES {
        let field = Layered::new(degree, frame);
        for ties in both_ways("lower_z1", "upper_z0") {
            let mut data = stacked(degree, SECTION, HEIGHTS, ratio(5, 7), &place);
            // The part of both tied surfaces with x below 30 % of the width. At least two rows of vertices are left, which a linear flux needs.
            let limit = place.point([0.3 * SECTION[0], 0.0, 0.0]);
            let along = unit(cross(place.direction([0.0, 1.0, 0.0]), place.direction([0.0, 0.0, 1.0])));
            let low = |x: Vector| dot(std::array::from_fn(|d| x[d] - limit[d]), along) < 0.0;
            for (surface, set) in [("lower_z1", "lower_spot"), ("upper_z0", "upper_spot")] {
                let (_, triangles) = data.surfaces.iter().find(|(name, _)| name == surface).expect("surface");
                let mut nodes: Vec<usize> = match triangles {
                    Triangles::Tri3(all) => all.as_flattened().to_vec(),
                    Triangles::Tri6(all) => all.as_flattened().to_vec(),
                };
                nodes.retain(|&node| low(data.nodes[node]));
                nodes.sort_unstable();
                nodes.dedup();
                data.node_sets.push((set.into(), nodes));
            }
            let mesh = tied(data, std::slice::from_ref(&ties));

            let mut model = ConductionModel::default();
            let sources = [0, 1].map(|p| move |x: Vector| field.source(p, x));
            let mut loads = ThermalLoads::default();
            for (p, region) in mesh.regions().iter().enumerate() {
                model.conductivities.insert(region.name().into(), field.material(p));
                loads.sources.insert(region.name().into(), Value::Function(&sources[p]));
            }
            let fields = [0, 1].map(|p| move |x: Vector| field.temperature(p, x));
            let of_surfaces = mesh.surfaces().iter().map(|surface| surface.name());
            for name in of_surfaces.filter(|name| !is_tied(&mesh, name)) {
                model.prescribed.insert(name.into());
                loads.temperatures.insert(name.into(), Value::Function(&fields[part_of(&mesh, name)]));
            }
            for (name, field) in ["lower_spot", "upper_spot"].into_iter().zip(&fields) {
                model.prescribed.insert(name.into());
                loads.temperatures.insert(name.into(), Value::Function(field));
            }
            let found = solve(&mesh, &model, &loads);
            assert_exact(&mesh, &found, &field, &format!("{degree:?}, {} depends", ties.dependent));
        }
    }
}

/// A surface whose temperature is given everywhere cannot follow another one, but the other way round it can.
#[test]
fn a_surface_with_a_prescribed_temperature_cannot_depend() {
    for degree in DEGREES {
        for (ties, is_valid) in both_ways("lower_z1", "upper_z0").into_iter().zip([false, true]) {
            let data = stacked(degree, SECTION, HEIGHTS, ratio(3, 4), &tilted().0);
            let mesh = tied(data, std::slice::from_ref(&ties));
            let model = ConductionModel {
                conductivities: named([("lower", isotropic(4.0)), ("upper", isotropic(30.0))]),
                prescribed: ["lower_z1".to_owned()].into(),
                ..Default::default()
            };
            if is_valid {
                let temperatures = named([("lower_z1", Value::Uniform(350.0))]);
                let found = solve(&mesh, &model, &ThermalLoads { temperatures, ..Default::default() });
                assert!(found.values.iter().all(|t| (t - 350.0).abs() <= SOLVER_PRECISION * 350.0));
            } else {
                let error = SteadyConduction::new(&mesh, &model, &SparseCholesky).err();
                assert_eq!(error, Some(ThermalError::Tie(MeshError::TieTooCoarse("tie".into()))));
            }
        }
    }
}

/// Both sides of a joint that ends at a curved tie move together when the gap is closed, and no heat is lost.
#[test]
fn a_joint_stays_closed_at_a_curved_tie() {
    let y = [0.0, 0.01, 0.02, 0.03];
    for degree in DEGREES {
        for is_dependent in [true, false] {
            let layers = distorted_grid(degree, [&[0.0, 0.01, 0.02, 0.03, 0.04], &y, &y], 0.1, &[0.02]);
            let layers = divide(layers, ["left", "right"], "joint", |x| x[0] > 0.02);
            let upper = cuboid(degree, "upper", [0.0, 0.0, 0.03], [0.04, 0.03, 0.05], [5, 4, 2]);
            let bent = |[x, y, z]: Vector| [x, y, z + 100.0 * x * x * x + 3.0 * y * y * (1.0 - 20.0 * y)];
            let ties = if is_dependent { tie("tie", "z1", "upper_z0") } else { tie("tie", "upper_z0", "z1") };
            let mesh = tied(moved(join([layers, upper]), bent), &[ties]);
            assert!(mesh.ties()[0].largest_gap() > 1e-5, "the meshes do not fit");
            let split = mesh.split(&["joint"]).expect("internal surface");
            assert!(split.nodes().len() > mesh.nodes().len());
            for (x, tag) in split.nodes().iter().zip(split.node_tags()) {
                let node = mesh.node_tags().iter().position(|other| other == tag).expect("same tags");
                assert_eq!(*x, mesh.nodes()[node], "{degree:?}: node {tag}");
            }
            let model = ConductionModel {
                conductivities: named(
                    [("left", 10.0), ("right", 5.0), ("upper", 20.0)].map(|(n, k)| (n, isotropic(k))),
                ),
                conductances: named([("joint", 400.0)]),
                prescribed: ["x0".to_owned(), "x1".to_owned()].into(),
                ..Default::default()
            };
            let temperatures = named([("x0", Value::Uniform(400.0)), ("x1", Value::Uniform(300.0))]);
            let heat = solve(&split, &model, &ThermalLoads { temperatures, ..Default::default() }).heat;
            assert!(heat.net_flow().abs() <= SOLVER_PRECISION * turnover(&heat), "{degree:?}");
            // What enters the upper part also leaves it.
            assert!(heat.interfaces["tie"].abs() <= SOLVER_PRECISION * turnover(&heat), "{degree:?}");
        }
    }
}

// The meshes themselves.

/// Every part is a valid mesh of its own with the expected volume, and the faces of both sides of an interface do not match: at most the corners of the interface have a node of each
/// side, although the sides cover each other.
#[test]
fn separate_parts_are_valid_and_do_not_match() {
    let (place, _) = tilted();
    let [a, b, c] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|v| place.direction(v));
    let scale = dot(cross(a, b), c);
    for degree in DEGREES {
        for cells in [ratio(3, 9), ratio(4, 6)] {
            for make in [stacked, stacked_smoothly] {
                let data = make(degree, SECTION, HEIGHTS, cells, &place);
                let mesh = tied(data.clone(), &both_ways("lower_z1", "upper_z0")[..1]);
                for (region, height) in mesh.regions().iter().zip(HEIGHTS) {
                    let volume = scale * SECTION[0] * SECTION[1] * height;
                    assert!((mesh.volume(region) / volume - 1.0).abs() <= 1e-12, "{}", region.name());
                }
                let first = data.nodes.len() - cells_to_nodes(degree, cells[1]);
                let (lower, upper) = data.nodes.split_at(first);
                let same = lower
                    .iter()
                    .filter(|x| upper.iter().any(|y| (0..3).all(|d| (x[d] - y[d]).abs() <= 1e-9)));
                assert_eq!(same.count(), 4, "{degree:?}, {cells:?}");
            }
        }
    }
}

/// Number of nodes of a cuboid. The nodes of quadratic elements are all points of the grid with half the spacing.
fn cells_to_nodes(degree: Degree, cells: [usize; 3]) -> usize {
    let order = if degree == Degree::Linear { 1 } else { 2 };
    cells.iter().map(|n| order * n + 1).product()
}

// Contacts that end inside faces, gaps and edges.

/// Plate of 140 x 60 x 10 mm with a bottom at 300 K, and on it a chip of 8 x 8 mm that releases 10 W, and a wide one that releases nothing. One surface holds both contacts. Faces of 10 mm on the plate
/// are too large for the small one, whatever the wide one allows: its flux must not follow from that of the other.
#[test]
fn separate_contacts_do_not_share_multipliers() {
    for degree in DEGREES {
        for distance in [0.0, 0.01, 0.03] {
            let plate = cuboid(degree, "plate", [0.0, 0.0, -0.01], [0.14, 0.06, 0.0], [14, 6, 2]);
            let low = 0.081 - distance;
            let small = cuboid(degree, "small", [low, 0.021, 0.0], [low + 0.008, 0.029, 0.004], [4, 4, 2]);
            let wide = cuboid(degree, "wide", [0.092, 0.004, 0.0], [0.138, 0.056, 0.004], [9, 10, 2]);
            let mut data = join([plate, small, wide]);
            add_union(&mut data, "chips", &["small_z0", "wide_z0"]);

            let error = Mesh::with_ties(data.clone(), &[tie("glue", "plate_z1", "chips")]);
            assert_eq!(error.expect_err("too coarse"), MeshError::TieTooCoarse("glue".into()), "{degree:?}");

            let mesh = tied(data, &[tie("glue", "chips", "plate_z1")]);
            let model = ConductionModel {
                conductivities: named([
                    ("plate", isotropic(20.0)),
                    ("small", isotropic(100.0)),
                    ("wide", isotropic(100.0)),
                ]),
                prescribed: ["plate_z0".to_owned()].into(),
                ..Default::default()
            };
            let loads = ThermalLoads {
                temperatures: named([("plate_z0", Value::Uniform(300.0))]),
                sources: named([("small", Value::Uniform(10.0 / (0.008 * 0.008 * 0.004)))]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads);
            let coldest = found.values.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(coldest >= 300.0 - 1e-9, "{degree:?}: {coldest} K without any cooling");
        }
    }
}

/// Body of a wide pad and a rib 4 mm wide from `start` to x = 65 mm, which lies on a plate with faces of 10 mm.
fn plate_with_rib(degree: Degree, start: f64, cells: usize) -> MeshData {
    let inner = |low: f64, high: f64, cells: usize| -> Vec<f64> {
        (0..=cells).map(|i| low + (high - low) * i as f64 / cells as f64).collect()
    };
    let x = [inner(start, 0.065, cells), inner(0.065, 0.105, 12)[1..].to_vec()].concat();
    let y =
        [inner(0.01, 0.023, 4), inner(0.023, 0.027, 2)[1..].to_vec(), inner(0.027, 0.05, 7)[1..].to_vec()];
    let mut body = grid(degree, [&x, &y.concat(), &[0.0, 0.003, 0.006]]);
    // Elements beside the rib are left out, and with them their nodes.
    let corners: Vec<[usize; 4]> = match &body.elements {
        Elements::Tet4(all) => all.clone(),
        Elements::Tet10(all) => all.iter().map(|nodes| [nodes[0], nodes[1], nodes[2], nodes[3]]).collect(),
    };
    let centre = |e: usize, d: usize| corners[e].iter().map(|&node| body.nodes[node][d]).sum::<f64>() / 4.0;
    let is_rib = |e: usize| centre(e, 0) < 0.065;
    let is_kept = |e: usize| !is_rib(e) || (0.023..0.027).contains(&centre(e, 1));
    let kept: Vec<usize> = (0..corners.len()).filter(|&e| is_kept(e)).collect();
    body.regions = vec![("body".into(), kept)];
    let plate = cuboid(degree, "plate", [0.0, 0.0, -0.01], [0.12, 0.06, 0.0], [12, 6, 2]);
    join([plate, separate(&body)])
}

/// A wide pad with a rib of 4 x 50 mm in one body, whose rib releases 40 W into a plate at 300 K below. Under the rib, no vertex of a plate with faces of 10 mm is covered well, and the flux there does not follow from
/// that under the pad.
#[test]
fn a_rib_thinner_than_the_faces_is_not_guessed() {
    for degree in DEGREES {
        let data = plate_with_rib(degree, 0.015, 15);
        let error = Mesh::with_ties(data.clone(), &[tie("glue", "plate_z1", "body_z0")]);
        let error = error.map(|_| ()).expect_err("too coarse");
        assert_eq!(error, MeshError::TieTooCoarse("glue".into()), "{degree:?}");

        let mesh = tied(data, &[tie("glue", "body_z0", "plate_z1")]);
        let model = ConductionModel {
            conductivities: named([("plate", isotropic(20.0)), ("body", isotropic(100.0))]),
            prescribed: ["plate_z0".to_owned()].into(),
            ..Default::default()
        };
        let source = |x: Vector| if x[0] < 0.065 { 40.0 / (0.05 * 0.004 * 0.006) } else { 0.0 };
        let loads = ThermalLoads {
            temperatures: named([("plate_z0", Value::Uniform(300.0))]),
            sources: named([("body", Value::Function(&source))]),
            ..Default::default()
        };
        let found = solve(&mesh, &model, &loads);
        let coldest = found.values.iter().copied().fold(f64::INFINITY, f64::min);
        println!("{degree:?}, rib: {coldest} K");
        assert!(coldest >= 290.0, "{degree:?}: {coldest} K without any cooling");
    }
}

/// Plate of 60 x 60 x 10 mm under chips of many sizes and places, 0.2 mm above it, each with the coarser or the finer side as the dependent one. Closing a uniform gap needs no larger shift than this gap. Then the surfaces
/// are 0.2 mm apart nowhere, and a uniform temperature and a rotation fit.
#[test]
fn gaps_over_part_of_a_surface_close_without_distortion() {
    const GAP: f64 = 2e-4;
    // Golden ratio steps fill the ranges evenly.
    let step = |i: usize, k: usize| (i as f64 * [0.618_034, 0.754_878, 0.569_840, 0.413_612][k]).fract();
    for degree in DEGREES {
        let (mut refused, mut farthest) = (0, 0.0_f64);
        for i in 1..=40 {
            let size = [0, 1].map(|k| 0.012 + 0.028 * step(i, k));
            let low = [0, 1].map(|k| (0.06 - size[k]) * step(i, 2 + k));
            let plate = cuboid(degree, "plate", [0.0, 0.0, -0.01], [0.06, 0.06, 0.0], [12, 12, 2]);
            let high = [low[0] + size[0], low[1] + size[1], 0.006];
            let chip = cuboid(degree, "chip", [low[0], low[1], GAP], high, [4, 4, 1]);
            let data = join([plate, chip]);
            for ties in both_ways("plate_z1", "chip_z0") {
                match Mesh::with_ties(data.clone(), std::slice::from_ref(&ties)) {
                    Ok(mesh) => {
                        for (now, before) in mesh.nodes().iter().zip(&data.nodes) {
                            farthest = farthest.max(length(std::array::from_fn(|d| now[d] - before[d])));
                        }
                    }
                    Err(MeshError::TieTooCoarse(_)) => refused += 1,
                    Err(error) => panic!("{degree:?}, chip {i}, {} depends: {error}", ties.dependent),
                }
            }
        }
        println!("{degree:?}: {refused} of 80 refused, farthest move {:.3} gaps", farthest / GAP);
        assert!(farthest <= 2.0 * GAP, "{degree:?}: moved by {farthest} m");
        assert!(refused <= 8, "{degree:?}: {refused} of 80 refused");
    }
}

/// A wavy plate `z = A sin(2π x / 6 mm + 0.5) cos(2π y / 6 mm)` under chips of many places and heights A, with quadratic elements whose nodes lie on the wave. Both surfaces describe it within a few micrometres, so the nodes have to
/// move by distances of this size only. That holds for vertices of the plate too that a chip hardly covers.
#[test]
fn wavy_surfaces_close_without_distortion() {
    const SIZE: f64 = 0.006;
    let step = |i: usize, k: usize| (i as f64 * [0.618_034, 0.754_878, 0.569_840][k]).fract();
    let mut refused = Vec::new();
    for i in 1..=60 {
        let height = 4e-4 * step(i, 0);
        let low = [0, 1].map(|k| 2e-3 * step(i, 1 + k));
        let n = 4 + i % 4;
        let plate = cuboid(Degree::Quadratic, "plate", [0.0, 0.0, -0.002], [SIZE, SIZE, 0.0], [n, n, 1]);
        let high = [low[0] + 0.0035, low[1] + 0.0035, 0.002];
        let chip = cuboid(Degree::Quadratic, "chip", [low[0], low[1], 0.0], high, [5, 5, 1]);
        let wave = |[x, y, z]: Vector| {
            let [a, b] = [x, y].map(|v| 2.0 * PI * v / SIZE);
            [x, y, z + height * (a + 0.5).sin() * b.cos()]
        };
        let data = moved(join([plate, chip]), wave);
        for ties in both_ways("plate_z1", "chip_z0") {
            match Mesh::with_ties(data.clone(), std::slice::from_ref(&ties)) {
                Ok(_) | Err(MeshError::TieTooCoarse(_)) => {}
                Err(error) => refused.push(format!("{n} cells, chip {i}, {}: {error}", ties.dependent)),
            }
        }
    }
    assert!(refused.is_empty(), "{} of 120 refused: {refused:#?}", refused.len());
}

/// Two shells with a lid across both. The tie between the shells moves nodes along the radius, which leaves no gap to the flat lid. So the order of the ties does not matter.
#[test]
fn a_lid_across_a_curved_tie_may_come_last() {
    let degree = Degree::Quadratic;
    {
        let shells = shells(degree, [0.01, 0.02, 0.03], 0.01, [[2, 5, 2], [2, 7, 2]]);
        let lid =
            moved(hollow_cylinder(degree, [0.01, 0.03], 0.005, [5, 9, 1]), |[x, y, z]| [x, y, z + 0.01]);
        let mut data = join([shells, part(lid, "lid")]);
        add_union(&mut data, "ends", &["inside_top", "outside_top"]);
        for lid in both_ways("ends", "lid_bottom") {
            let mut ties = vec![
                tie("shells", "inside_outer", "outside_inner"),
                TiedSurfaces { name: "lid".into(), ..lid },
            ];
            for order in ["lid last", "lid first"] {
                let error = Mesh::with_ties(data.clone(), &ties).err();
                assert_eq!(error, None, "{degree:?}, {}, {order}", ties[0].dependent);
                ties.reverse();
            }
        }
    }
}

/// A rib as in [`a_rib_thinner_than_the_faces_is_not_guessed`], but only 20 mm long, with its heat at the far end. The plate depends on it, and its vertices beside the pad stand for the rib. The calculation cannot know where
/// heat will enter, but the result shows that both sides differ. With the body as the dependent side, they agree much better.
#[test]
fn the_difference_at_a_tie_shows_faces_that_are_too_large() {
    let data = plate_with_rib(Degree::Linear, 0.045, 6);
    let model = ConductionModel {
        conductivities: named([("plate", isotropic(20.0)), ("body", isotropic(5.0))]),
        prescribed: ["plate_z0".to_owned()].into(),
        ..Default::default()
    };
    // Weak enough that the temperatures stay above absolute zero.
    let source = |x: Vector| if x[0] < 0.055 { 4.0 / (0.01 * 0.004 * 0.006) } else { 0.0 };
    let loads = ThermalLoads {
        temperatures: named([("plate_z0", Value::Uniform(300.0))]),
        sources: named([("body", Value::Function(&source))]),
        ..Default::default()
    };
    let [coarse, fine] =
        [("plate_z1", "body_z0"), ("body_z0", "plate_z1")].map(|(dependent, independent)| {
            let mesh = tied(data.clone(), &[tie("glue", dependent, independent)]);
            let found = solve(&mesh, &model, &loads).values;
            let range = |values: &[f64]| {
                let [low, high] =
                    [f64::min, f64::max].map(|better| values.iter().copied().reduce(better).expect("nodes"));
                high - low
            };
            let share = mesh.ties()[0].mean_difference(&mesh, &found) / range(&found);
            println!("{dependent} depends: difference {share:.3} of the range {:.1} K", range(&found));
            share
        });
    assert!(coarse > 0.05 && fine < 0.001, "{coarse}, {fine}");
}

/// The difference between both sides of a field with a slope and a step of 5 K.
#[test]
fn the_difference_at_a_tie_is_that_of_both_sides() {
    for degree in DEGREES {
        let data = stacked(degree, [0.02; 2], [0.01; 2], [[3, 3, 2], [4, 4, 2]], &Affine::IDENTITY);
        let mesh = tied(data, &[tie("tie", "lower_z1", "upper_z0")]);
        let upper: Vec<_> = mesh.regions().iter().filter(|region| region.name() == "upper").collect();
        let mut values: Vec<_> = mesh.nodes().iter().map(|x| 300.0 + 1e3 * x[0]).collect();
        assert!(mesh.ties()[0].mean_difference(&mesh, &values) < 1e-10);
        let nodes: std::collections::BTreeSet<_> =
            upper[0].elements().iter().flat_map(|&e| mesh.elements().nodes(e)).copied().collect();
        nodes.into_iter().for_each(|node| values[node] += 5.0);
        let found = mesh.ties()[0].mean_difference(&mesh, &values);
        assert!((found - 5.0).abs() < 1e-10, "{degree:?}: {found}");
    }
}

/// Adds the surface `name` with the faces of `others`.
fn add_union(data: &mut MeshData, name: &str, others: &[&str]) {
    let faces =
        data.surfaces.iter().filter(|(other, _)| others.contains(&other.as_str())).map(|(_, faces)| faces);
    let union = faces.cloned().reduce(|a, b| match (a, b) {
        (Triangles::Tri3(a), Triangles::Tri3(b)) => Triangles::Tri3([a, b].concat()),
        (Triangles::Tri6(a), Triangles::Tri6(b)) => Triangles::Tri6([a, b].concat()),
        _ => unreachable!("one degree"),
    });
    data.surfaces.push((name.into(), union.expect("surfaces")));
}

/// Quadratic elements with straight edges in place of linear ones.
fn straight_quadratic(mut data: MeshData) -> MeshData {
    let mut middles: BTreeMap<[usize; 2], usize> = BTreeMap::new();
    let mut nodes = data.nodes.clone();
    let mut middle = |a: usize, b: usize| {
        *middles.entry([a.min(b), a.max(b)]).or_insert_with(|| {
            nodes.push(scaled(0.5, sum([nodes[a], nodes[b]])));
            nodes.len() - 1
        })
    };
    let Elements::Tet4(all) = &data.elements else { unreachable!("linear") };
    let elements = all.iter().map(|&[a, b, c, d]| {
        [a, b, c, d, middle(a, b), middle(b, c), middle(a, c), middle(a, d), middle(b, d), middle(c, d)]
    });
    let elements: Vec<_> = elements.collect();
    for (_, faces) in &mut data.surfaces {
        let Triangles::Tri3(all) = &*faces else { unreachable!("linear") };
        let quadratic = all.iter().map(|&[a, b, c]| [a, b, c, middle(a, b), middle(b, c), middle(a, c)]);
        *faces = Triangles::Tri6(quadratic.collect());
    }
    data.elements = Elements::Tet10(elements);
    data.nodes = nodes;
    data
}

/// Many small tiles on a plate whose faces are as large as the tiles. All of its vertices are covered, but each serves several tiles and would only control their mean.
#[test]
fn tiles_as_small_as_the_faces_are_refused() {
    for degree in DEGREES {
        let plate = cuboid(degree, "plate", [0.0, 0.0, -0.01], [0.06, 0.04, 0.0], [6, 4, 2]);
        let mut names = Vec::new();
        let mut parts = vec![plate];
        for (i, j) in (0..6).flat_map(|i| (0..4).map(move |j| (i, j))) {
            let low = [0.01 * f64::from(i) + 0.0002, 0.01 * f64::from(j) + 0.0002];
            let name = format!("tile{i}{j}");
            parts.push(cuboid(
                degree,
                &name,
                [low[0], low[1], 0.0],
                [low[0] + 0.0096, low[1] + 0.0096, 0.002],
                [3, 3, 1],
            ));
            names.push(format!("{name}_z0"));
        }
        let mut data = join(parts);
        let names: Vec<_> = names.iter().map(String::as_str).collect();
        add_union(&mut data, "tiles", &names);
        let error = Mesh::with_ties(data.clone(), &[tie("glue", "plate_z1", "tiles")]);
        assert_eq!(error.expect_err("too coarse"), MeshError::TieTooCoarse("glue".into()), "{degree:?}");
        tied(data, &[tie("glue", "tiles", "plate_z1")]);
    }
}

/// Two blocks that meet at a paraboloid with a radius of curvature like that of a small lens. Faces beside each other lie in different planes, and have to divide their common edge alike, so that nothing is covered twice.
#[test]
fn surfaces_curved_in_two_directions_are_covered_once() {
    for radius in [0.015, 0.02, 0.03] {
        for (coarse, fine) in [(2, 3), (2, 5), (3, 8), (4, 11), (5, 20)] {
            let data = stacked(
                Degree::Quadratic,
                [0.02; 2],
                [0.01; 2],
                [[coarse, coarse, 2], [fine, fine, 2]],
                &Affine::IDENTITY,
            );
            let bent = moved(data, |[x, y, z]| {
                let [dx, dy] = [x - 0.01, y - 0.01];
                [x, y, z + 0.5 * (dx * dx + dy * dy) / radius]
            });
            for ties in both_ways("lower_z1", "upper_z0") {
                let mesh = tied_within(bent.clone(), &ties, 1e-3);
                // Area of the paraboloid, by the midpoint rule with 200 x 200 cells of 0.1 mm.
                let cell = 1e-4;
                let slope = |i: usize| ((i as f64 + 0.5) * cell - 0.01) / radius;
                let area: f64 = (0..200)
                    .flat_map(|i| (0..200).map(move |j| (i, j)))
                    .map(|(i, j)| (1.0 + slope(i).powi(2) + slope(j).powi(2)).sqrt() * cell * cell)
                    .sum();
                let covered = mesh.ties()[0].covered_area() / area;
                println!("{radius}, {coarse}:{fine}, {} depends: covered {covered:.5}", ties.dependent);
                assert!((covered - 1.0).abs() < 0.02, "{covered}");
            }
        }
    }
}

/// A step whose foot touches a base and whose shelf lies 1.5 mm above it, with a slit between both. The gap is real, however large the faces of the flat base are, and also if the base, the foot or the shelf ends in a chamfer.
#[test]
fn large_flat_faces_do_not_close_a_real_gap() {
    let planes = |low: f64, high: f64, cells: usize, chamfer: f64| -> Vec<f64> {
        let even = (0..=cells).map(|i| low + (high - low) * i as f64 / cells as f64);
        even.chain((chamfer > 0.0).then_some(high + chamfer)).collect()
    };
    for degree in DEGREES {
        for cells in [1, 2, 4, 8] {
            for [of_base, of_foot, of_shelf] in
                [[0.0; 3], [0.003, 0.0, 0.0], [0.0, 0.001, 0.0], [0.0, 0.0, 0.0004], [0.0, 0.0, 0.001]]
            {
                // At 45°, beyond the flat faces.
                let y = planes(0.0, 0.04, cells, 0.0);
                let base = grid(degree, [&planes(0.0, 0.04, cells, of_base), &y, &[-0.01, 0.0]]);
                let base = moved(base, |[x, y, z]| [x, y, z - (x - 0.04).max(0.0) * (1.0 + z / 0.01)]);
                let fine = planes(0.0, 0.04, 16, 0.0);
                let foot = grid(degree, [&planes(0.0, 0.02, 8, of_foot), &fine, &[0.0, 0.005, 0.01]]);
                let foot = moved(foot, |[x, y, z]| [x, y, z + (x - 0.02).max(0.0) * (1.0 - z / 0.01)]);
                let shelf = grid(degree, [&planes(0.022, 0.038, 7, of_shelf), &fine, &[0.0, 0.005, 0.01]]);
                let shelf =
                    moved(shelf, |[x, y, z]| [x, y, z + 0.0015 + (x - 0.038).max(0.0) * (1.0 - z / 0.01)]);
                let mut data = join([part(base, "base"), part(foot, "foot"), part(shelf, "shelf")]);
                add_union(&mut data, "step", &["foot_z0", "shelf_z0"]);
                for ties in both_ways("step", "base_z1") {
                    let case = format!(
                        "{degree:?}, {cells} cells, chamfers {of_base}, {of_foot}, {of_shelf}, {} depends",
                        ties.dependent
                    );
                    match Mesh::with_ties(data.clone(), std::slice::from_ref(&ties)) {
                        // The shelf, or chamfers.
                        Err(MeshError::TieUnclear { gaps: [_, high], .. }) => assert!(high < 0.004),
                        Ok(mesh) => {
                            let covered = mesh.ties()[0].covered_area() / 0.0008;
                            assert!((covered - 1.0).abs() < 1e-9, "{case}: {covered}");
                        }
                        Err(error) => assert_eq!(error, MeshError::TieTooCoarse("joint".into()), "{case}"),
                    }
                    let ties = TiedSurfaces { max_gap: Some(1e-6), ..ties };
                    let mesh = match Mesh::with_ties(data.clone(), std::slice::from_ref(&ties)) {
                        Ok(mesh) => mesh,
                        Err(error) => {
                            // A base this coarse cannot depend on the foot.
                            assert!(ties.dependent == "base_z1" && cells < 8, "{case}: {error}");
                            continue;
                        }
                    };
                    let tie = &mesh.ties()[0];
                    let covered = tie.covered_area() / 0.0008;
                    println!("{case}: covered {covered:.4}, gap {:.1e} m", tie.largest_gap());
                    assert!((covered - 1.0).abs() < 1e-9 && tie.largest_gap() < 1e-15, "{case}: {covered}");
                    let moved = mesh.nodes().iter().zip(&data.nodes).map(|(&a, &b)| length(difference(a, b)));
                    assert!(moved.fold(0.0, f64::max) < 1e-15, "{case}");
                }
            }
        }
    }
}

/// A chip that covers half a plate, and beside it a heated pin far smaller than the faces of the plate. However small, the pin is a contact of its own, and the chip says nothing about its temperature.
#[test]
fn a_tiny_pin_is_a_contact() {
    for degree in DEGREES {
        for width in [0.0001, 0.0002, 0.0004] {
            let plate = cuboid(degree, "plate", [0.0, 0.0, -0.01], [0.04, 0.04, 0.0], [4, 4, 2]);
            let chip = cuboid(degree, "chip", [0.0, 0.0, 0.0], [0.0202, 0.04, 0.004], [5, 9, 1]);
            let pin = cuboid(
                degree,
                "pin",
                [0.0261, 0.0173, 0.0],
                [0.0261 + width, 0.0173 + width, 0.0005],
                [1, 1, 2],
            );
            let mut data = join([plate, chip, pin]);
            add_union(&mut data, "above", &["chip_z0", "pin_z0"]);
            let error = Mesh::with_ties(data.clone(), &[tie("glue", "plate_z1", "above")]);
            assert_eq!(
                error.expect_err("too coarse"),
                MeshError::TieTooCoarse("glue".into()),
                "{degree:?}, {width}"
            );
            tied(data, &[tie("glue", "above", "plate_z1")]);
        }
    }
}

/// Pads that lie on a polygon of 6 chords instead of a round shaft. Some touch no chord, and look to the library like a shelf above a flat face.
#[test]
fn pads_on_a_coarse_shaft_are_not_left_out() {
    const RADII: [f64; 3] = [0.01, 0.02, 0.025];
    for degree in DEGREES {
        let sector = |name: &str, radii: [f64; 2], angles: [f64; 2], cells: [usize; 3]| {
            let low = [radii[0], angles[0].to_radians(), 0.0];
            let data = cuboid(Degree::Linear, name, low, [radii[1], angles[1].to_radians(), 0.02], cells);
            let data = moved(data, |[r, angle, z]| [r * angle.cos(), r * angle.sin(), z]);
            if degree == Degree::Linear { data } else { straight_quadratic(data) }
        };
        let mut parts = vec![sector("shaft", [RADII[0], RADII[1]], [0.0, 120.0], [2, 6, 3])];
        let names: Vec<_> = (0..8).map(|i| format!("pad{i}")).collect();
        for (i, name) in names.iter().enumerate() {
            let start = 15.0 * i as f64 + 2.25;
            parts.push(sector(name, [RADII[1], RADII[2]], [start, start + 10.5], [2, 6, 12]));
        }
        let mut data = join(parts);
        let names: Vec<_> = names.iter().map(|name| format!("{name}_x0")).collect();
        add_union(&mut data, "pads", &names.iter().map(String::as_str).collect::<Vec<_>>());
        let pads = tie("joint", "pads", "shaft_x1");
        let error = Mesh::with_ties(data.clone(), std::slice::from_ref(&pads)).expect_err("unclear");
        assert!(matches!(error, MeshError::TieUnclear { .. }), "{error}");
        // Distorted chords of 20° reach up to 26°.
        let max_gap = sagitta(RADII[1], 2.0 * RADII[1] * 13_f64.to_radians().sin());
        let covered = tied_within(data, &pads, max_gap).ties()[0].covered_area();
        let covered = covered / (8.0 * RADII[1] * 10.5_f64.to_radians() * 0.02);
        println!("{degree:?}: covered {covered:.5}");
        assert!((covered - 1.0).abs() < 0.001, "{covered}");
    }
}

/// Fine faces opposite a single curved one around a quarter of a cylinder, which is tilted by up to 45° against the plane through its corners.
#[test]
fn a_curved_face_around_a_quarter_is_covered() {
    let data = shells(Degree::Quadratic, [0.01, 0.02, 0.03], 0.02, [[2, 1, 2], [2, 24, 20]]);
    let mesh = tied_within(data, &tie("joint", "outside_inner", "inside_outer"), 1e-3);
    let covered = mesh.ties()[0].covered_area() / (0.02 * FRAC_PI_2 * 0.02);
    println!("covered {covered:.4}, gap {:.1e} m", mesh.ties()[0].largest_gap());
    assert!((covered - 1.0).abs() < 0.01, "{covered}");
}

/// Edges of a square face that bow in turn up and down by `a`. `∫ λ_i 4 λ_j λ_k dA` is `2 A / 15` if the vertex i belongs to the edge, else `A / 15`, so the sum over both edges at each corner vanishes: no linear function notices
/// the gap. It has to be closed all the same, or a rotation would cause stress.
#[test]
fn edges_that_bow_in_turn_are_straightened() {
    for bow in [1e-7, 1e-4] {
        let lower = part(grid(Degree::Quadratic, [&[0.0, 0.01], &[0.0, 0.01], &[-0.01, 0.0]]), "lower");
        let upper = part(grid(Degree::Quadratic, [&[0.0, 0.01], &[0.0, 0.01], &[0.0, 0.01]]), "upper");
        let is_middle = |x: f64| (x - 0.005).abs() < 1e-9;
        let upper = moved(upper, |[x, y, z]| {
            let shift = match (z.abs() < 1e-9, is_middle(x), is_middle(y)) {
                (true, true, false) => bow,
                (true, false, true) => -bow,
                _ => 0.0,
            };
            [x, y, z + shift]
        });
        let mesh = tied(join([lower, upper]), &[tie("glue", "upper_z0", "lower_z1")]);
        let surface = mesh.surface("upper_z0").expect("surface");
        let nodes = surface.facets().iter().flat_map(|facet| mesh.face_nodes(facet.face));
        let highest = nodes.map(|node| mesh.nodes()[node][2].abs()).fold(0.0, f64::max);
        assert!(highest < 1e-15, "{bow}: {highest:e} m");
    }
}

/// A block that lies flat on a plate for the first half and then rises. Faces at the kink are partly close, and must not stay open without a question.
#[test]
fn surfaces_that_part_slowly_are_not_guessed() {
    for degree in DEGREES {
        for cells in [2, 4, 8] {
            for slope in [0.1, 0.2, 0.3] {
                let even: Vec<_> = (0..=cells).map(|i| 0.04 * i as f64 / cells as f64).collect();
                let lower = part(grid(degree, [&even, &even, &[-0.01, 0.0]]), "lower");
                let upper = part(grid(degree, [&even, &even, &[0.0, 0.01]]), "upper");
                let upper = moved(upper, |[x, y, z]| [x, y, z + slope * (x - 0.02).max(0.0)]);
                // Seen along the normal of the slope, its end lies beyond that of the plate by slope² * 20 mm.
                let lost = 0.5 * slope * slope + 1e-3;
                let data = join([lower, upper]);
                for ties in both_ways("lower_z1", "upper_z0") {
                    let case = format!("{degree:?}, {cells} cells, slope {slope}, {}", ties.dependent);
                    let high = match Mesh::with_ties(data.clone(), std::slice::from_ref(&ties)) {
                        Err(MeshError::TieUnclear { gaps: [low, high], .. }) => {
                            assert!(0.0 < low && low <= high, "{case}: {low}, {high}");
                            high
                        }
                        Err(error) => panic!("{case}: {error}"),
                        // Everywhere closer than a tenth of these large faces.
                        Ok(mesh) => {
                            let covered = mesh.ties()[0].covered_area() / 0.0016;
                            assert!(covered > 1.0 - lost, "{case}: {covered}");
                            continue;
                        }
                    };
                    // The limit decides, and the range in the error leads to all that is closer than a tenth of the edges.
                    let edge = 0.04 / cells as f64 * 2.0_f64.sqrt();
                    let close = (0.5 + 0.1 * edge / slope / 0.04).min(1.0);
                    for (max_gap, expected) in [(1e-6, 0.5), (1.001 * high, close)] {
                        let ties = TiedSurfaces { max_gap: Some(max_gap), ..ties.clone() };
                        let mesh = match Mesh::with_ties(data.clone(), &[ties]) {
                            Ok(mesh) => mesh,
                            Err(error) => panic!("{case}, {max_gap}: {error}"),
                        };
                        let covered = mesh.ties()[0].covered_area() / 0.0016;
                        println!("{case}, {max_gap:.1e}: {covered:.4}");
                        assert!(covered > expected - lost, "{case}: {covered}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_largest_gap_must_be_a_length() {
    for max_gap in [0.0, -1e-3, f64::NAN, f64::INFINITY] {
        let ties = TiedSurfaces { max_gap: Some(max_gap), ..tie("glue", "lower_z1", "upper_z0") };
        let error = Mesh::with_ties(cubes(Degree::Linear, [0.0; 3]), &[ties]).expect_err("no length");
        assert!(matches!(error, MeshError::TieMaxGap { .. }), "{error}");
    }
}

/// Two layers on a sphere with faces close to equilateral, which lie farther below the sphere than others of the same size. With a conductance, every face that is left out insulates.
#[test]
fn equilateral_faces_on_a_sphere_stay_tied() {
    const SIDE: f64 = 0.02;
    for degree in DEGREES {
        for (radius, coarse, fine) in [(0.05, 3_u32, 15), (0.05, 2, 12), (0.03, 4, 20)] {
            // Lines of the grid meet at 60°, and edges are straight.
            let layer = |name: &str, cells: usize, heights: [f64; 2]| {
                let mut data = cuboid(
                    Degree::Linear,
                    name,
                    [0.0, 0.0, heights[0]],
                    [SIDE, SIDE, heights[1]],
                    [cells, cells, 1],
                );
                for node in &mut data.nodes {
                    let plane =
                        [node[0] - 0.5 * node[1] - 0.25 * SIDE, 0.75_f64.sqrt() * (node[1] - 0.5 * SIDE)];
                    let direction = [plane[0], plane[1], radius];
                    *node = scaled((radius + node[2]) / length(direction), direction);
                }
                match degree {
                    Degree::Linear => data,
                    Degree::Quadratic => straight_quadratic(data),
                }
            };
            let data =
                join([layer("lower", coarse as usize, [-0.002, 0.0]), layer("upper", fine, [0.0, 0.002])]);
            // At the centre of an equilateral face, 1/√3 of the edge from its corners. Distorted edges are up to 20 % longer.
            let max_gap = 1.2_f64.powi(2) * sagitta(radius, 2.0 / 3.0_f64.sqrt() * SIDE / f64::from(coarse));
            let whole = tied_within(data.clone(), &tie("joint", "upper_z0", "lower_z1"), max_gap);
            let area: f64 = whole
                .surface("upper_z0")
                .expect("surface")
                .facets()
                .iter()
                .map(|facet| {
                    let x: Vec<_> =
                        whole.face_nodes(facet.face).take(3).map(|node| whole.nodes()[node]).collect();
                    0.5 * length(cross(difference(x[1], x[0]), difference(x[2], x[0])))
                })
                .sum();
            for ties in both_ways("lower_z1", "upper_z0") {
                let covered = tied_within(data.clone(), &ties, max_gap).ties()[0].covered_area() / area;
                println!(
                    "{degree:?}, R = {radius}, {coarse}:{fine}, {} depends: covered {covered:.4}",
                    ties.dependent
                );
                // The sides of both layers are different polygons.
                assert!((covered - 1.0).abs() < 0.03, "{covered}");
            }
        }
    }
}

/// A sector of two shells with a single chord along the arc on one side, which has no neighbour that shows the bend.
#[test]
fn a_single_chord_stays_tied_to_fine_faces() {
    const RADII: [f64; 3] = [0.018, 0.02, 0.022];
    for (degrees, fine) in [(30.0_f64, 3), (30.0, 8), (45.0, 3), (45.0, 8)] {
        let sector = |name: &str, radii: [f64; 2], around: usize| {
            let data =
                cuboid(Degree::Linear, name, [radii[0], 0.0, 0.0], [radii[1], 1.0, 0.01], [1, around, 2]);
            moved(data, move |[r, share, z]| {
                let (sin, cos) = (share * degrees.to_radians()).sin_cos();
                [r * cos, r * sin, z]
            })
        };
        let data =
            join([sector("inside", [RADII[0], RADII[1]], 1), sector("outside", [RADII[1], RADII[2]], fine)]);
        let arc = RADII[1] * degrees.to_radians() * 0.01;
        for ties in both_ways("inside_x1", "outside_x0") {
            let max_gap = 1.01 * sagitta(RADII[1], 2.0 * RADII[1] * (0.5 * degrees.to_radians()).sin());
            let covered = tied_within(data.clone(), &ties, max_gap).ties()[0].covered_area() / arc;
            println!("{degrees}°, 1:{fine}, {} depends: covered {covered:.4}", ties.dependent);
            assert!((covered - 1.0).abs() < 0.04, "{covered}");
        }
    }
}

/// A chip that covers a plate, and a frame beside it that overlaps the plate by rounding of its coordinates. That is no contact that needs a vertex of its own.
#[test]
fn parts_that_overlap_by_rounding_are_no_contacts() {
    for degree in DEGREES {
        for width in [0.0, 1e-12, 1e-9, 1e-6] {
            let plate = cuboid(degree, "plate", [0.0, 0.0, -0.01], [0.03, 0.03, 0.0], [3, 3, 1]);
            let chip = cuboid(degree, "chip", [0.0, 0.0, 0.0], [0.0299, 0.03, 0.004], [7, 7, 1]);
            let frame = cuboid(degree, "frame", [0.03 - width, 0.0, 0.0], [0.04, 0.03, 0.004], [2, 5, 1]);
            let mut data = join([plate, chip, frame]);
            add_union(&mut data, "above", &["chip_z0", "frame_z0"]);
            let mesh = Mesh::with_ties(data, &[tie("glue", "plate_z1", "above")]);
            let mesh = mesh.unwrap_or_else(|error| panic!("{degree:?}, {width} m: {error}"));
            let covered = mesh.ties()[0].covered_area() / (0.0299 * 0.03);
            assert!((covered - 1.0).abs() < 1e-4, "{degree:?}, {width} m: {covered}");
        }
    }
}

/// Chords of 15° leave a gap of 0.03 of their length. The faces of the other side are up to 13 times smaller, and all of them have to take part. With a conductance, every face that is left out insulates.
/// The heat between the cylinders of 300 and 400 K is `ΔT / Σ R` with the resistances `ln(r₂ / r₁) / (k θ h)` of each and `1 / (h_c θ r h)` of the joint.
#[test]
fn much_finer_faces_stay_tied_to_coarse_chords() {
    const RADII: [f64; 3] = [0.01, 0.02, 0.03];
    const HEIGHT: f64 = 0.02;
    let area = FRAC_PI_2 * RADII[1] * HEIGHT;
    let (k, conductance) = (200.0, 100.0);
    let resistance = (RADII[2] / RADII[0]).ln() / (k * FRAC_PI_2 * HEIGHT) + 1.0 / (conductance * area);
    for (around, along) in [(24, 16), (36, 24), (54, 36)] {
        let data = shells(Degree::Linear, RADII, HEIGHT, [[2, around, along], [2, 6, 4]]);
        let max_gap = 1.01 * sagitta(RADII[1], 2.0 * RADII[1] * 7.5_f64.to_radians().sin());
        let mesh = tied_within(data, &tie("joint", "inside_outer", "outside_inner"), max_gap);
        let covered = mesh.ties()[0].covered_area() / area;
        let model = ConductionModel {
            conductivities: named([("inside", isotropic(k)), ("outside", isotropic(k))]),
            conductances: named([("joint", conductance)]),
            prescribed: ["inside_inner".to_owned(), "outside_outer".to_owned()].into(),
            ..Default::default()
        };
        let loads = ThermalLoads {
            temperatures: named([
                ("inside_inner", Value::Uniform(400.0)),
                ("outside_outer", Value::Uniform(300.0)),
            ]),
            ..Default::default()
        };
        let heat = solve(&mesh, &model, &loads).heat.prescribed["inside_inner"] * resistance / 100.0;
        println!("{around} x {along}: covered {covered:.4}, heat {heat:.4}");
        assert!((covered - 1.0).abs() < 0.01 && (heat - 1.0).abs() < 0.01, "{around}: {covered}, {heat}");
    }
}

/// A uniform flux along the axis through two stacked quarters of a ring. Their round edges are polygons of other chords in each part, also inside the surfaces. A point between chord and arc belongs to another face than the
/// chords tell, or to none at the end. Chords of an arc of angle φ are `φ / 8` of their length away from it in the middle, which is a tenth for 2 elements per quarter.
#[test]
fn a_uniform_flux_passes_round_edges() {
    let mut errors = Vec::new();
    for cells in [[2, 3], [4, 6], [8, 12]] {
        let ring = |name, around: usize, shift: f64| {
            let data = hollow_cylinder(Degree::Quadratic, [0.005, 0.02], 0.005, [around, around, 2]);
            moved(part(data, name), move |[x, y, z]| [x, y, z + shift])
        };
        let data = join([ring("lower", cells[0], 0.0), ring("upper", cells[1], 0.005)]);
        let mesh = tied(data, &[tie("joint", "lower_top", "upper_bottom")]);
        let covered =
            mesh.ties()[0].covered_area() / (0.5 * FRAC_PI_2 * (0.02_f64.powi(2) - 0.005_f64.powi(2)));
        let model = ConductionModel {
            conductivities: named([("lower", isotropic(10.0)), ("upper", isotropic(10.0))]),
            prescribed: ["lower_bottom".to_owned()].into(),
            ..Default::default()
        };
        // The gradient is 1e4 K/m, over 10 mm.
        let loads = ThermalLoads {
            temperatures: named([("lower_bottom", Value::Uniform(300.0))]),
            fluxes: named([("upper_top", Value::Uniform(1e5))]),
            ..Default::default()
        };
        let found = solve(&mesh, &model, &loads);
        let exact = mesh.nodes().iter().map(|x| 300.0 + 1e4 * x[2]);
        let error = found.values.iter().zip(exact).map(|(t, e)| (t - e).abs()).fold(0.0, f64::max) / 100.0;
        println!("{cells:?}: covered {covered:.6}, error {error:.2e} of the range");
        errors.push(error);
    }
    assert!(errors[0] < 5e-3 && errors[1] < 5e-4 && errors[2] < 1e-4, "{errors:?}");
}

/// Jumps of a temperature that only one side prescribes, and parts that start at different temperatures. Whatever evens out at once, the heat supplied is the heat stored, and
/// what has gone through the tie is what the dependent part has lost, apart from what it got from outside. Just after a jump, the closest field in the norm of the heat capacity can lie beyond the given temperatures, but
/// heat conduction evens this out: after 100 s, it has come further than the 20 mm of the body.
#[test]
fn jumps_at_a_tie_conserve_heat() {
    for degree in DEGREES {
        for ties in both_ways("lower_z1", "upper_z0") {
            for (jump, upper) in [(100.0, 300.0), (0.0, 400.0), (100.0, 400.0)] {
                let case = format!("{degree:?}, {} depends, jump {jump}, upper {upper}", ties.dependent);
                let data = stacked(degree, [0.02; 2], [0.01; 2], [[3, 3, 2], [4, 4, 2]], &Affine::IDENTITY);
                let mesh = tied(data, std::slice::from_ref(&ties));
                let model = ConductionModel {
                    conductivities: named([("lower", isotropic(4.0)), ("upper", isotropic(30.0))]),
                    prescribed: ["lower_x0".to_owned()].into(),
                    ..Default::default()
                };
                let problem = TransientConduction::new(&mesh, &model, &capacities(), &SparseCholesky)
                    .expect("valid model");
                // The mean of the given temperatures of both parts, as the nodes have them.
                let start: Vec<_> =
                    mesh.nodes().iter().map(|x| if x[2] > 1e-6 { upper } else { 300.0 }).collect();
                let initial = |x: Vector| if x[2] > 1e-6 { upper } else { 300.0 };
                let loads = ThermalLoads {
                    temperatures: named([("lower_x0", Value::Uniform(300.0 + jump))]),
                    ..Default::default()
                };
                let held = |values: &[f64], part: usize| {
                    CAPACITIES[part] * integrals_by_region(&mesh, values, |_, _| 1.0)[part]
                };
                let depends = part_of(&mesh, &ties.dependent);
                let scale = held(&start, 0) + held(&start, 1);
                let mut range = [0.0; 2];
                let output = |state: &_| {
                    let state: &thermo_fem::thermal::TransientTemperature = state;
                    let supplied = state.heat.prescribed["lower_x0"];
                    let now = held(&state.values, 0) + held(&state.values, 1);
                    let at = state.time;
                    assert!((state.stored - supplied).abs() <= 1e-10 * scale, "{case}, {at} s: {supplied} J");
                    assert!((now - scale - supplied).abs() <= 1e-10 * scale, "{case}, {at} s: {now} J held");
                    let gained = held(&state.values, depends) - held(&start, depends);
                    let outside = if depends == 0 { supplied } else { 0.0 };
                    let through = state.heat.interfaces["tie"];
                    let missing = gained - outside + through;
                    assert!(
                        missing.abs() <= 1e-10 * scale,
                        "{case}, {at} s: {missing} J, {through} J through"
                    );
                    range = [f64::INFINITY, f64::NEG_INFINITY];
                    for &value in &state.values {
                        range = [range[0].min(value), range[1].max(value)];
                    }
                    if at == 0.0 {
                        println!("{case}: {range:.1?} K");
                    }
                };
                let intervals = [Interval { end: 1.0, steps: 4 }, Interval { end: 100.0, steps: 10 }];
                problem
                    .solve(Value::Function(&initial), &loads, &intervals, TimeMethod::default(), output)
                    .expect("valid loads");
                let [low, high] = [300.0, upper.max(300.0 + jump)];
                assert!(range[0] > low - 1.0 && range[1] < high + 1.0, "{case}: {range:?} K");
            }
        }
    }
}

/// Heat enters a plate of 20 x 10 mm at one end and leaves through a chip of 1 mm that conducts worse, whose other end has 300 K. Only the chip depends and has the prescribed temperature, so the heat has to pass the tie right next to it. Conditions at the vertices alone would force it
/// through the chip farther away: the plate became 43 % and 19 % too warm on these meshes.
///
/// The expected rise comes from a mesh in one piece whose cells become smaller towards the end of the joint, where the flux is singular. With half as many cells, it changes by less than 1 %. The meshes here are as coarse there as elsewhere, hence the limit.
#[test]
fn heat_leaves_next_to_a_prescribed_side() {
    const SIZE: [f64; 2] = [0.02, 0.01];
    let rise = |mesh: &Mesh, [inlet, outlet]: [&str; 2]| {
        let model = ConductionModel {
            conductivities: named([("plate", isotropic(10.0)), ("chip", isotropic(3.0))]),
            prescribed: [outlet.to_owned()].into(),
            ..Default::default()
        };
        let loads = ThermalLoads {
            temperatures: named([(outlet, Value::Uniform(300.0))]),
            fluxes: named([(inlet, Value::Uniform(1e4))]),
            ..Default::default()
        };
        let found = solve(mesh, &model, &loads);
        let at_inlet = mesh.nodes().iter().zip(&found.values).filter(|(x, _)| x[0] == 0.0 && x[2] < 0.0);
        let rises: Vec<_> = at_inlet.map(|(_, value)| value - 300.0).collect();
        rises.iter().sum::<f64>() / rises.len() as f64
    };
    let in_one_piece = |cells: usize| {
        // Planes from 0 to `length`, closer to each other near `length`.
        let towards = |length: f64, n: usize| {
            graded(length, n, 200.0).iter().rev().map(|x| length - x).collect::<Vec<_>>()
        };
        let x = towards(SIZE[0], 2 * cells);
        let below = towards(SIZE[1], cells).into_iter().map(|z| z - SIZE[1]);
        let above = graded(0.001, cells, 50.0).into_iter().skip(1);
        let z: Vec<_> = below.chain(above).collect();
        let data = grid(Degree::Quadratic, [&x, &[0.0, 0.01], &z]);
        let mut data = divide(data, ["plate", "chip"], "joint", |x| x[2] > 0.0);
        add_part(&mut data, "x0", "inlet", |x| x[2] < 0.0);
        add_part(&mut data, "x1", "outlet", |x| x[2] > 0.0);
        rise(&Mesh::new(data).expect("valid mesh"), ["inlet", "outlet"])
    };
    let (coarse, expected) = (in_one_piece(8), in_one_piece(16));
    println!("In one piece {coarse} and {expected} K");
    assert!((coarse / expected - 1.0).abs() < 0.01, "{coarse} and {expected} K");
    for [n, m] in [[6, 4], [12, 8]] {
        let plate =
            cuboid(Degree::Quadratic, "plate", [0.0, 0.0, -SIZE[1]], [SIZE[0], 0.01, 0.0], [n, n / 2, n / 2]);
        let chip = cuboid(Degree::Quadratic, "chip", [0.0; 3], [SIZE[0], 0.01, 0.001], [m, m / 2, 1]);
        let mesh = tied(join([plate, chip]), &[tie("tie", "chip_z0", "plate_z1")]);
        let found = rise(&mesh, ["plate_x0", "chip_x1"]);
        println!("{n} and {m} cells: {found} K, {:+.3}", found / expected - 1.0);
        assert!((found / expected - 1.0).abs() < 0.15, "{n} and {m} cells: {found} K, expected {expected} K");
    }
}

/// Mistakes in the choice of surfaces are named, not hidden by a message about coincident nodes, and nothing is tied twice or left open without an error.
#[test]
fn unsuitable_surfaces_are_refused() {
    for degree in DEGREES {
        let data = stacked(degree, [0.02; 2], [0.01; 2], [[2, 2, 1], [2, 2, 1]], &Affine::IDENTITY);
        let refused = |data: &MeshData, ties: &[TiedSurfaces]| {
            Mesh::with_ties(data.clone(), ties).expect_err("unsuitable surfaces")
        };
        let error = refused(&data, &[tie("t", "lower_z2", "upper_z0")]);
        assert_eq!(error, MeshError::TieSurface { tie: "t".into(), surface: "lower_z2".into() });
        let error = refused(&data, &[tie("t", "lower_z1", "lower_z1")]);
        assert_eq!(error, MeshError::TiedToItself { tie: "t".into(), surface: "lower_z1".into() });

        // Two foils above each other, both within a tenth of the 10 mm of a face.
        let base = cuboid(degree, "base", [0.0, 0.0, -0.01], [0.04, 0.04, 0.0], [4, 4, 1]);
        let foil = |name, z| cuboid(degree, name, [0.0, 0.0, z], [0.04, 0.04, z + 2e-4], [5, 5, 1]);
        let mut data = join([base, foil("a", 0.0), foil("b", 5e-4)]);
        let both = |data: &MeshData, names: [&str; 2]| {
            let of = |name: &str| {
                let (_, triangles) = data.surfaces.iter().find(|(other, _)| other == name).expect("surface");
                triangles.clone()
            };
            match names.map(of) {
                [Triangles::Tri3(a), Triangles::Tri3(b)] => Triangles::Tri3([a, b].concat()),
                [Triangles::Tri6(a), Triangles::Tri6(b)] => Triangles::Tri6([a, b].concat()),
                _ => unreachable!("one degree"),
            }
        };
        data.surfaces.push(("foils".into(), both(&data, ["a_z0", "b_z0"])));
        for ties in both_ways("base_z1", "foils") {
            let error = refused(&data, &[ties]);
            assert!(
                matches!(error, MeshError::TiedTwice { ref surface, .. } if surface == "base_z1"),
                "{error}"
            );
        }

        // Two tiles between two plates, whose common face nothing connects.
        let tile = |name, x: f64| cuboid(degree, name, [x, 0.0, 0.0], [x + 0.01, 0.01, 0.002], [1, 1, 1]);
        let plate = |name, z: f64| cuboid(degree, name, [0.0, 0.0, z], [0.02, 0.01, z + 0.01], [3, 2, 1]);
        let mut data = join([tile("a", 0.0), tile("b", 0.01), plate("under", -0.01), plate("over", 0.002)]);
        data.surfaces.push(("low".into(), both(&data, ["a_z0", "b_z0"])));
        data.surfaces.push(("high".into(), both(&data, ["a_z1", "b_z1"])));
        let ties = [tie("low_glue", "low", "under_z1"), tie("high_glue", "high", "over_z0")];
        if degree == Degree::Linear {
            assert!(matches!(refused(&data, &ties), MeshError::CoincidentNodes { .. }));
        }
        let all = [&ties[..], &[tie("side", "a_x1", "b_x0")]].concat();
        // The third tie accounts for the face, whatever else is wrong with parts of one element.
        if let Err(error) = Mesh::with_ties(data, &all) {
            assert!(!matches!(error, MeshError::CoincidentNodes { .. }), "{error}");
        }
    }
    // One vertex in the middle of 52 x 52 quadratic cells. Its own faces cover three quarters of the 105 x 105 nodes, and the edges around it depend on the others.
    let data = stacked(Degree::Quadratic, [0.02; 2], [0.01; 2], [[52, 52, 1], [2, 2, 1]], &Affine::IDENTITY);
    let error = Mesh::with_ties(data, &[tie("t", "upper_z0", "lower_z1")]).expect_err("too uneven");
    assert!(matches!(error, MeshError::TieTooUneven { nodes, .. } if nodes > 11_000), "{error}");
}

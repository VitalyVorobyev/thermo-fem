//! Steady conduction with radiation between surfaces, against closed forms and separate calculations.
//!
//! The view factors are approximate, but have tests of their own. Most arrangements here are so symmetric that all faces of a surface see the same. Then the
//! radiosity, which the method takes as constant on each face, really is constant, and the closed form holds for the mesh as it is, without an error from flat
//! facets or the size of the faces.
//!
//! With the emissive power `E = σ T⁴`, two surfaces of which the first one does not see itself exchange (Hottel's network method)
//!
//! ```text
//! Q = A₁ (E₁ - E₂) / (1/ε₁ + A₁/A₂ (1/ε₂ - 1)) .
//! ```
//!
//! For similar polyhedra one inside the other, `A₁/A₂` is the square of the ratio of their sizes, as for spheres.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use thermo_fem::enclosure::{Enclosure, ViewFactors};
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::Conductivity;
use thermo_fem::mesh::{Elements, Mesh, MeshData};
use thermo_fem::surface::SurfaceView;
use thermo_fem::thermal::{
    ConductionModel, HeatBalance, STEFAN_BOLTZMANN, SteadyConduction, SteadyTemperature, ThermalError,
    ThermalLoads, Value,
};
use validation::meshes::{
    Degree, add_outer_faces, add_part, block, distorted_grid, grid, hollow_sphere, layered,
};
use validation::quadrature::l2_error_by_region;
use validation::ties::{Vector, cross, cuboid, dot, join, length, moved, part, unit, without};

/// Limit for heat flows and emissive powers in closed forms with shadows: that of the tests of view factors.
///
/// Between similar polyhedra, the inner one sees only the outer one, without shadows, so that both factors between them are accurate. Only the view of the outer surface to itself past the inner one
/// is approximate, on coarse meshes with a narrow gap by up to 8e-3. This just divides radiation among facets that all emit the same, as long as the sums of a closed enclosure are corrected.
const FACTORS: f64 = 1e-3;
/// The same without shadows, where the view factors are integrated without approximation of the geometry.
const OPEN_VIEW: f64 = 1e-4;
/// Required agreement with the closed form of true spheres.
const SPHERES: f64 = 5e-3;
/// Error of exactly representable solutions: precision of the direct solver with margin.
const SOLVER_PRECISION: f64 = 1e-10;
/// Largest imbalance of the heat flows of the whole problem relative to the total inflow.
const BALANCE: f64 = 1e-9;
/// Largest sum of the heat that the surfaces of a closed enclosure receive, relative to the exchanged heat.
const CLOSED: f64 = 1e-10;

/// Width in m of the slits between parts that would otherwise touch, because nodes of separate parts must not coincide. A wall of 1 m sends less than 1e-5 through them.
const SLIT: f64 = 1e-6;

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];

fn named<'a, T>(pairs: impl IntoIterator<Item = (&'a str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

fn names<'a>(names: impl IntoIterator<Item = &'a str>) -> BTreeSet<String> {
    names.into_iter().map(str::to_owned).collect()
}

fn uniform<'a>(pairs: impl IntoIterator<Item = (&'a str, f64)>) -> BTreeMap<String, Value<'static>> {
    named(pairs.into_iter().map(|(name, value)| (name, Value::Uniform(value))))
}

fn mesh(data: MeshData) -> Mesh {
    Mesh::new(data).expect("valid mesh")
}

fn short(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.1e}")).collect::<Vec<_>>().join(", ")
}

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |a: f64, b| if b.is_nan() { b } else { a.max(b.abs()) })
}

/// Emissive power `σ T⁴` in W/m² of a black surface.
fn emission(t: f64) -> f64 {
    STEFAN_BOLTZMANN * t.powi(4)
}

/// Temperature in K of a black surface that emits `e` in W/m².
fn temperature(e: f64) -> f64 {
    (e / STEFAN_BOLTZMANN).sqrt().sqrt()
}

/// Root of a function that increases from a negative value at `low` to a positive one at `high`.
fn root(mut low: f64, mut high: f64, f: impl Fn(f64) -> f64) -> f64 {
    for _ in 0..200 {
        let middle = low.midpoint(high);
        if f(middle) < 0.0 { low = middle } else { high = middle }
    }
    low.midpoint(high)
}

/// Model with one conductivity in W/(m K) for all regions.
fn model<'a>(
    mesh: &Mesh,
    conductivity: f64,
    prescribed: impl IntoIterator<Item = &'a str>,
    enclosures: impl IntoIterator<Item = (&'a str, Enclosure)>,
) -> ConductionModel {
    let k = Conductivity::isotropic(conductivity).expect("positive");
    ConductionModel {
        conductivities: mesh.regions().iter().map(|region| (region.name().to_owned(), k.clone())).collect(),
        prescribed: names(prescribed),
        enclosures: named(enclosures),
        ..Default::default()
    }
}

/// Sum in W/K of the conductances `k V |∇N|²` of all elements, with the gradients of the corners, `|∇N_i| = A_i / (3 V)` for the area `A_i` of the opposite side. Times the temperature and the precision of the numbers, this is how much heat can
/// get lost by rounding, which matters for weak radiation between good conductors.
fn conductances(mesh: &Mesh, model: &ConductionModel) -> f64 {
    let of_element = |e: usize| {
        let region = mesh.regions()[mesh.element_regions()[e]].name();
        let k = model.conductivities[region].tensor(300.0).expect("constant")[0][0];
        let x: [Vector; 4] = std::array::from_fn(|c| mesh.nodes()[mesh.elements().nodes(e)[c]]);
        let edge = |a: usize, b: usize| std::array::from_fn(|d| x[b][d] - x[a][d]);
        let sides = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
        // Twice the areas, and six times the volume.
        let areas = sides.map(|[a, b, c]| length(cross(edge(a, b), edge(a, c))));
        let volume = dot(cross(edge(0, 1), edge(0, 2)), edge(0, 3)).abs();
        k * areas.iter().map(|a| a * a).sum::<f64>() / (6.0 * volume)
    };
    (0..mesh.elements().len()).map(of_element).sum()
}

/// Solves a problem and checks what holds in every one: all heat that enters also leaves, and what the surfaces of a closed enclosure receive adds up to nothing.
#[track_caller]
fn solve(mesh: &Mesh, model: &ConductionModel, loads: &ThermalLoads<'_>, case: &str) -> SteadyTemperature {
    let problem =
        SteadyConduction::new(mesh, model, &SparseCholesky).unwrap_or_else(|error| panic!("{case}: {error}"));
    let found = problem.solve(loads).unwrap_or_else(|error| panic!("{case}: {error}"));
    let (imbalance, inflow) = (found.heat.net_flow(), found.heat.total_inflow());
    let hottest = largest(found.values.iter().copied());
    let limit = BALANCE * inflow + 4.0 * f64::EPSILON * hottest * conductances(mesh, model);
    assert!(imbalance.abs() <= limit, "{case}: {imbalance:e} of {inflow} W remain, limit {limit:e}");
    check_enclosures(model, &found.heat, case);
    found
}

/// Every surface of an enclosure has a heat flow, and those of a closed one add up to zero.
#[track_caller]
fn check_enclosures(model: &ConductionModel, heat: &HeatBalance, case: &str) {
    for (name, enclosure) in &model.enclosures {
        let flows: Vec<_> = enclosure.emissivities.keys().map(|surface| heat.radiation[surface]).collect();
        if !enclosure.is_open {
            let exchanged = 0.5 * flows.iter().map(|q| q.abs()).sum::<f64>();
            let sum: f64 = flows.iter().sum();
            assert!(sum.abs() <= CLOSED * exchanged, "{case}: {name} keeps {sum:e} of {exchanged} W");
        }
    }
}

#[track_caller]
fn check(case: &str, value: f64, expected: f64, limit: f64) {
    let error = value / expected - 1.0;
    println!("{case}: {value:.7e}, expected {expected:.7e}, relative error {error:+.1e}");
    assert!(error.abs() <= limit, "{case}: {value} instead of {expected}, error {error:e}, limit {limit:e}");
}

/// Mean temperature of a surface, after a check that no node differs from it by more than `spread` K.
#[track_caller]
fn level(mesh: &Mesh, values: &[f64], surface: &str, spread: f64) -> f64 {
    let mean = SurfaceView::new(mesh, surface).and_then(|view| view.mean(values)).expect("outer surface");
    let facets = mesh.surface(surface).expect("existing surface").facets();
    let nodes = facets.iter().flat_map(|f| mesh.face_nodes(f.face));
    let found = largest(nodes.map(|n| values[n] - mean));
    assert!(found <= spread, "{surface} varies by {found} K around {mean} K");
    mean
}

/// Largest difference in K from `exact` at the nodes of the region `name`.
fn largest_error(mesh: &Mesh, values: &[f64], name: &str, exact: impl Fn(Vector) -> f64) -> f64 {
    let region = mesh.region(name).expect("existing region");
    let nodes = region.elements().iter().flat_map(|&e| mesh.elements().nodes(e));
    largest(nodes.map(|&n| values[n] - exact(mesh.nodes()[n])))
}

/// Area of the flat triangles between which radiation is exchanged: for quadratic elements, four per face.
fn flat_area(mesh: &Mesh, surface: &str) -> f64 {
    let area = |t: [usize; 3]| {
        let [a, b, c] = t.map(|n| mesh.nodes()[n]);
        let edge = |p: Vector| std::array::from_fn(|d| p[d] - a[d]);
        0.5 * length(cross(edge(b), edge(c)))
    };
    let facets = mesh.surface(surface).expect("existing surface").facets();
    let of_face = facets.iter().map(|facet| match *mesh.face_nodes(facet.face).collect::<Vec<_>>() {
        [a, b, c] => area([a, b, c]),
        [a, b, c, ab, bc, ac] => [[a, ab, ac], [ab, b, bc], [ac, bc, c], [ab, bc, ac]].map(area).iter().sum(),
        _ => unreachable!("triangles have three or six nodes"),
    });
    of_face.sum()
}

/// Moves the nodes in the middle of edges onto the straight lines between the corners.
fn straighten(data: &mut MeshData) {
    let Elements::Tet10(elements) = &data.elements else { return };
    for nodes in elements {
        for (edge, &middle) in [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]].iter().zip(&nodes[4..]) {
            let [a, b] = edge.map(|c: usize| data.nodes[nodes[c]]);
            data.nodes[middle] = std::array::from_fn(|d| a[d].midpoint(b[d]));
        }
    }
}

/// Concentric hollow bodies `s0`, `s1`, ... from the inside to the outside, each between two radii, from octahedra whose triangles are divided `level` times into four.
/// The surface of `s0` at its smaller radius is `s0_bottom`, and the one at its larger radius `s0_top`. Without
/// a division, the edges are straight, also those of quadratic elements. All nodes are `scale` times as far from the centre as the radii say.
fn shells(degree: Degree, radii: &[[f64; 2]], level: usize, scale: f64) -> Mesh {
    mesh(join(radii.iter().enumerate().map(|(i, &radii)| {
        let mut shell = moved(hollow_sphere(degree, radii, level), |x| x.map(|v| scale * v));
        if level == 0 {
            straighten(&mut shell);
        }
        part(shell, &format!("s{i}"))
    })))
}

/// Resistance `(E₁ - E₂) / Q` in 1/m² of the gap between two similar closed surfaces with the areas and emissivities `inner` and `outer`.
fn gap(inner: [f64; 2], outer: [f64; 2]) -> f64 {
    let ([a1, e1], [a2, e2]) = (inner, outer);
    (1.0 / e1 + a1 / a2 * (1.0 / e2 - 1.0)) / a1
}

/// Area of the octahedron whose corners have the distance `r` from the centre: eight triangles with sides of `√2 r`.
fn octahedron(r: f64) -> f64 {
    4.0 * 3.0_f64.sqrt() * r * r
}

/// Octahedral shells around each other, each facet with its counterpart being a pair of parallel plates. At their edges, they are closed by the next pair, which has the same temperatures
/// and radiates in the same way, so nothing disturbs the closed form. Real plates would need side walls. No diffuse side wall is exact: what it reflects or emits reaches
/// the plates unevenly.
///
/// The distance of the plates is 1/250 or 1/2500 of their edges, and the heat comes through both. In a shell between the radii `a` and `b`, a temperature that is uniform on both sides is linear across
/// each octant, over the distance `(b - a) / √3`. With the volume `4/3 (b³ - a³)` of the shell, this conducts
///
/// ```text
/// C = k V / d² = 4 k (a² + a b + b²) / (b - a) .
/// ```
///
/// Along the edges, where two octants meet, the field is not exactly linear. That changes `C` by less than the thickness divided by the size, 1e-2 here, and the
/// heat by 5e-5 in a separate calculation. The conductivity makes each shell about as resistive as the gap.
#[test]
fn close_plates_with_conduction() {
    const EMISSIVITIES: [[f64; 2]; 6] =
        [[1.0, 1.0], [0.5, 0.5], [0.05, 0.05], [1.0, 0.05], [0.05, 1.0], [0.5, 0.05]];
    const HOT: f64 = 700.0;
    const COLD: f64 = 300.0;
    for degree in DEGREES {
        for (distance, emissivities) in
            [1e-2, 1e-3].into_iter().flat_map(|g| EMISSIVITIES.map(|pair| (g, pair)))
        {
            let case = format!("{degree:?}, gap {distance}, ε = {emissivities:?}");
            let [e1, e2] = emissivities;
            let [a, b, c, d] = [0.99, 1.0, 1.0 + distance, 1.01 + distance];
            let mesh = shells(degree, &[[a, b], [c, d]], 0, 1.0);
            // 4 σ T³ / (1/ε₁ + 1/ε₂ - 1) at 560 K, times the thickness between the faces.
            let k = 40.0 / (1.0 / e1 + 1.0 / e2 - 1.0) * 0.01 / 3.0_f64.sqrt();
            let model = model(
                &mesh,
                k,
                ["s0_bottom", "s1_top"],
                [("gap", Enclosure::closed([("s0_top", e1), ("s1_bottom", e2)]))],
            );
            let loads = ThermalLoads {
                temperatures: uniform([("s0_bottom", HOT), ("s1_top", COLD)]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads, &case);
            let conducts = |a: f64, b: f64| 4.0 * k * (a * a + a * b + b * b) / (b - a);
            let resistance = gap([octahedron(b), e1], [octahedron(c), e2]);
            let ends = |q: f64| [HOT - q / conducts(a, b), COLD + q / conducts(c, d)];
            let heat = root(0.0, (HOT - COLD) * conducts(a, b), |q| {
                let [inner, outer] = ends(q);
                q * resistance - (emission(inner) - emission(outer))
            });
            let [inner, outer] = ends(heat);
            check(&case, found.heat.radiation["s1_bottom"], heat, FACTORS);
            check(&case, found.heat.prescribed["s0_bottom"], heat, FACTORS);
            // An error of 1e-3 of the heat changes the temperature across a shell by as much. Near the edges the temperature may differ by the thickness divided by the size.
            let limit = 2.0 * FACTORS * (HOT - COLD);
            for (surface, expected) in [("s0_top", inner), ("s1_bottom", outer)] {
                let t = level(&mesh, &found.values, surface, 1e-2 * (HOT - COLD));
                println!("{case}: {surface} {t:.3} K, expected {expected:.3} K");
                assert!((t - expected).abs() <= limit, "{case}: {surface} {t} instead of {expected} K");
            }
        }
    }
}

/// Plate of 1 m x 1 m x 0.1 m under a black, isothermal lid that leaves a gap of 1/100 or 1/1000 of its size. From everywhere on the plate one sees only the lid, so the heat through the
/// plate is uniform, `q = ε (E - E_lid) = k (T_0 - T) / L`, and the temperature linear. Every mesh gives this exactly. A wrong area or a radiosity of a neighbour face in place of the own would bend the field.
#[test]
fn plate_under_a_black_lid() {
    const HOT: f64 = 800.0;
    const LID: f64 = 300.0;
    const K: f64 = 2.0;
    const THICKNESS: f64 = 0.1;
    for (degree, height, cells) in
        [(Degree::Linear, 0.01, 1), (Degree::Linear, 0.001, 3), (Degree::Quadratic, 0.01, 2)]
    {
        let plate =
            cuboid(degree, "plate", [0.0, 0.0, -THICKNESS - SLIT], [1.0, 1.0, -SLIT], [cells, cells, 2]);
        let side = [-0.1, 0.0, 0.5, 1.0, 1.1];
        let inside = |v: f64| (0.0..=1.0).contains(&v);
        let mut lid = without(&grid(degree, [&side, &side, &[0.0, height, height + 0.1]]), |x| {
            inside(x[0]) && inside(x[1]) && x[2] < height
        });
        add_outer_faces(&mut lid, "inside", |x| inside(x[0]) && inside(x[1]) && x[2] <= height);
        let mesh = mesh(join([plate, part(lid, "lid")]));
        for emissivity in [1.0, 0.5, 0.05] {
            let case = format!("{degree:?}, height {height}, ε = {emissivity}");
            let gap = Enclosure::closed([("plate_z1", emissivity), ("lid_inside", 1.0)]);
            let model = model(&mesh, K, ["plate_z0", "lid_inside"], [("gap", gap)]);
            let loads = ThermalLoads {
                temperatures: uniform([("plate_z0", HOT), ("lid_inside", LID)]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads, &case);
            let through = |t: f64| K * (HOT - t) / THICKNESS;
            let end = root(LID, HOT, |t| emissivity * (emission(t) - emission(LID)) - through(t));
            check(&case, found.heat.radiation["lid_inside"], through(end), OPEN_VIEW);
            let error = largest_error(&mesh, &found.values, "plate", |x| {
                HOT + (end - HOT) * ((x[2] + SLIT) / THICKNESS + 1.0)
            });
            println!("{case}: top {end:.2} K, field {error:.1e} K");
            assert!(error <= OPEN_VIEW * (HOT - end), "{case}: {error} K");
        }
    }
}

/// Black plates of 1 m x 1 m with an open gap of 1/100 of their size. Without reflection, each one loses `E₁ - F E₂ - (1 - F) E_s`. The view factor `F` is that of two equal, opposite
/// rectangles (configuration C-11 of Howell's catalogue), for squares at the distance `h = 1/x`:
///
/// ```text
/// F = 2/(π x²) (ln((1 + x²) / √(1 + 2 x²)) + 2 x √(1 + x²) atan(x / √(1 + x²)) - 2 x atan(x)) .
/// ```
///
/// The losses through the edges detect surroundings that are missing, belong to the wrong faces or count twice: with `F = 1`, the upper plate would receive 1.7 % more.
#[test]
fn open_gap_between_black_plates() {
    let x = 100.0_f64;
    let diagonal = (1.0 + x * x).sqrt();
    let share = 2.0 / (PI * x * x)
        * ((diagonal * diagonal / (1.0 + 2.0 * x * x).sqrt()).ln()
            + 2.0 * x * diagonal * (x / diagonal).atan()
            - 2.0 * x * x.atan());
    assert!((share - 0.980_416_60).abs() < 1e-8, "{share}");
    for degree in DEGREES {
        let lower = cuboid(degree, "lower", [0.0, 0.0, -0.1], [1.0, 1.0, 0.0], [2, 2, 1]);
        let upper = cuboid(degree, "upper", [0.0, 0.0, 1.0 / x], [1.0, 1.0, 1.0 / x + 0.1], [3, 3, 1]);
        let mesh = mesh(join([lower, upper]));
        let gap = Enclosure::open([("lower_z1", 1.0), ("upper_z0", 1.0)]);
        let model = model(&mesh, 1.0, ["lower_z1", "upper_z0"], [("gap", gap)]);
        for [lower, upper, outside] in [[600.0, 300.0, 400.0], [300.0, 300.0, 900.0], [500.0, 800.0, 4.0]] {
            let case = format!("{degree:?}, {lower}, {upper}, {outside} K");
            let loads = ThermalLoads {
                temperatures: uniform([("lower_z1", lower), ("upper_z0", upper)]),
                surroundings: uniform([("gap", outside)]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads, &case);
            let receives = |own: f64, other: f64| {
                share * emission(other) + (1.0 - share) * emission(outside) - emission(own)
            };
            let scale = emission(lower.max(upper).max(outside));
            for (surface, expected) in
                [("lower_z1", receives(lower, upper)), ("upper_z0", receives(upper, lower))]
            {
                let value = found.heat.radiation[surface];
                println!("{case}: {surface} {value:.3} W, expected {expected:.3} W");
                assert!((value - expected).abs() <= OPEN_VIEW * scale, "{case}: {surface} {value} W");
            }
        }
    }
}

/// Heat between concentric spheres of 0.1 m and 0.12 m at given temperatures.
///
/// A polyhedron with corners on the sphere has a smaller area: an octahedron divided 2, 3 and 4 times lacks 4.9 %, 1.26 % and 0.32 %. The heat is smaller by the same share, so flat facets alone use up
/// the limit of 0.5 % until the fourth division. The four flat parts of a quadratic face lie where the linear faces of the next division do. Moved outwards until they have
/// the area of the spheres, the facets give the closed form already on coarse meshes. What then remains comes from the outer facets, which do not all see the same share of the inner body.
#[test]
fn concentric_spheres() {
    const RADII: [f64; 2] = [0.1, 0.12];
    const TEMPERATURES: [f64; 2] = [500.0, 300.0];
    let areas = RADII.map(|r| 4.0 * PI * r * r);
    for (degree, level, emissivities) in [
        (Degree::Linear, 1, [0.8, 0.3]),
        (Degree::Linear, 2, [0.05, 0.9]),
        (Degree::Linear, 2, [0.9, 0.05]),
        (Degree::Quadratic, 1, [0.8, 0.3]),
    ] {
        let case = format!("{degree:?}, level {level}, ε = {emissivities:?}");
        let radii = [[0.09, RADII[0]], [RADII[1], 0.13]];
        let on_sphere = shells(degree, &radii, level, 1.0);
        let scale = (areas[0] / flat_area(&on_sphere, "s0_top")).sqrt();
        let mesh = shells(degree, &radii, level, scale);
        let heat = spheres(&mesh, emissivities, TEMPERATURES, &case);
        let [inner, outer] = [0, 1].map(|i| [areas[i], emissivities[i]]);
        let expected = (emission(TEMPERATURES[0]) - emission(TEMPERATURES[1])) / gap(inner, outer);
        check(&case, heat, expected, FACTORS);
    }
}

/// Heat in W from the surface of `s0` to that of `s1`.
fn spheres(mesh: &Mesh, emissivities: [f64; 2], [inner, outer]: [f64; 2], case: &str) -> f64 {
    let [e1, e2] = emissivities;
    let gap = Enclosure::closed([("s0_top", e1), ("s1_bottom", e2)]);
    let model = model(mesh, 20.0, ["s0_top", "s1_bottom"], [("gap", gap)]);
    let loads = ThermalLoads {
        temperatures: uniform([("s0_top", inner), ("s1_bottom", outer)]),
        ..Default::default()
    };
    solve(mesh, &model, &loads, case).heat.radiation["s1_bottom"]
}

/// Two spherical shells with a gap, all nodes on the spheres. Conduction `1/(4 π k) (1/a - 1/b)` and radiation act in series:
///
/// ```text
/// T_1 = T_a - Q/(4 π k₀) (1/a - 1/r₁) ,   T_2 = T_b + Q/(4 π k₁) (1/r₂ - 1/b) ,   E_1 - E_2 = Q R .
/// ```
///
/// Each of the three has about a third of the temperature difference. The radiating facets lack the part `lacking` of the area, of which about a quarter shows in the heat.
fn check_shells_with_conduction(level: usize, lacking: f64) {
    const ENDS: [f64; 2] = [900.0, 300.0];
    const RADII: [[f64; 2]; 2] = [[0.08, 0.1], [0.12, 0.15]];
    const EMISSIVITIES: [f64; 2] = [0.8, 0.5];
    const CONDUCTIVITIES: [f64; 2] = [0.5, 0.35];
    let mesh = shells(Degree::Quadratic, &RADII, level, 1.0);
    let found = 1.0 - flat_area(&mesh, "s0_top") / (4.0 * PI * RADII[0][1].powi(2));
    assert!((found - lacking).abs() < 1e-5, "{found}");
    let room = Enclosure::closed([("s0_top", EMISSIVITIES[0]), ("s1_bottom", EMISSIVITIES[1])]);
    let mut model = model(&mesh, 1.0, ["s0_bottom", "s1_top"], [("gap", room)]);
    for (region, k) in ["s0", "s1"].into_iter().zip(CONDUCTIVITIES) {
        model.conductivities.insert(region.into(), Conductivity::isotropic(k).expect("positive"));
    }
    let loads = ThermalLoads {
        temperatures: uniform([("s0_bottom", ENDS[0]), ("s1_top", ENDS[1])]),
        ..Default::default()
    };
    let found = solve(&mesh, &model, &loads, "shells");
    let conduction: [f64; 2] = std::array::from_fn(|i| {
        let [a, b] = RADII[i];
        (1.0 / a - 1.0 / b) / (4.0 * PI * CONDUCTIVITIES[i])
    });
    let area = |r: f64| 4.0 * PI * r * r;
    let radiation = gap([area(RADII[0][1]), EMISSIVITIES[0]], [area(RADII[1][0]), EMISSIVITIES[1]]);
    let faces = |q: f64| [ENDS[0] - q * conduction[0], ENDS[1] + q * conduction[1]];
    let heat = root(0.0, (ENDS[0] - ENDS[1]) / conduction[0], |q| {
        let [inner, outer] = faces(q);
        q * radiation - (emission(inner) - emission(outer))
    });
    let [inner, outer] = faces(heat);
    println!("faces at {inner:.1} and {outer:.1} K");
    for drop in [ENDS[0] - inner, inner - outer, outer - ENDS[1]] {
        assert!(drop > 0.2 * (ENDS[0] - ENDS[1]), "each resistance matters");
    }
    check("shells, heat", found.heat.prescribed["s0_bottom"], heat, SPHERES);
    for (surface, expected) in [("s0_top", inner), ("s1_bottom", outer)] {
        let limit = SPHERES * (ENDS[0] - ENDS[1]);
        // The field follows the facets, whose corners are further out than their middle by about the part of the area that is lacking, 1 % at most.
        let t = self::level(&mesh, &found.values, surface, 1e-2 * (ENDS[0] - ENDS[1]));
        assert!((t - expected).abs() <= limit, "{surface}: {t} instead of {expected} K");
    }
}

#[test]
fn concentric_shells_with_conduction() {
    check_shells_with_conduction(2, 0.012_59);
}

#[test]
#[ignore = "slow: view factors with shadows between 4096 flat triangles"]
fn concentric_shells_with_conduction_on_a_finer_mesh() {
    check_shells_with_conduction(3, 0.003_17);
}

/// One and two shields between a hot and a cold body, which only radiation holds. In series, `Q = (E_1 - E_n) / Σ R`, and the emissive power of each shield is that of the body minus `Q` times the
/// resistances before it. Both sides of a shield have different emissivities, so that it detects a mix-up of them. Conduction across a shield is negligible.
///
/// Shields make the exchange hard to iterate: with ε = 0.02, they absorb only 2 % of what arrives.
#[test]
fn radiation_shields() {
    let cases: [(Degree, usize, &[[f64; 2]], f64); 5] = [
        (Degree::Linear, 0, &[[0.05, 0.05]], FACTORS),
        (Degree::Linear, 0, &[[0.02, 0.8], [0.03, 0.02]], FACTORS),
        (Degree::Quadratic, 0, &[[0.02, 0.8], [0.03, 0.02]], FACTORS),
        (Degree::Linear, 2, &[[0.1, 0.03]], SPHERES),
        (Degree::Quadratic, 1, &[[0.1, 0.03], [0.02, 0.05]], SPHERES),
    ];
    for (degree, division, shields, limit) in cases {
        for [hot, cold] in [[1500.0, 4.0], [80.0, 300.0], [300.0, 299.0]] {
            let case = format!("{degree:?}, level {division}, shields {shields:?}, {hot} to {cold} K");
            let count = shields.len();
            // The bodies at both ends have ε = 0.9 and 0.7.
            let emissivities: Vec<[f64; 2]> =
                std::iter::once([1.0, 0.9]).chain(shields.iter().copied()).chain([[0.7, 1.0]]).collect();
            let radii: Vec<[f64; 2]> =
                (0..count + 2).map(|i| 0.1 + 0.02 * i as f64).map(|r| [r, r + 5e-4]).collect();
            let area = |r: f64| if division == 0 { octahedron(r) } else { 4.0 * PI * r * r };
            let scale = if division == 0 {
                1.0
            } else {
                let on_sphere = shells(degree, &radii[..1], division, 1.0);
                (area(radii[0][1]) / flat_area(&on_sphere, "s0_top")).sqrt()
            };
            let mesh = shells(degree, &radii, division, scale);
            let sides: Vec<_> =
                (0..=count).map(|i| [format!("s{i}_top"), format!("s{}_bottom", i + 1)]).collect();
            let rooms: Vec<_> = (0..=count).map(|i| format!("gap {i}")).collect();
            let enclosures = (0..=count).map(|i| {
                let [inner, outer] = sides[i].each_ref().map(String::as_str);
                let pair = [(inner, emissivities[i][1]), (outer, emissivities[i + 1][0])];
                (rooms[i].as_str(), Enclosure::closed(pair))
            });
            let ends = ["s0_bottom".to_owned(), format!("s{}_top", count + 1)];
            let model = model(&mesh, 200.0, ends.each_ref().map(String::as_str), enclosures);
            let loads = ThermalLoads {
                temperatures: uniform([(ends[0].as_str(), hot), (ends[1].as_str(), cold)]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads, &case);
            let resistances: Vec<_> = (0..=count)
                .map(|i| {
                    gap(
                        [area(radii[i][1]), emissivities[i][1]],
                        [area(radii[i + 1][0]), emissivities[i + 1][0]],
                    )
                })
                .collect();
            let difference = emission(hot) - emission(cold);
            let heat = difference / resistances.iter().sum::<f64>();
            check(&case, found.heat.prescribed["s0_bottom"], heat, limit);
            for i in 0..=count {
                check(&format!("{case}, gap {i}"), found.heat.radiation[&sides[i][1]], heat, limit);
            }
            for i in 1..=count {
                let expected = emission(hot) - heat * resistances[..i].iter().sum::<f64>();
                let t = level(&mesh, &found.values, &format!("s{i}_top"), limit * hot.max(cold));
                println!("{case}: shield {i} at {t:.4} K, expected {:.4} K", temperature(expected));
                let error = (emission(t) - expected).abs();
                assert!(error <= limit * difference.abs(), "{case}: shield {i} at {t} K");
            }
        }
    }
}

const TETRAHEDRON: [Vector; 4] = [[0.1, 0.1, 0.1], [0.1, -0.1, -0.1], [-0.1, 0.1, -0.1], [-0.1, -0.1, 0.1]];
/// Area in m² of a side of the [`tetrahedron`]: an equilateral triangle with edges of `0.2 √2`.
const SIDE: f64 = 0.02 * 1.732_050_807_568_877_2;
const WALL: f64 = 0.01;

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
        part(layered(degree, &[[0, 1, 2]], &levels), &format!("p{i}"))
    })))
}

/// Closed space with a hot side, a cold one and two insulated ones, which emit all that they absorb. By symmetry each side sees each other one with the factor 1/3. In the network, the hot and the
/// cold side are connected directly by `A/3` and through both insulated ones by another `A/3`:
///
/// ```text
/// J_1 - J_2 = 3/2 q ,   J_1 = E_1 - (1/ε₁ - 1) q ,   J_2 = E_2 + (1/ε₂ - 1) q ,   E_3 = E_4 = (J_1 + J_2) / 2 .
/// ```
///
/// The temperature of insulated sides does not depend on their emissivity. All of this holds exactly on each of the four triangles, and so does the linear temperature across the plates. Without the heat through
/// the insulated sides, `q` would be up to a half smaller.
#[test]
fn insulated_walls_pass_on_the_heat() {
    const K: f64 = 0.3;
    for degree in DEGREES {
        let mesh = tetrahedron(degree);
        for (e1, e2, [hot, cold]) in
            [(1.0, 1.0, [1200.0, 300.0]), (0.5, 0.8, [1500.0, 4.0]), (0.05, 0.3, [400.0, 300.0])]
        {
            let case = format!("{degree:?}, ε = {e1} and {e2}, {hot} to {cold} K");
            let room = Enclosure::closed([
                ("p0_bottom", e1),
                ("p1_bottom", e2),
                ("p2_bottom", 0.05),
                ("p3_bottom", 0.9),
            ]);
            let model = model(&mesh, K, ["p0_top", "p1_top"], [("room", room)]);
            let loads = ThermalLoads {
                temperatures: uniform([("p0_top", hot), ("p1_top", cold)]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads, &case);
            let faces = |q: f64| [hot - q * WALL / K, cold + q * WALL / K];
            let radiosities = |q: f64| {
                let [t1, t2] = faces(q);
                [emission(t1) - (1.0 / e1 - 1.0) * q, emission(t2) + (1.0 / e2 - 1.0) * q]
            };
            let q = root(0.0, (hot - cold) * K / WALL, |q| {
                let [j1, j2] = radiosities(q);
                1.5 * q - (j1 - j2)
            });
            let [t1, t2] = faces(q);
            let insulated = temperature(0.5 * radiosities(q).iter().sum::<f64>());
            check(&case, found.heat.radiation["p1_bottom"], q * SIDE, OPEN_VIEW);
            check(&case, -found.heat.radiation["p0_bottom"], q * SIDE, OPEN_VIEW);
            for (plate, top, bottom) in
                [(0, hot, t1), (1, cold, t2), (2, insulated, insulated), (3, insulated, insulated)]
            {
                let outwards = unit(TETRAHEDRON[plate]).map(|v| -v);
                let side = 0.1 / 3.0_f64.sqrt();
                let error = largest_error(&mesh, &found.values, &format!("p{plate}"), |x| {
                    bottom + (top - bottom) * (dot(x, outwards) - side - SLIT) / WALL
                });
                println!("{case}: plate {plate} {bottom:.3} K inside, error {error:.1e} K");
                assert!(error <= OPEN_VIEW * (hot - cold), "{case}: plate {plate} {error} K");
            }
        }
    }
}

/// The same space, heated through one plate with a heat flux from 1 mW/m² to 1 MW/m² while another one is held at 4 K or 300 K. Three of the four parts are held by radiation alone, and the hottest one
/// has between 4 K and 3400 K, which nothing in the input tells. `E_1 = E_2 + q (1/ε₁ + 1/ε₂ - 1/2)`.
#[test]
fn heat_of_any_strength() {
    const K: f64 = 5.0;
    const EMISSIVITIES: [f64; 4] = [0.2, 0.6, 0.05, 0.9];
    let mut steps = 0;
    for degree in DEGREES {
        let mesh = tetrahedron(degree);
        let sides = ["p0_bottom", "p1_bottom", "p2_bottom", "p3_bottom"];
        let room = Enclosure::closed(sides.into_iter().zip(EMISSIVITIES));
        let model = model(&mesh, K, ["p1_bottom"], [("room", room)]);
        let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        for (q, cold) in [1e-3, 1.0, 1e3, 1e6].into_iter().flat_map(|q| [(q, 4.0), (q, 300.0)]) {
            let case = format!("{degree:?}, {q} W/m², {cold} K");
            let loads = ThermalLoads {
                temperatures: uniform([("p1_bottom", cold)]),
                fluxes: uniform([("p0_top", q)]),
                ..Default::default()
            };
            let found = problem.solve(&loads).unwrap_or_else(|error| panic!("{case}: {error}"));
            let [e1, e2, ..] = EMISSIVITIES;
            let hottest = temperature(emission(cold) + q * (1.0 / e1 + 1.0 / e2 - 0.5));
            let insulated = temperature(emission(cold) + q * (1.0 / e2 - 1.0 + 0.75));
            println!("{case}: {hottest:.3} K and {insulated:.3} K, {} steps", found.corrections.len());
            for (plate, t) in [("p0", hottest), ("p2", insulated), ("p3", insulated)] {
                let film = 4.0 * emission(t) / t;
                // Conduction sees only differences of temperatures. Its rounding errors change the level, which only radiation with an emissivity of at least 0.05 holds.
                let hidden = 16.0 * f64::EPSILON * t * (K / WALL) / (0.05 * film);
                let limit = OPEN_VIEW * (emission(t) - emission(cold)) / film + hidden;
                let error = (level(&mesh, &found.values, &format!("{plate}_bottom"), limit) - t).abs();
                assert!(error <= limit, "{case}: {plate} {error:e} K from {t} K, limit {limit:e} K");
            }
            steps = steps.max(found.corrections.len());
        }
    }
    println!("at most {steps} steps");
}

/// Surfaces of the [`room`] that face its inside, in the order of the walls at x = 0, x = 1, y = 0 and so on. Each wall is a region of its own, from `x0` to `z1`.
const WALLS: [&str; 6] = ["x0_x1", "x1_x0", "y0_y1", "y1_y0", "z0_z1", "z1_z0"];
/// Surfaces of the separate box in the [`room_with_a_box`].
const BOX: [&str; 6] = ["box_x0", "box_x1", "box_y0", "box_y1", "box_z0", "box_z1"];

/// Room of 1 m x 1 m x 1 m between six separate plates of 0.2 m that meet, up to a [`SLIT`], only at the edges of the room, with `cells` along each edge. So each wall can have its own temperature.
fn room(degree: Degree, cells: usize) -> MeshData {
    join((0..6).map(|wall| {
        let (axis, is_far) = (wall / 2, wall % 2 == 1);
        let (mut low, mut high, mut number) = ([0.0; 3], [1.0; 3], [cells; 3]);
        (low[axis], high[axis]) = if is_far { (1.0 + SLIT, 1.2) } else { (-0.2, -SLIT) };
        number[axis] = 1;
        cuboid(degree, &WALLS[wall][..2], low, high, number)
    }))
}

/// The [`room`] with a box of 0.3 m x 0.4 m x 0.5 m that floats in it, nearer to some walls.
fn room_with_a_box(degree: Degree, cells: [usize; 2]) -> Mesh {
    let inner = cuboid(degree, "box", [0.2, 0.3, 0.1], [0.5, 0.7, 0.6], [cells[1]; 3]);
    mesh(join([room(degree, cells[0]), inner]))
}

/// At one temperature everywhere, no heat flows, whatever the shape and the emissivities. This needs sums of view factors, including the share to the surroundings, that are
/// exact up to rounding, or an exchange in terms of differences. An error of 1e-4 in the sums would show as 1e-4 of the heat emitted.
///
/// Rounding in the radiosity is a few units of `ε_m σ T⁴`, and the heat changes a part that only radiation holds by this divided by `4 ε σ T³`. With emissivities down to 0.02 and the conductance of the parts up
/// to 1000 times that of radiation, the limits leave a factor of about 10.
#[test]
fn equal_temperatures_exchange_nothing() {
    const LEVEL: f64 = 350.0;
    const ROUNDING: f64 = 1e-11;
    let emissivities = [1.0, 0.05, 0.5, 0.9, 0.02, 0.3];
    let of = |surfaces: &[&'static str], shift: usize| -> Vec<(&'static str, f64)> {
        surfaces.iter().enumerate().map(|(i, &s)| (s, emissivities[(i + shift) % 6])).collect()
    };
    for degree in DEGREES {
        let in_room = [of(&WALLS, 0), of(&BOX, 2)].concat();
        let in_shells = of(&["s0_top", "s1_bottom"], 3);
        let around = of(&["s1_top", "s2_bottom"], 1);
        let (boxed, curved) =
            (room_with_a_box(degree, [2, 1]), shells(degree, &[[0.8, 1.0], [1.2, 1.3], [1.4, 1.6]], 1, 1.0));
        let plates = mesh(join([
            cuboid(degree, "lower", [0.0, 0.0, -0.2], [1.0, 1.0, 0.0], [2, 2, 1]),
            cuboid(degree, "upper", [0.3, 0.1, 0.1], [1.4, 0.9, 0.3], [2, 3, 1]),
        ]));
        let cases = [
            ("room", &boxed, vec![("room", Enclosure::closed(in_room.clone()))], vec!["x0_x0"]),
            (
                "shells",
                &curved,
                vec![("gap", Enclosure::closed(in_shells)), ("outer gap", Enclosure::closed(around))],
                vec!["s0_bottom"],
            ),
            // The wall that is left out is an opening. The surroundings hold all other parts.
            ("open room", &boxed, vec![("room", Enclosure::open(in_room[1..].to_vec()))], vec!["x0_x0"]),
            (
                "open plates",
                &plates,
                vec![("gap", Enclosure::open([("lower_z1", 0.05), ("upper_z0", 0.6)]))],
                vec![],
            ),
        ];
        for (name, mesh, enclosures, prescribed) in cases {
            let case = format!("{degree:?}, {name}");
            let open = enclosures.iter().filter(|(_, e)| e.is_open).map(|&(name, _)| (name, LEVEL));
            let loads = ThermalLoads {
                temperatures: uniform(prescribed.iter().map(|&name| (name, LEVEL))),
                surroundings: uniform(open),
                ..Default::default()
            };
            let model = model(mesh, 2.0, prescribed, enclosures);
            let problem = SteadyConduction::new(mesh, &model, &SparseCholesky).expect("valid model");
            let found = problem.solve(&loads).unwrap_or_else(|error| panic!("{case}: {error}"));
            let error = largest(found.values.iter().map(|t| t / LEVEL - 1.0));
            let heat = largest(found.heat.radiation.iter().map(|(surface, q)| {
                let area = mesh.area(mesh.surface(surface).expect("existing surface"));
                q / (area * emission(LEVEL))
            }));
            println!("{case}: temperature {error:.1e}, heat {heat:.1e} of the emission");
            assert!(error <= ROUNDING && heat <= ROUNDING, "{case}: {error:e} {heat:e}");
        }
    }
}

/// View factors between the walls of the [`room_with_a_box`], from a separate program: at a point, it subtracts from the exact factor of a wall those of the parts of the box in front of it, and integrates over the other wall with
/// 72 x 72 points. Two such programs agree within 1e-5. Without the box, `x0` would send 0.1998 to `x1` and not 0.1097.
const SHADED: [(usize, usize, f64); 15] = [
    (0, 1, 0.109_737),
    (0, 2, 0.171_545),
    (0, 3, 0.171_545),
    (0, 4, 0.143_989),
    (0, 5, 0.183_166),
    (1, 2, 0.195_936),
    (1, 3, 0.195_936),
    (1, 4, 0.181_918),
    (1, 5, 0.199_142),
    (2, 3, 0.124_926),
    (2, 4, 0.169_160),
    (2, 5, 0.193_625),
    (3, 4, 0.169_160),
    (3, 5, 0.193_625),
    (4, 5, 0.126_576),
];

/// Enclosure of the [`room_with_a_box`], with an emissivity for each wall and the last one for the box.
fn around_a_box(emissivities: [f64; 7]) -> Enclosure {
    let walls = WALLS.into_iter().zip(emissivities);
    Enclosure::closed(walls.chain(BOX.map(|surface| (surface, emissivities[6]))))
}

/// Compares the heat flows in W into the six walls and the box with `expected`. The limit is a part of the emission of the hottest wall, because the flows are differences of such amounts.
#[track_caller]
fn check_room(found: &SteadyTemperature, expected: [f64; 7], hottest: f64, case: &str) {
    let flow = |surface: &str| found.heat.radiation[surface];
    let flows: Vec<_> = WALLS.into_iter().map(flow).chain([BOX.into_iter().map(flow).sum()]).collect();
    let error = largest(flows.iter().zip(expected).map(|(q, e)| q - e)) / emission(hottest);
    println!("{case}: {flows:.1?} W, expected {expected:.1?} W, error {error:.1e}");
    assert!(error <= FACTORS, "{case}: {flows:?} instead of {expected:?} W");
}

/// Black walls and a black box at given temperatures. Nothing is reflected, so each wall of 1 m² receives `Σ F_ij (E_j - E_i)`, where the share that no other wall gets goes to the box. This is exact
/// for every mesh, and wrong by up to 9 % of the largest emission if the box casts no shadow.
#[test]
fn shadow_of_a_box_in_a_black_room() {
    const TEMPERATURES: [f64; 7] = [600.0, 300.0, 400.0, 350.0, 500.0, 320.0, 450.0];
    let e = TEMPERATURES.map(emission);
    let to_walls = |i: usize| -> f64 {
        SHADED.iter().filter(|(a, b, _)| *a == i || *b == i).map(|(.., share)| share).sum()
    };
    let mut expected = [0.0; 7];
    for (i, j, share) in SHADED.into_iter().chain((0..6).map(|i| (i, 6, 1.0 - to_walls(i)))) {
        expected[i] += share * (e[j] - e[i]);
        expected[j] += share * (e[i] - e[j]);
    }
    for (degree, cells) in [(Degree::Linear, [1, 1]), (Degree::Linear, [3, 2]), (Degree::Quadratic, [2, 1])] {
        let case = format!("{degree:?}, {cells:?} cells");
        let mesh = room_with_a_box(degree, cells);
        let model = model(&mesh, 1.0, WALLS.into_iter().chain(BOX), [("room", around_a_box([1.0; 7]))]);
        let of_walls = WALLS.into_iter().zip(TEMPERATURES);
        let loads = ThermalLoads {
            temperatures: uniform(of_walls.chain(BOX.map(|surface| (surface, TEMPERATURES[6])))),
            ..Default::default()
        };
        check_room(&solve(&mesh, &model, &loads, &case), expected, TEMPERATURES[0], &case);
    }
}

/// Grey walls at given temperatures, and a box that only radiation holds. The expected values come from a separate program. It solves for the radiosities of the two triangles on each wall and each side of the box, with
/// view factors that it integrates like those in [`SHADED`]. All rows of its view factors add up to 1 within 5e-5, and 2.5 times as many points along each edge change the heat by less than 0.15 W of 4330 W.
///
/// It takes the box as isothermal. The conductivity of 10 kW/(m K) here leaves differences of about 0.05 K in it.
#[test]
fn box_held_by_a_grey_room() {
    const TEMPERATURES: [f64; 6] = [600.0, 300.0, 400.0, 350.0, 500.0, 320.0];
    const EXPECTED: [f64; 7] = [-4330.02, 612.01, 712.43, 1743.47, -161.53, 1423.61, 0.0];
    const BOX_TEMPERATURE: f64 = 487.917;
    for degree in DEGREES {
        let case = format!("{degree:?}");
        let mesh = room_with_a_box(degree, [1, 1]);
        let room = around_a_box([0.9, 0.3, 0.5, 0.8, 0.2, 0.6, 0.4]);
        let model = model(&mesh, 1e4, WALLS, [("room", room)]);
        let loads =
            ThermalLoads { temperatures: uniform(WALLS.into_iter().zip(TEMPERATURES)), ..Default::default() };
        let found = solve(&mesh, &model, &loads, &case);
        check_room(&found, EXPECTED, TEMPERATURES[0], &case);
        let error = largest_error(&mesh, &found.values, "box", |_| BOX_TEMPERATURE);
        println!("{case}: box within {error:.2} K of {BOX_TEMPERATURE} K");
        // The change of temperature that changes the emission by the same part of that of the hottest wall.
        let limit = FACTORS * emission(TEMPERATURES[0]) / (4.0 * emission(BOX_TEMPERATURE) / BOX_TEMPERATURE);
        assert!(error <= limit, "{case}: box {error} K, limit {limit} K");
    }
}

/// Black plates of 1 m x 1 m at the distance of 1 m with a cube-shaped obstacle of 0.5 m x 0.5 m x 0.1 m in the middle that is not part of the enclosure. What arrives there is lost like through an opening, so each
/// plate receives `F E_other + (1 - F) E_s - E`. `F = 0.092840` is from the program for [`SHADED`]; it is 0.199825 without the obstacle.
#[test]
fn obstacle_outside_the_enclosure() {
    const SHARE: f64 = 0.092_840;
    let [hot, cold, outside] = [700.0, 400.0, 300.0];
    for degree in DEGREES {
        let mesh = mesh(join([
            cuboid(degree, "lower", [0.0, 0.0, -0.1], [1.0, 1.0, 0.0], [2, 2, 1]),
            cuboid(degree, "upper", [0.0, 0.0, 1.0], [1.0, 1.0, 1.1], [3, 3, 1]),
            cuboid(degree, "obstacle", [0.25, 0.25, 0.45], [0.75, 0.75, 0.55], [1, 1, 1]),
        ]));
        let gap = Enclosure::open([("lower_z1", 1.0), ("upper_z0", 1.0)]);
        let model = model(&mesh, 1.0, ["lower_z1", "upper_z0", "obstacle_x0"], [("gap", gap)]);
        let loads = ThermalLoads {
            temperatures: uniform([("lower_z1", hot), ("upper_z0", cold), ("obstacle_x0", 2000.0)]),
            surroundings: uniform([("gap", outside)]),
            ..Default::default()
        };
        let found = solve(&mesh, &model, &loads, &format!("{degree:?}"));
        for (surface, own, other) in [("lower_z1", hot, cold), ("upper_z0", cold, hot)] {
            let expected = SHARE * emission(other) + (1.0 - SHARE) * emission(outside) - emission(own);
            let value = found.heat.radiation[surface];
            println!("{degree:?}, {surface}: {value:.2} W, expected {expected:.2} W");
            assert!((value - expected).abs() <= FACTORS * emission(hot), "{surface}: {value} W");
        }
    }
}

/// Isothermal cavity behind an opening of the area `A_o`, with the area `A` of the wall. If all of the wall sees the same share `A_o / A` of the surroundings, its radiosity is uniform, and the opening emits like a surface with
///
/// ```text
/// ε_a = 1 / (1 + (1/ε - 1) A_o / A) .
/// ```
///
/// This is exact for a part of a sphere, in which every point sees equal areas equally, such as a hemisphere with `A_o / A = 1/2`. It is also exact for constant radiosity on the four sides of a pyramid,
/// with `A_o / A = 1/√3` for half an octahedron. The facets of finer hemispheres differ from each other, but less and less.
#[test]
fn cavity_with_an_opening() {
    for (degree, level, limit) in
        [(Degree::Linear, 0, OPEN_VIEW), (Degree::Linear, 2, SPHERES), (Degree::Quadratic, 1, SPHERES)]
    {
        let whole = hollow_sphere(degree, [1.0, 1.3], level);
        let mut data = without(&whole, |x| x[2] > 0.0);
        add_outer_faces(&mut data, "cavity", |x| length(x) < 1.0 + 1e-9);
        let mesh = mesh(data);
        let wall = flat_area(&mesh, "cavity");
        // The edge of the opening is a regular polygon with its corners on the circle.
        let corners = if level == 0 { 4.0 } else { 16.0 };
        let opening = 0.5 * corners * (2.0 * PI / corners).sin();
        if level == 0 {
            assert!((opening / wall - 1.0 / 3.0_f64.sqrt()).abs() < 1e-12);
        }
        for emissivity in [0.9, 0.3, 0.05] {
            let model =
                model(&mesh, 1.0, ["cavity"], [("cavity", Enclosure::open([("cavity", emissivity)]))]);
            for [t, outside] in [[800.0, 300.0], [300.0, 800.0]] {
                let case = format!("{degree:?}, level {level}, ε = {emissivity}, {t} K in {outside} K");
                let loads = ThermalLoads {
                    temperatures: uniform([("cavity", t)]),
                    surroundings: uniform([("cavity", outside)]),
                    ..Default::default()
                };
                let found = solve(&mesh, &model, &loads, &case);
                let apparent = found.heat.radiation["cavity"] / (opening * (emission(outside) - emission(t)));
                let ratio = opening / wall;
                check(&case, apparent, 1.0 / (1.0 + (1.0 / emissivity - 1.0) * ratio), limit);
            }
        }
    }
}

/// Isothermal cube without its upper wall, whose radiosity varies: the edges at the bottom see less of the surroundings than those at the top. A separate program with `N x N` equal squares per wall and closed forms for their view factors gives the
/// apparent emissivity of the opening
///
/// ```text
/// N            1         8         16        32        ∞ (extrapolated)
/// ε = 0.5    0.83333   0.81194   0.81137   0.81121   0.81114
/// ε = 0.1    0.35714   0.34871   0.34847   0.34840   0.34837
/// ```
///
/// For one square per wall, it is the value for uniform radiosity. The differences fall by 3.1 to 3.5 with each division, not by 4, because the radiosity is not smooth at the edges. The last digit of the limit is uncertain by 1.
/// The two triangles in each square reduce the error further. So it is at most 8e-4 with 8 cells, and for uniform radiosity 2.2e-2.
#[test]
fn cube_with_an_opening() {
    for (emissivity, expected) in [(0.5, 0.811_14), (0.1, 0.348_37)] {
        let errors = [4, 8].map(|cells| {
            // Without distortion, so that only the size of the faces changes.
            let planes: Vec<f64> = (0..=cells).map(|i| i as f64 / cells as f64).collect();
            let walls = (0..5).map(|wall| {
                let (axis, is_far) = (wall / 2, wall % 2 == 1);
                let across = if is_far { [1.0 + SLIT, 1.2] } else { [-0.2, -SLIT] };
                let all: [&[f64]; 3] =
                    std::array::from_fn(|d| if d == axis { &across[..] } else { &planes[..] });
                part(grid(Degree::Linear, all), &WALLS[wall][..2])
            });
            let mesh = mesh(join(walls));
            let walls = &WALLS[..5];
            let cavity = Enclosure::open(walls.iter().map(|&wall| (wall, emissivity)));
            let model = model(&mesh, 1.0, walls.iter().copied(), [("cavity", cavity)]);
            let loads = ThermalLoads {
                temperatures: uniform(walls.iter().map(|&wall| (wall, 600.0))),
                surroundings: uniform([("cavity", 200.0)]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads, "open cube");
            let heat: f64 = found.heat.radiation.values().sum();
            let apparent = -heat / (emission(600.0) - emission(200.0));
            println!("ε = {emissivity}, {cells} cells: {apparent:.6}, expected {expected}");
            (apparent - expected).abs()
        });
        assert!(errors[1] <= 8e-4, "ε = {emissivity}: {errors:?}");
        assert!(errors[0] >= 2.5 * errors[1], "ε = {emissivity}: errors {errors:?} do not fall");
    }
}

/// A convex body sees none of itself, and an open enclosure of its surfaces alone is the same as radiation of each one to the surroundings.
///
/// With a uniform temperature on each face, both give the same solution up to rounding. Otherwise the radiosity, constant on each face of the mesh, may replace the emission by its mean over the face. That moves heat by up to one element but
/// keeps its amount. The local heat flux changes by at most `q = 4 ε σ T³ g ℓ` for the gradient `g` along the surface and faces of the size `ℓ`, and because these changes cancel within a face, they reach only about `ℓ` deep, where they
/// change the temperature by `q ℓ / k`. That is proportional to `ℓ²`.
#[test]
fn convex_body_in_surroundings() {
    const SIZE: f64 = 0.05;
    const K: f64 = 20.0;
    const HOT: f64 = 900.0;
    const OUTSIDE: f64 = 300.0;
    let compare = |degree, cells: usize, held: &str, faces: &[(&str, f64)]| {
        let mesh = mesh(block(degree, [SIZE; 3], [cells; 3], 0.15));
        let loads = |surroundings| ThermalLoads {
            temperatures: uniform([(held, HOT)]),
            surroundings,
            ..Default::default()
        };
        let case = format!("{degree:?}, {cells} cells, {} faces", faces.len());
        let body = model(&mesh, K, [held], [("body", Enclosure::open(faces.iter().copied()))]);
        let found = solve(&mesh, &body, &loads(uniform([("body", OUTSIDE)])), &case);
        let separate =
            ConductionModel { emissivities: named(faces.iter().copied()), ..model(&mesh, K, [held], []) };
        let outside = uniform(faces.iter().map(|&(face, _)| (face, OUTSIDE)));
        let expected = solve(&mesh, &separate, &loads(outside), &case);
        let coldest = expected.values.iter().copied().fold(HOT, f64::min);
        let error = largest(found.values.iter().zip(&expected.values).map(|(a, b)| a - b));
        let heat = found.heat.prescribed[held] / expected.heat.prescribed[held] - 1.0;
        println!("{case}: {coldest:.1} K to {HOT} K, difference {error:.1e} K, heat {heat:.1e}");
        (error, heat.abs(), HOT - coldest)
    };
    for degree in DEGREES {
        // Heat flows only along x, so that the radiating face is isothermal.
        let (error, heat, range) = compare(degree, 3, "x0", &[("x1", 0.8)]);
        assert!(error <= SOLVER_PRECISION * range && heat <= BALANCE, "{degree:?}: {error:e} K, {heat:e}");

        let sides = [("x1", 0.8), ("y0", 0.5), ("y1", 0.9), ("z0", 0.3), ("z1", 1.0)];
        let differences = [3, 6].map(|cells| {
            let (error, heat, range) = compare(degree, cells, "x0", &sides);
            let size = SIZE / cells as f64;
            let limit = 4.0 * emission(HOT) / HOT * (range / SIZE) * size * size / K;
            assert!(error <= limit, "{degree:?}, {cells} cells: {error} K, limit {limit} K");
            assert!(heat <= limit / range, "{degree:?}, {cells} cells: heat differs by {heat:e}");
            (error, heat)
        });
        // Either no difference at all, or one that falls nearly in proportion to the area of the faces. The heat shows this better than the largest difference of temperature, which lies next to the edges
        // of the heated face, where the gradient grows with refinement.
        let [(_, coarse), (fine_error, fine)] = differences;
        let is_same = fine_error <= 1e-9 * HOT;
        assert!(is_same || coarse >= 2.5 * fine, "{degree:?}: {differences:?}");
    }
}

/// Manufactured solution: two blocks of 1 m x 1 m x 0.4 m with poor conductivity face each other at the distance [`GAP`](gradient::GAP), in surroundings of 500 K. The temperature varies by up to 250 K along the radiating surfaces:
///
/// ```text
/// T = T₀ + a sin(α x + φ) cos(β y + χ) cos(γ z + ψ) ,   Q = k (α² + β² + γ²) (T - T₀) .
/// ```
///
/// The radiosity `J` and irradiation `G` that belong to these temperatures solve
///
/// ```text
/// J = ε σ T⁴ + (1 - ε) G ,   G(x) = E_s + ∫ h² / (π r⁴) (J' - E_s) dA'
/// ```
///
/// on both surfaces. At this distance the kernel is smooth, so Gauss points in both directions (Nyström's method) converge exponentially. An additional heat flux `k ∂T/∂n - ε (G - σ T⁴)` at the surface makes `T` the exact solution.
mod gradient {
    use super::{Vector, emission};
    use std::f64::consts::PI;

    pub const GAP: f64 = 0.6;
    pub const DEPTH: f64 = 0.4;
    pub const SURROUNDINGS: f64 = 500.0;
    /// Conductivity in W/(m K) and emissivity of the lower and the upper block.
    pub const K: [f64; 2] = [0.6, 0.4];
    pub const EMISSIVITIES: [f64; 2] = [0.7, 0.4];
    /// `T₀`, `a`, and the pairs of wave number and phase for x, y and z.
    const FIELDS: [(f64, f64, [[f64; 2]; 3]); 2] = [
        (600.0, 250.0, [[2.2, 0.3], [1.7, -0.4], [1.3, 0.2]]),
        (700.0, 220.0, [[-2.6, 1.9], [1.4, 0.3], [0.9, -0.5]]),
    ];

    pub fn temperature(block: usize, x: Vector) -> f64 {
        let (mean, amplitude, [a, b, c]) = FIELDS[block];
        let phase = |[wave, shift]: [f64; 2], x: f64| wave * x + shift;
        mean + amplitude * phase(a, x[0]).sin() * phase(b, x[1]).cos() * phase(c, x[2]).cos()
    }

    pub fn slope(block: usize, x: Vector) -> Vector {
        let (_, amplitude, waves) = FIELDS[block];
        let [a, b, c] = std::array::from_fn(|d| (waves[d][0] * x[d] + waves[d][1]).sin_cos());
        [
            amplitude * waves[0][0] * a.1 * b.1 * c.1,
            -amplitude * waves[1][0] * a.0 * b.0 * c.1,
            -amplitude * waves[2][0] * a.0 * b.1 * c.0,
        ]
    }

    pub fn source(block: usize, x: Vector) -> f64 {
        let (mean, _, waves) = FIELDS[block];
        K[block] * waves.iter().map(|w| w[0] * w[0]).sum::<f64>() * (temperature(block, x) - mean)
    }

    /// Height of the radiating surface of a block.
    pub fn height(block: usize) -> f64 {
        [0.0, GAP][block]
    }

    /// Points and weights of the Gauss rule on [0, 1], from Newton's method for the roots of the Legendre polynomial.
    fn gauss<const N: usize>() -> [[f64; 2]; N] {
        std::array::from_fn(|i| {
            let mut x = (PI * (i as f64 + 0.75) / (N as f64 + 0.5)).cos();
            let mut slope = 0.0;
            for _ in 0..10 {
                let (mut previous, mut value) = (1.0, x);
                for j in 1..N {
                    let j = j as f64;
                    (previous, value) = (value, ((2.0 * j + 1.0) * x * value - j * previous) / (j + 1.0));
                }
                slope = N as f64 * (x * value - previous) / (x * x - 1.0);
                x -= value / slope;
            }
            [0.5 * (1.0 + x), 1.0 / ((1.0 - x * x) * slope * slope)]
        })
    }

    /// Radiosity at `N x N` Gauss points on both surfaces.
    pub struct Exchange<const N: usize> {
        points: Vec<[f64; 3]>,
        radiosities: [Vec<f64>; 2],
    }

    impl<const N: usize> Exchange<N> {
        pub fn new() -> Self {
            let line = gauss::<N>();
            let points: Vec<_> = line.iter().flat_map(|&[x, u]| line.map(|[y, v]| [x, y, u * v])).collect();
            let mut found = Self { radiosities: [(); 2].map(|()| vec![0.0; points.len()]), points };
            // Each step reduces the error at least by the largest product of reflectivity and view factor, 0.6 x 0.45.
            for _ in 0..60 {
                found.radiosities = [0, 1].map(|block| {
                    let at = |&[x, y, _]: &[f64; 3]| {
                        let x = [x, y, height(block)];
                        EMISSIVITIES[block] * emission(temperature(block, x))
                            + (1.0 - EMISSIVITIES[block]) * found.irradiation(block, x)
                    };
                    found.points.iter().map(at).collect()
                });
            }
            found
        }

        pub fn irradiation(&self, block: usize, [x, y, _]: Vector) -> f64 {
            let outside = emission(SURROUNDINGS);
            let from = |(&[u, v, weight], radiosity): (&[f64; 3], &f64)| {
                let square = (x - u).powi(2) + (y - v).powi(2) + GAP * GAP;
                weight * GAP * GAP / (PI * square * square) * (radiosity - outside)
            };
            outside + self.points.iter().zip(&self.radiosities[1 - block]).map(from).sum::<f64>()
        }

        /// Heat flux in W/m² into the radiating surface that is missing for the temperature to be a solution.
        pub fn additional_flux(&self, block: usize, x: Vector) -> f64 {
            let outwards = [1.0, -1.0][block];
            let radiation =
                EMISSIVITIES[block] * (self.irradiation(block, x) - emission(temperature(block, x)));
            K[block] * outwards * slope(block, x)[2] - radiation
        }
    }
}

/// The derivation of the manufactured solution: derivatives against central differences, and the integral equation with fewer points. The differences with a step of 1e-4 have errors of
/// `a w³ 1e-8 / 6` < 1e-5 K/m, and second ones `a w⁴ 1e-8 / 12` < 1e-4 and 4 ε T / 1e-8 < 1e-4 K/m² of rounding for each axis.
#[test]
fn manufactured_data_satisfy_the_equations() {
    const STEP: f64 = 1e-4;
    let (coarse, fine) = (gradient::Exchange::<8>::new(), gradient::Exchange::<12>::new());
    for block in [0, 1] {
        for x in [[0.1, 0.7, -0.2], [0.9, 0.2, 0.3], [0.5, 0.5, 0.0]] {
            let t = |x: Vector| gradient::temperature(block, x);
            let mut curvature = 0.0;
            for d in 0..3 {
                let [above, below] = [STEP, -STEP].map(|step| {
                    let mut x = x;
                    x[d] += step;
                    t(x)
                });
                let slope = (above - below) / (2.0 * STEP);
                assert!((slope - gradient::slope(block, x)[d]).abs() < 1e-4, "{block}, {x:?}, axis {d}");
                curvature += (above - 2.0 * t(x) + below) / (STEP * STEP);
            }
            let source = gradient::source(block, x) / gradient::K[block];
            assert!((curvature + source).abs() < 1e-3, "{block}, {x:?}: {curvature} {source}");
            let [a, b] = [coarse.irradiation(block, x), fine.irradiation(block, x)];
            println!("irradiation {b:.3} W/m², difference {:.1e}", a / b - 1.0);
            assert!((a / b - 1.0).abs() < 1e-5, "{a} {b}");
        }
    }
}

/// Root mean square error in K of the temperature with `cells` along the edges of the lower block and one more at the upper one.
fn gradient_error(degree: Degree, cells: usize) -> f64 {
    let exchange = gradient::Exchange::<12>::new();
    let blocks = [("lower", cells, -gradient::DEPTH), ("upper", cells + 1, gradient::GAP)];
    let mesh = mesh(join(blocks.map(|(name, cells, low)| {
        let planes: Vec<f64> = (0..=cells).map(|i| i as f64 / cells as f64).collect();
        let layers = (cells / 2).max(1);
        let heights: Vec<f64> = (0..=layers)
            .map(|i| {
                if i == layers {
                    low + gradient::DEPTH
                } else {
                    low + gradient::DEPTH * i as f64 / layers as f64
                }
            })
            .collect();
        let mut block = distorted_grid(degree, [&planes, &planes, &heights], 0.15, &[]);
        // Exactly in the plane of the closed form.
        if name == "lower" {
            block.nodes.iter_mut().filter(|x| x[2] > -1e-12).for_each(|x| x[2] = 0.0);
        }
        part(block, name)
    })));
    let gap =
        Enclosure::open([("lower_z1", gradient::EMISSIVITIES[0]), ("upper_z0", gradient::EMISSIVITIES[1])]);
    let mut model = model(&mesh, 1.0, ["lower_z0", "upper_z1"], [("gap", gap)]);
    for (region, k) in ["lower", "upper"].into_iter().zip(gradient::K) {
        model.conductivities.insert(region.into(), Conductivity::isotropic(k).expect("positive"));
    }
    let temperatures = [0, 1].map(|block| move |x: Vector| gradient::temperature(block, x));
    let sources = [0, 1].map(|block| move |x: Vector| gradient::source(block, x));
    let additional = [0, 1].map(|block| {
        let exchange = &exchange;
        move |x: Vector| exchange.additional_flux(block, x)
    });
    // Heat flux into the sides in the directions -x, x, -y and y.
    let sides: Vec<_> = (0..8)
        .map(|i| {
            let (block, axis, sign) = (i / 4, i / 2 % 2, [-1.0, 1.0][i % 2]);
            let name = format!("{}_{}{}", ["lower", "upper"][block], ["x", "y"][axis], i % 2);
            (name, move |x: Vector| sign * gradient::K[block] * gradient::slope(block, x)[axis])
        })
        .collect();
    let mut fluxes: BTreeMap<_, _> =
        sides.iter().map(|(name, flux)| (name.clone(), Value::Function(flux))).collect();
    fluxes.insert("lower_z1".into(), Value::Function(&additional[0]));
    fluxes.insert("upper_z0".into(), Value::Function(&additional[1]));
    let loads = ThermalLoads {
        temperatures: named([
            ("lower_z0", Value::Function(&temperatures[0])),
            ("upper_z1", Value::Function(&temperatures[1])),
        ]),
        surroundings: uniform([("gap", gradient::SURROUNDINGS)]),
        sources: named([("lower", Value::Function(&sources[0])), ("upper", Value::Function(&sources[1]))]),
        fluxes,
        ..Default::default()
    };
    let found = solve(&mesh, &model, &loads, &format!("{degree:?}, {cells} cells"));
    let regions = [0, 1].map(|r| usize::from(mesh.regions()[r].name() == "upper"));
    l2_error_by_region(&mesh, &found.values, |region, x| gradient::temperature(regions[region], x))
        / (2.0 * gradient::DEPTH).sqrt()
}

/// The temperature converges with order 2 for both degrees.
///
/// The irradiation is constant on each face. If it is the mean over the face, its error `e` is of the order h and has the mean zero. The temperature error is the integral of `e` with the
/// solution `w` of a linear problem. As `e` cancels on each face, only the difference between `w` and its mean counts, which is also of the order h. Together this gives h². Radiosities that are constant on faces have the same
/// effect on the irradiation of the other surface, whose kernel is smooth. So linear elements keep their order of 2, and quadratic ones lose their 3. Where surfaces meet at an edge, the kernel is
/// not smooth, and the order can be lower.
#[track_caller]
fn assert_order(degree: Degree, cells: &[usize]) {
    let errors: Vec<_> = cells.iter().map(|&n| gradient_error(degree, n)).collect();
    // The upper block has one cell more.
    let size = |n: usize| 1.0 / (n as f64 + 0.5);
    let orders: Vec<_> = (1..cells.len())
        .map(|i| (errors[i - 1] / errors[i]).ln() / (size(cells[i - 1]) / size(cells[i])).ln())
        .collect();
    println!("{degree:?}, {cells:?} cells: errors {errors:.3?} K, orders {orders:.3?}");
    assert!((orders[orders.len() - 1] - 2.0).abs() < 0.15, "{degree:?}: orders {orders:?}");
}

#[test]
fn linear_elements_converge_with_order_two() {
    assert_order(Degree::Linear, &[3, 6, 12]);
}

#[test]
fn quadratic_elements_converge_with_order_two() {
    assert_order(Degree::Quadratic, &[3, 6, 12]);
}

#[test]
#[ignore = "slow: view factors between thousands of faces"]
fn orders_hold_under_further_refinement() {
    assert_order(Degree::Linear, &[6, 12, 24]);
    assert_order(Degree::Quadratic, &[6, 12, 18]);
}

/// Two plates in surroundings, with an oblique view of each other, and a box around the upper one's far side. The lower plate has a given temperature below, the upper one a heat source, and only radiation holds it: to the
/// lower plate and the surroundings of the gap, and through a closed enclosure to the lid above, which has convection.
struct Assembly {
    mesh: Mesh,
    model: ConductionModel,
}

impl Assembly {
    /// Factors for the changes of source, prescribed temperature and surroundings. A factor of 1 changes the temperature by some kelvins.
    const CHANGES: [(&'static str, [f64; 3]); 4] = [
        ("source", [1.0, 0.0, 0.0]),
        ("temperature", [0.0, 1.0, 0.0]),
        ("surroundings", [0.0, 0.0, 1.0]),
        ("all", [-0.8, 1.2, 0.7]),
    ];

    fn new(degree: Degree) -> Self {
        let lower = cuboid(degree, "lower", [0.0, 0.0, -0.1], [1.0, 1.0, 0.0], [3, 3, 1]);
        let upper = cuboid(degree, "upper", [0.3, 0.0, 0.3], [1.3, 1.0, 0.4], [2, 2, 1]);
        // The lid stands on the edge of the upper plate, up to a slit.
        let (x, y, z) = ([0.2, 0.3, 1.3, 1.4], [-0.1, 0.0, 1.0, 1.1], [0.4 + SLIT, 0.5, 0.6]);
        let is_inside = |p: Vector| (0.3..1.3).contains(&p[0]) && (0.0..1.0).contains(&p[1]) && p[2] < 0.5;
        let mut lid = without(&grid(degree, [&x, &y, &z]), is_inside);
        add_outer_faces(&mut lid, "inside", |p| {
            (0.3..=1.3).contains(&p[0]) && (0.0..=1.0).contains(&p[1]) && p[2] <= 0.5
        });
        add_outer_faces(&mut lid, "top", |p| p[2] == 0.6);
        let mesh = mesh(join([lower, upper, part(lid, "lid")]));
        let gap = Enclosure::open([("lower_z1", 0.8), ("upper_z0", 0.3)]);
        let above = Enclosure::closed([("upper_z1", 0.6), ("lid_inside", 0.2)]);
        let mut model = model(&mesh, 1.5, ["lower_z0"], [("gap", gap), ("above", above)]);
        model.film_coefficients = named([("lid_top", 8.0)]);
        Self { mesh, model }
    }

    /// `base` times the base values plus the changes with the given factors.
    fn loads(base: f64, [source, temperature, surroundings]: [f64; 3]) -> ThermalLoads<'static> {
        ThermalLoads {
            temperatures: uniform([("lower_z0", base * 500.0 + 10.0 * temperature)]),
            ambient: uniform([("lid_top", base * 290.0)]),
            surroundings: uniform([("gap", base * 400.0 + 15.0 * surroundings)]),
            sources: uniform([("upper", base * 2e4 + 1e3 * source)]),
            ..Default::default()
        }
    }

    /// Temperatures, then heat flows in the order of their names.
    fn all_values(temperature: &[f64], heat: &HeatBalance) -> [Vec<f64>; 2] {
        let flows = [&heat.prescribed, &heat.convection, &heat.radiation, &heat.sources];
        let flows: Vec<_> = flows.into_iter().flat_map(|flows| flows.values().copied()).collect();
        assert_eq!(flows.len(), 1 + 1 + 4 + 1, "every heat flow is reported");
        [temperature.to_vec(), flows]
    }
}

/// The response is the derivative of the nonlinear solution, including how a change of one surface reaches the others. Central differences with the step `δ` differ from it by terms in `δ²`, so half the step has a
/// quarter of the error, and `(4 D(δ/2) - D(δ)) / 3` an error of the order `δ⁴`.
///
/// The changes are up to 15 K for a factor of 1. With a step of 1/4, this is a part `s` = 0.01 of the absolute temperatures. The errors are then of the order `s²` = 1e-4, and `s⁴` = 1e-8 after the
/// extrapolation. Rounding adds about `ε T / (δ |dT|)` = 2e-16 · 500 / 1 = 1e-13, times the ratio of conduction to radiation, which is below 100.
#[test]
fn response_is_the_derivative_of_the_solution() {
    const STEP: f64 = 0.25;
    const LIMIT: f64 = 1e-8;
    for degree in DEGREES {
        let assembly = Assembly::new(degree);
        let problem =
            SteadyConduction::new(&assembly.mesh, &assembly.model, &SparseCholesky).expect("valid model");
        let base = Assembly::loads(1.0, [0.0; 3]);
        let state = problem.solve(&base).expect("valid loads");
        check_enclosures(&assembly.model, &state.heat, "state");
        for (name, factors) in Assembly::CHANGES {
            let case = format!("{degree:?}, {name}");
            let found =
                problem.respond(&base, &state.values, &Assembly::loads(0.0, factors)).expect("valid change");
            check_enclosures(&assembly.model, &found.heat, &case);
            let (imbalance, inflow) = (found.heat.net_flow(), found.heat.total_inflow());
            assert!(imbalance.abs() <= BALANCE * inflow, "{case}: {imbalance:e} of {inflow} W");
            let at = |step: f64| {
                let found = problem.solve(&Assembly::loads(1.0, factors.map(|f| f * step)));
                let found = found.expect("valid loads");
                Assembly::all_values(&found.values, &found.heat)
            };
            let difference = |step: f64| {
                let [above, below] = [step, -step].map(at);
                [0, 1].map(|i| {
                    above[i].iter().zip(&below[i]).map(|(a, b)| (a - b) / (2.0 * step)).collect::<Vec<_>>()
                })
            };
            let [whole, half] = [STEP, 0.5 * STEP].map(difference);
            for (i, exact) in Assembly::all_values(&found.values, &found.heat).into_iter().enumerate() {
                let scale = largest(exact.iter().copied());
                let error = |f: &dyn Fn(f64, f64) -> f64| {
                    let values = whole[i].iter().zip(&half[i]).map(|(&w, &h)| f(w, h));
                    largest(values.zip(&exact).map(|(d, e)| d - e)) / scale
                };
                let errors = [error(&|w, _| w), error(&|_, h| h), error(&|w, h| (4.0 * h - w) / 3.0)];
                let what = ["temperatures", "heat flows"][i];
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

/// Response in closed form: between two octahedra at given temperatures the heat changes by `4 σ T³ δT / R`. The shield between them, which nothing else holds, takes up
/// `δE = δE_1 (1 - R_1 / (R_1 + R_2))`.
#[test]
fn response_of_a_shield() {
    const TEMPERATURES: [f64; 2] = [900.0, 300.0];
    let radii = [[0.1, 0.1005], [0.12, 0.1205], [0.14, 0.1405]];
    let first = gap([octahedron(0.1005), 0.9], [octahedron(0.12), 0.1]);
    let second = gap([octahedron(0.1205), 0.03], [octahedron(0.14), 0.7]);
    for degree in DEGREES {
        let mesh = shells(degree, &radii, 0, 1.0);
        let enclosures = [
            ("inner gap", Enclosure::closed([("s0_top", 0.9), ("s1_bottom", 0.1)])),
            ("outer gap", Enclosure::closed([("s1_top", 0.03), ("s2_bottom", 0.7)])),
        ];
        let model = model(&mesh, 200.0, ["s0_bottom", "s2_top"], enclosures);
        let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let loads = |[a, b]: [f64; 2]| ThermalLoads {
            temperatures: uniform([("s0_bottom", a), ("s2_top", b)]),
            ..Default::default()
        };
        let state = problem.solve(&loads(TEMPERATURES)).expect("valid loads");
        for change in [[1.0, 0.0], [0.0, 1.0], [-2.0, 5.0]] {
            let case = format!("{degree:?}, {change:?}");
            let found =
                problem.respond(&loads(TEMPERATURES), &state.values, &loads(change)).expect("valid change");
            check_enclosures(&model, &found.heat, &case);
            let changed = [0, 1].map(|i| 4.0 * emission(TEMPERATURES[i]) / TEMPERATURES[i] * change[i]);
            let heat = (changed[0] - changed[1]) / (first + second);
            check(&case, found.heat.radiation["s2_bottom"], heat, FACTORS);
            let [hot, cold] = TEMPERATURES.map(emission);
            let shield = |e: [f64; 2]| e[0] - (e[0] - e[1]) * first / (first + second);
            let t = temperature(shield([hot, cold]));
            let expected = shield(changed) / (4.0 * emission(t) / t);
            check(&case, level(&mesh, &found.values, "s1_top", 1e-2), expected, 5.0 * FACTORS);
        }
    }
}

/// Checks that there is an error whose message contains all of `words`.
#[track_caller]
fn assert_error<T>(result: Result<T, ThermalError>, words: &[&str], case: &str) {
    let Err(error) = result else { panic!("{case}: no error") };
    let message = error.to_string();
    println!("{case}: {message}");
    assert!(words.iter().all(|word| message.contains(word)), "{case}: {message:?} without {words:?}");
}

/// Wrong models are refused before anything is calculated, with the names concerned.
#[test]
fn wrong_models() {
    let mut data = join([
        room(Degree::Linear, 4),
        cuboid(Degree::Linear, "box", [0.2, 0.3, 0.1], [0.5, 0.7, 0.6], [1; 3]),
    ]);
    // The wall above without the 2 of its 32 triangles in one corner.
    let in_corner = |x: Vector| x[0] < 0.25 && x[1] < 0.25;
    add_part(&mut data, "z1_z0", "patch", in_corner);
    add_part(&mut data, "z1_z0", "rest", |x| !in_corner(x));
    let mesh = mesh(data);
    let build = |enclosures: Vec<(&str, Enclosure)>, emissivities: &[(&str, f64)], prescribed: &[&str]| {
        let model = ConductionModel {
            emissivities: named(emissivities.iter().copied()),
            ..model(&mesh, 1.0, prescribed.iter().copied(), enclosures)
        };
        SteadyConduction::new(&mesh, &model, &SparseCholesky).map(|_| ())
    };
    let all = || -> Vec<_> { WALLS.into_iter().chain(BOX).map(|surface| (surface, 0.5)).collect() };
    // The wall that is missing in some enclosures needs a temperature of its own.
    let held = ["x0_x0", "z1_z1"];
    build(vec![("room", Enclosure::closed(all()))], &[], &held).expect("valid model");

    for wrong in [0.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
        let mut surfaces = all();
        surfaces[2].1 = wrong;
        let found = build(vec![("room", Enclosure::closed(surfaces))], &[], &held);
        assert!(
            matches!(&found, Err(ThermalError::Emissivity { name, .. }) if name == WALLS[2]),
            "{wrong}: {found:?}"
        );
    }
    let mut surfaces = all();
    surfaces.push(("window", 0.5));
    assert_error(
        build(vec![("room", Enclosure::closed(surfaces))], &[], &held),
        &["window"],
        "unknown surface",
    );
    let nothing = Enclosure::closed(Vec::<(&str, f64)>::new());
    assert!(build(vec![("nothing", nothing)], &[], &held).is_err(), "an enclosure without surfaces");

    // One surface, or one of its faces under another name, cannot radiate into two rooms or also to the surroundings.
    let other = || Enclosure::open([("z1_z0", 0.5)]);
    let twice = vec![("room", Enclosure::closed(all())), ("other", other())];
    assert_error(build(twice, &[], &held), &["z1_z0"], "surface in two enclosures");
    let patch = vec![("room", Enclosure::closed(all())), ("other", Enclosure::open([("patch", 0.5)]))];
    assert_error(build(patch, &[], &held), &["patch", "z1_z0"], "common faces of two enclosures");
    let both = vec![("room", Enclosure::closed(all()))];
    assert_error(build(both, &[("z1_z0", 0.5)], &held), &["z1_z0"], "surface with two kinds of radiation");

    // An opening: a whole wall, or 1/16 of one, of which the floor sees only a hundredth.
    let missing: Vec<_> = all().into_iter().filter(|(surface, _)| *surface != "z1_z0").collect();
    let small: Vec<_> = missing.iter().copied().chain([("rest", 0.5)]).collect();
    for (case, surfaces) in [("no wall", missing), ("small opening", small)] {
        assert_error(build(vec![("room", Enclosure::closed(surfaces.clone()))], &[], &held), &["room"], case);
        build(vec![("room", Enclosure::open(surfaces))], &[], &held)
            .expect("open enclosures may have openings");
    }

    // A closed enclosure only connects its parts. The box alone is held by the walls, but nothing holds all of them together.
    let found = build(vec![("room", Enclosure::closed(all()))], &[], &[]);
    assert!(matches!(found, Err(ThermalError::Floating(_))), "{found:?}");
    // A part outside the enclosure is not held by it either.
    let walls = WALLS.map(|surface| (surface, 0.5));
    let found = build(vec![("room", Enclosure::open(walls))], &[], &held);
    assert!(matches!(&found, Err(ThermalError::Floating(region)) if region == "box"), "{found:?}");
}

/// A box that stands on a plate covers a quarter of it. The covered area exchanges nothing, also not with the surroundings. All surfaces are black and have the same temperature, so the plate loses what it sends past the box: `1 - 0.25 - 0.1810344`, where
/// the last value is the view factor from a side of the box to the plate (`box_on_a_plate` in `view_factors.rs`), with four sides of a quarter of the area of the plate.
#[test]
fn covered_area_does_not_radiate() {
    for degree in DEGREES {
        let plate = cuboid(degree, "plate", [0.0, 0.0, -0.1], [1.0, 1.0, 0.0], [3, 3, 1]);
        let standing = cuboid(degree, "box", [0.25, 0.25, 0.0], [0.75, 0.75, 0.5], [2, 2, 2]);
        let mesh = mesh(join([plate, standing]));
        let faces = ["plate_z1", "box_x0", "box_x1", "box_y0", "box_y1", "box_z0", "box_z1"];
        let model = model(&mesh, 1.0, faces, [("yard", Enclosure::open(faces.map(|face| (face, 1.0))))]);
        let loads = ThermalLoads {
            temperatures: uniform(faces.map(|face| (face, 400.0))),
            surroundings: uniform([("yard", 300.0)]),
            ..Default::default()
        };
        let found = solve(&mesh, &model, &loads, "covered area");
        let sent = emission(400.0) - emission(300.0);
        let lost = -found.heat.radiation["plate_z1"] / sent;
        assert!((lost - (0.75 - 0.181_034_4)).abs() < FACTORS, "{degree:?}: plate {lost}");
        assert!(found.heat.radiation["box_z0"].abs() < SOLVER_PRECISION * sent, "{degree:?}: covered side");
    }
}

/// The same for a grey plate under a black box as cold as the surroundings. The plate sees only black surfaces of one temperature, so nothing comes back to it, and it loses `(1 - c) ε σ (T⁴ - T∞⁴)` with the covered share `c`, whatever the size of the elements.
#[test]
fn covered_area_of_a_grey_face_does_not_emit() {
    for (width, cells) in [(0.9, 1), (0.9, 4), (0.5, 1), (0.5, 4)] {
        let (low, high) = (0.5 - 0.5 * width, 0.5 + 0.5 * width);
        let plate = cuboid(Degree::Linear, "plate", [0.0, 0.0, -0.1], [1.0, 1.0, 0.0], [cells, cells, 1]);
        let standing = cuboid(Degree::Linear, "box", [low, low, 0.0], [high, high, 0.5], [2; 3]);
        let mesh = mesh(join([plate, standing]));
        let around = ["box_x0", "box_x1", "box_y0", "box_y1", "box_z0", "box_z1"];
        for emissivity in [0.02, 0.5] {
            let surfaces = around.map(|face| (face, 1.0)).into_iter().chain([("plate_z1", emissivity)]);
            let prescribed = around.into_iter().chain(["plate_z1"]);
            let model = model(&mesh, 1.0, prescribed, [("yard", Enclosure::open(surfaces))]);
            let loads = ThermalLoads {
                temperatures: uniform(
                    around.map(|face| (face, 300.0)).into_iter().chain([("plate_z1", 600.0)]),
                ),
                surroundings: uniform([("yard", 300.0)]),
                ..Default::default()
            };
            let case = format!("box of {width} on {cells} cells, ε = {emissivity}");
            let found = solve(&mesh, &model, &loads, &case);
            let expected = (1.0 - width * width) * emissivity * (emission(600.0) - emission(300.0));
            check(&case, -found.heat.radiation["plate_z1"], expected, FACTORS);
        }
    }
}

/// Two heated plates of 1 m x 1 m face each other at a distance of 5 mm. Every large face sees only 1 % of the surroundings or less, yet this view alone fixes the temperature. All surfaces that face each other are black and isothermal, so the heat `P` of both leaves through the
/// gap: `P = 2 A (1 - F) σ (T⁴ - T∞⁴)`, with the factor `F` of parallel squares from `view_factors.rs`, here as `ViewFactors` gives it, because the coarse division must not decide whether the problem is accepted.
#[test]
fn plates_held_through_a_narrow_gap() {
    for cells in [1, 2, 6] {
        let plate = |name, z: f64| {
            cuboid(Degree::Linear, name, [0.0, 0.0, z], [1.0, 1.0, z + 0.1], [cells, cells, 1])
        };
        let mesh = mesh(join([plate("low", 0.0), plate("high", 0.105)]));
        let faces = ["low_z1", "high_z0"];
        let factors = ViewFactors::new(&mesh, &faces).expect("valid surfaces");
        let seen = factors.between("low_z1", "high_z0").expect("both exist");
        assert!((1.0 - seen - 0.0098).abs() < 3e-4, "{cells} cells: {seen}");
        let model = model(&mesh, 1e5, [], [("gap", Enclosure::open(faces.map(|face| (face, 1.0))))]);
        let loads = ThermalLoads {
            sources: uniform([("low", 100.0), ("high", 100.0)]),
            surroundings: uniform([("gap", 300.0)]),
            ..Default::default()
        };
        let found = solve(&mesh, &model, &loads, "narrow gap");
        let expected = temperature(emission(300.0) + 10.0 / (1.0 - seen));
        // Conduction over the plate evens out 10 W at 1e5 W/(m K) up to about 1e-4 K.
        let error = largest(found.values.iter().map(|t| t - expected));
        println!("{cells} cells: {expected:.3} K, error {error:.1e} K");
        assert!(error < 1e-2, "{cells} cells: error {error} K");
    }
}

/// A load case names the surroundings of surfaces and of open enclosures in one table.
#[test]
fn ambiguous_surroundings() {
    let mesh = tetrahedron(Degree::Linear);
    let build = |enclosure| {
        let model = ConductionModel {
            emissivities: named([("p3_bottom", 0.5)]),
            ..model(&mesh, 1.0, ["p0_top", "p3_top"], [("p3_bottom", enclosure)])
        };
        SteadyConduction::new(&mesh, &model, &SparseCholesky).map(|_| ())
    };
    let sides = ["p0_bottom", "p1_bottom", "p2_bottom"].map(|side| (side, 0.5));
    let found = build(Enclosure::open(sides));
    assert!(
        matches!(&found, Err(ThermalError::AmbiguousSurroundings(name)) if name == "p3_bottom"),
        "{found:?}"
    );
}

/// An open enclosure needs surroundings under its own name, and a closed one must not have any.
#[test]
fn wrong_loads() {
    let mesh = tetrahedron(Degree::Linear);
    let sides = ["p0_bottom", "p1_bottom", "p2_bottom", "p3_bottom"].map(|side| (side, 0.5));
    let solve = |enclosure: Enclosure, surroundings: &[(&str, f64)]| {
        let model = model(&mesh, 1.0, ["p0_top", "p3_top"], [("room", enclosure)]);
        let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let loads = ThermalLoads {
            temperatures: uniform([("p0_top", 300.0), ("p3_top", 300.0)]),
            surroundings: uniform(surroundings.iter().copied()),
            ..Default::default()
        };
        problem.solve(&loads).map(|_| ())
    };
    let open = || Enclosure::open(sides[..3].iter().copied());
    solve(open(), &[("room", 300.0)]).expect("valid loads");
    assert_error(solve(open(), &[]), &["room"], "no surroundings");
    assert_error(
        solve(open(), &[("room", 300.0), ("p0_bottom", 300.0)]),
        &["p0_bottom"],
        "surroundings of a surface",
    );
    for wrong in [0.0, -5.0, f64::NAN] {
        assert_error(solve(open(), &[("room", wrong)]), &["room"], "no temperature");
    }
    solve(Enclosure::closed(sides), &[]).expect("valid loads");
    assert_error(
        solve(Enclosure::closed(sides), &[("room", 300.0)]),
        &["room"],
        "surroundings of a closed enclosure",
    );
}

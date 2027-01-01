//! Interfaces with a finite conductance between two elements: matrices, temperatures and heat flows calculated by hand,
//! single time steps, and invalid input.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::SQRT_2;

use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, HeatCapacity};
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::{
    ConductionModel, Interval, SteadyConduction, SteadyTemperature, ThermalError, ThermalLoads, TimeMethod,
    TransientConduction, TransientTemperature, Value,
};

/// Precision of the direct solver with margin, relative to the largest number in the comparison.
const TOLERANCE: f64 = 1e-10;

/// Area of the joint in m²: an equilateral triangle with the side √2 m.
const AREA: f64 = 0.866_025_403_784_438_6;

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

fn names<const N: usize>(names: [&str; N]) -> BTreeSet<String> {
    names.into_iter().map(str::to_owned).collect()
}

/// Elements 101 in the region `lower` (volume 1/6 m³) and 102 in `upper` (1/3 m³) with the common face `joint`, whose
/// corners have the tags 20, 30, 40. The faces of `lower` beside the joint are `lower_a`, `lower_b` and `lower_c`,
/// those of `upper` are `upper_a`, `upper_b` and `upper_c`; the first two hold all nodes of the element together.
/// `origin` and `tip` are the nodes on both sides of the joint.
fn two_elements() -> MeshData {
    let surface = |name: &str, nodes| (name.to_owned(), Triangles::Tri3(vec![nodes]));
    MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0; 3]],
        node_tags: vec![10, 20, 30, 40, 50],
        elements: Elements::Tet4(vec![[0, 1, 2, 3], [1, 2, 3, 4]]),
        element_tags: vec![101, 102],
        regions: vec![("lower".into(), vec![0]), ("upper".into(), vec![1])],
        surfaces: vec![
            surface("lower_a", [0, 1, 2]),
            surface("lower_b", [0, 2, 3]),
            surface("lower_c", [0, 1, 3]),
            surface("upper_a", [4, 1, 2]),
            surface("upper_b", [4, 2, 3]),
            surface("upper_c", [4, 1, 3]),
            surface("joint", [3, 1, 2]),
        ],
        node_sets: vec![("origin".into(), vec![0]), ("tip".into(), vec![4]), ("corner".into(), vec![1])],
    }
}

/// The same body with quadratic elements. The middles of the edges 20-30, 30-40 and 20-40 have the indices 6, 10, 9.
fn two_quadratic_elements() -> MeshData {
    let mut data = two_elements();
    let edges = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3], [1, 4], [2, 4], [3, 4]];
    for (i, [a, b]) in edges.into_iter().enumerate() {
        data.nodes.push(std::array::from_fn(|d| 0.5 * (data.nodes[a][d] + data.nodes[b][d])));
        data.node_tags.push(60 + 10 * i as u64);
    }
    data.elements =
        Elements::Tet10(vec![[0, 1, 2, 3, 5, 6, 7, 8, 9, 10], [1, 2, 3, 4, 6, 10, 9, 11, 12, 13]]);
    let middle = |a: usize, b: usize| {
        5 + edges.iter().position(|&edge| edge == [a.min(b), a.max(b)]).expect("existing edge")
    };
    for (_, triangles) in &mut data.surfaces {
        let Triangles::Tri3(all) = triangles else { unreachable!("linear surfaces") };
        *triangles = Triangles::Tri6(
            all.iter().map(|&[a, b, c]| [a, b, c, middle(a, b), middle(b, c), middle(a, c)]).collect(),
        );
    }
    data
}

fn split(data: MeshData) -> Mesh {
    Mesh::new(data).expect("valid mesh").split(&["joint"]).expect("internal surface")
}

/// Conductivities of 2 and 8 W/(m K), an interface, and prescribed temperatures.
fn model<const P: usize>(conductance: f64, prescribed: [&str; P]) -> ConductionModel {
    let isotropic = |k| Conductivity::isotropic(k).expect("positive");
    ConductionModel {
        conductivities: named([("lower", isotropic(2.0)), ("upper", isotropic(8.0))]),
        conductances: named([("joint", conductance)]),
        prescribed: names(prescribed),
        ..Default::default()
    }
}

fn solve(
    mesh: &Mesh,
    model: &ConductionModel,
    loads: &ThermalLoads<'_>,
) -> Result<SteadyTemperature, ThermalError> {
    SteadyConduction::new(mesh, model, &SparseCholesky)?.solve(loads)
}

/// Every entry of `H = ∫ h_c N_i N_j dA` between two different nodes of the interface, or the same one, from the heat that
/// holds given temperatures.
///
/// All nodes of the lower element are held at 300 K, and all nodes of the upper one too, except one node `j` of the
/// joint, which is 100 K warmer. The lower element conducts nothing then, so the heat that has to be supplied at its
/// node `i` is `Σ_j H_ij (T_1 - T_2)_j = -100 H_ij`. The exact integrals of the products of the shape functions,
/// `∫ L_1^a L_2^b L_3^c dA = 2 A a! b! c! / (a + b + c + 2)!`, are
///
/// ```text
/// linear:     H = h A / 12  [2 1 1; 1 2 1; 1 1 2] ,
/// quadratic:  H = h A / 180 [ 6 -1 -1  0 -4  0        corners 1, 2, 3
///                            -1  6 -1  0  0 -4
///                            -1 -1  6 -4  0  0
///                             0  0 -4 32 16 16        middles of 1-2, 2-3, 1-3
///                            -4  0  0 16 32 16
///                             0 -4  0 16 16 32] .
/// ```
///
/// The products of quadratic functions have degree 4, so a rule of lower degree changes the entries. If the nodes of the
/// two sides were joined in another order, the rows would be exchanged. The heat of a node counts for the first of its
/// surfaces: nodes 1, 2 and their middle for `lower_a`, node 3 and the middle of 2-3 for `lower_b`, the middle of 1-3 for
/// `lower_c`. The heat through the whole interface is a column sum, positive from the lower to the upper element.
#[test]
fn matrix_of_an_interface_by_hand() {
    const LINEAR: [[f64; 3]; 3] = [[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]];
    const QUADRATIC: [[f64; 6]; 6] = [
        [6.0, -1.0, -1.0, 0.0, -4.0, 0.0],
        [-1.0, 6.0, -1.0, 0.0, 0.0, -4.0],
        [-1.0, -1.0, 6.0, -4.0, 0.0, 0.0],
        [0.0, 0.0, -4.0, 32.0, 16.0, 16.0],
        [-4.0, 0.0, 0.0, 16.0, 32.0, 16.0],
        [0.0, -4.0, 0.0, 16.0, 16.0, 32.0],
    ];
    // Conductance times area is 0.12 or 1.8 W/K, so that the heat for 100 K is the entry of the matrix above in W.
    let linear = (two_elements(), 0.12, vec![1, 2, 3], LINEAR.map(|row| row.to_vec()).to_vec());
    let quadratic =
        (two_quadratic_elements(), 1.8, vec![1, 2, 3, 6, 10, 9], QUADRATIC.map(|row| row.to_vec()).to_vec());
    for (data, conductance_area, joint, matrix) in [linear, quadratic] {
        for reversed in [false, true] {
            let mut data = data.clone();
            if reversed {
                data.regions.reverse();
            }
            let places = data.nodes.clone();
            let mesh = split(data);
            let faces = ["lower_a", "lower_b", "lower_c", "upper_a", "upper_b", "upper_c"];
            let model = model(conductance_area / AREA, faces);
            let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
            for (j, &warm) in joint.iter().enumerate() {
                let case = format!("{} nodes, warm node {warm}, reversed: {reversed}", joint.len());
                let upper = |x: [f64; 3]| if x == places[warm] { 400.0 } else { 300.0 };
                let loads = ThermalLoads {
                    temperatures: named(faces.map(|name| {
                        let held = name.starts_with("upper");
                        (name, if held { Value::Function(&upper) } else { Value::Uniform(300.0) })
                    })),
                    ..Default::default()
                };
                let found = problem.solve(&loads).expect("valid loads");
                let sum = |rows: &[usize]| -> f64 {
                    rows.iter().filter_map(|&i| matrix.get(i)).map(|row| row[j]).sum()
                };
                // In the order corners 1, 2, 3, then middles of 1-2, 2-3, 1-3.
                for (name, rows) in [("lower_a", &[0, 1, 3][..]), ("lower_b", &[2, 4]), ("lower_c", &[5])] {
                    assert_close(found.heat.prescribed[name], -sum(rows), 100.0, &format!("{case}: {name}"));
                }
                let through = -sum(&[0, 1, 2, 3, 4, 5]);
                assert_eq!(found.heat.interfaces.keys().collect::<Vec<_>>(), ["joint"]);
                let expected = if reversed { -through } else { through };
                assert_close(found.heat.interfaces["joint"], expected, 100.0, &format!("{case}: interface"));
                assert_close(found.heat.net_flow(), 0.0, found.heat.total_inflow().max(100.0), &case);
            }
        }
    }
}

/// Conductance of the joint times its area in W/K in the examples below.
const JOINT: f64 = 2.0;

/// Resistances in series. Cyclic exchange of the axes maps the body to itself, so each side of the joint has one
/// temperature. For a uniform gradient between a joint side and the far node, the elements have the conductances
///
/// ```text
/// k₁ · 3 / 6 = 1 W/K for k₁ = 2,   k₂ · 3/4 / 3 = 2 W/K for k₂ = 8 W/(m K)
/// ```
///
/// With 2 W/K at the joint, 1 + 1/2 + 1/2 = 2 K/W separate the origin at 400 K from the tip at 300 K. So 50 W flow, and the
/// sides of the joint have 350 K and 325 K.
#[test]
fn resistances_in_series() {
    let model = model(JOINT / AREA, ["origin", "tip"]);
    let loads = ThermalLoads {
        temperatures: named([("origin", Value::Uniform(400.0)), ("tip", Value::Uniform(300.0))]),
        ..Default::default()
    };
    for (reversed, through) in [(false, 50.0), (true, -50.0)] {
        let mut data = two_elements();
        if reversed {
            data.regions.reverse();
        }
        let mesh = split(data);
        let found = solve(&mesh, &model, &loads).expect("valid problem");
        assert_element(&mesh, &found.values, 0, [400.0, 350.0, 350.0, 350.0], "steady");
        assert_element(&mesh, &found.values, 1, [325.0, 325.0, 325.0, 300.0], "steady");
        assert_close(found.heat.prescribed["origin"], 50.0, 50.0, "origin");
        assert_close(found.heat.prescribed["tip"], -50.0, 50.0, "tip");
        assert_close(found.heat.interfaces["joint"], through, 50.0, "interface");
        // The heat through the interface stays in the body.
        assert_close(found.heat.total_inflow(), 50.0, 50.0, "total inflow");
        assert_close(found.heat.net_flow(), 0.0, 50.0, "imbalance");
    }
}

/// Checks the temperatures at the corners of an element.
#[track_caller]
fn assert_element(mesh: &Mesh, values: &[f64], element: usize, expected: [f64; 4], case: &str) {
    for (&node, expected) in mesh.elements().nodes(element).iter().zip(expected) {
        assert_close(values[node], expected, 400.0, &format!("{case}: element {element}"));
    }
}

/// A part that only the interface holds. The source of 24 W/m³ brings 8 W into the upper element of 1/3 m³, 2 W at
/// each node. All of it crosses the joint towards the origin at 300 K, and 2 W come from the tip:
///
/// ```text
/// lower side 300 + 8 / 1 = 308 K,   upper side 308 + 8 / 2 = 312 K,   tip 312 + 2 / 2 = 313 K.
/// ```
#[test]
fn an_interface_holds_the_part_behind_it() {
    let mesh = split(two_elements());
    let loads = ThermalLoads {
        temperatures: named([("origin", Value::Uniform(300.0))]),
        sources: named([("upper", Value::Uniform(24.0))]),
        ..Default::default()
    };
    let found = solve(&mesh, &model(JOINT / AREA, ["origin"]), &loads).expect("held through the interface");
    assert_element(&mesh, &found.values, 0, [300.0, 308.0, 308.0, 308.0], "steady");
    assert_element(&mesh, &found.values, 1, [312.0, 312.0, 312.0, 313.0], "steady");
    assert_close(found.heat.interfaces["joint"], -8.0, 8.0, "against the normal of the lower element");
    assert_close(found.heat.prescribed["origin"], -8.0, 8.0, "origin");
}

/// A name on both sides of the joint applies to all its nodes: the node set `corner` holds the two copies of node 20.
/// With everything else free and no other load, both elements take its temperature.
#[test]
fn a_node_set_holds_all_copies() {
    let mesh = split(two_elements());
    let loads =
        ThermalLoads { temperatures: named([("corner", Value::Uniform(350.0))]), ..Default::default() };
    // Without conductance, each element needs its own copy.
    let found = solve(&mesh, &model(0.0, ["corner"]), &loads).expect("both elements are held");
    assert_eq!(found.values.len(), 8);
    for value in found.values {
        assert_close(value, 350.0, 350.0, "uniform");
    }
}

/// Heat capacity of both materials in J/(m³ K).
const CAPACITY: f64 = 120.0;
/// Heat in J that changes the nodes of the joint on both sides by 1 K.
const HEAT_CONTENT: [f64; 2] = [12.0, 24.0];
/// Conductance from the held nodes to the joint in W/K.
const LINKS: [f64; 2] = [1.0, 2.0];
/// Held temperatures of the origin and the tip in K after the jump at time 0.
const HELD: [f64; 2] = [400.0, 300.0];

/// The transient problem of the tests below: from 300 K, the origin jumps to 400 K while the tip stays at 300 K. The sides
/// of the joint have one temperature each, `a` and `b`. The consistent capacity matrix of a linear element is
/// `ρ c V / 20 (1 + δ_ij)`, here with 1 and 2 J/K, and the sum of the equations of the three nodes on each side gives
///
/// ```text
/// 12 a' = 1 (400 - a) - 2 (a - b) ,     24 b' = 2 (300 - b) + 2 (a - b) .
/// ```
///
/// A node counts for `ρ c V / 4` = 5 or 10 J/K. The jump of the origin therefore brings 500 J.
fn transient_problem() -> (Mesh, ConductionModel, BTreeMap<String, f64>, ThermalLoads<'static>) {
    let loads = ThermalLoads {
        temperatures: named([("origin", Value::Uniform(HELD[0])), ("tip", Value::Uniform(HELD[1]))]),
        ..Default::default()
    };
    let capacities = named([("lower", CAPACITY), ("upper", CAPACITY)]);
    (split(two_elements()), model(JOINT / AREA, ["origin", "tip"]), capacities, loads)
}

/// Heat flows in W into the two sides of the joint.
fn flows([a, b]: [f64; 2]) -> [f64; 2] {
    let through = JOINT * (a - b);
    [LINKS[0] * (HELD[0] - a) - through, LINKS[1] * (HELD[1] - b) + through]
}

/// Solves `c T + s K T = r`, where `-K T` is the part of [`flows`] that depends on the temperatures.
fn implicit(s: f64, r: [f64; 2]) -> [f64; 2] {
    let diagonal = [0, 1].map(|i| HEAT_CONTENT[i] + s * (LINKS[i] + JOINT));
    let off = -s * JOINT;
    let determinant = diagonal[0] * diagonal[1] - off * off;
    [(r[0] * diagonal[1] - off * r[1]) / determinant, (r[1] * diagonal[0] - off * r[0]) / determinant]
}

/// One step of the length `h`. Returns the temperatures at its end and the integral of the temperature jump over the
/// step, with the weights that the book chapter "Time integration" gives the heat flows at each stage.
fn step(method: TimeMethod, h: f64, start: [f64; 2]) -> ([f64; 2], f64) {
    let supply = [LINKS[0] * HELD[0], LINKS[1] * HELD[1]];
    let content = [0, 1].map(|i| HEAT_CONTENT[i] * start[i]);
    let jump = |t: [f64; 2]| t[0] - t[1];
    match method {
        TimeMethod::BackwardEuler => {
            let end = implicit(h, [0, 1].map(|i| content[i] + h * supply[i]));
            (end, h * jump(end))
        }
        TimeMethod::TrBdf2 => {
            let (d, w) = (1.0 - SQRT_2 / 2.0, SQRT_2 / 4.0);
            let first = flows(start);
            let middle = implicit(d * h, [0, 1].map(|i| content[i] + d * h * (first[i] + supply[i])));
            let second = flows(middle);
            let end = implicit(
                d * h,
                [0, 1].map(|i| content[i] + w * h * (first[i] + second[i]) + d * h * supply[i]),
            );
            (end, h * (w * (jump(start) + jump(middle)) + d * jump(end)))
        }
        _ => panic!("no formulas for {method:?}"),
    }
}

/// Checks the temperatures of one output, and that the heat of each part adds up: what the held node brings, less what
/// crosses the interface, is stored in the part.
#[track_caller]
fn assert_state(mesh: &Mesh, found: &TransientTemperature, case: &str) {
    let joint = |element: usize, local: usize| found.values[mesh.elements().nodes(element)[local]];
    let (a, b) = (joint(0, 1), joint(1, 0));
    assert_element(mesh, &found.values, 0, [HELD[0], a, a, a], case);
    assert_element(mesh, &found.values, 1, [b, b, b, HELD[1]], case);
    let stored = [5.0 * (100.0 + 3.0 * (a - 300.0)), 10.0 * 3.0 * (b - 300.0)];
    let heat = &found.heat;
    let through = heat.interfaces["joint"];
    assert_close(heat.prescribed["origin"] - through, stored[0], 2000.0, &format!("{case}: lower part"));
    assert_close(heat.prescribed["tip"] + through, stored[1], 2000.0, &format!("{case}: upper part"));
    assert_close(found.stored, stored[0] + stored[1], 2000.0, &format!("{case}: stored"));
    assert_close(heat.net_flow(), found.stored, 2000.0, &format!("{case}: all heat"));
}

/// Every step against the formulas of both methods, over two intervals with different steps. The steps are long, so that
/// the methods differ from each other and from the exact solution by some kelvin.
#[test]
fn heat_through_an_interface_step_by_step() {
    let (mesh, model, capacities, loads) = transient_problem();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let intervals = [Interval { end: 10.0, steps: 2 }, Interval { end: 40.0, steps: 3 }];
    for method in [TimeMethod::TrBdf2, TimeMethod::BackwardEuler] {
        let mut outputs = Vec::new();
        problem
            .solve(Value::Uniform(300.0), &loads, &intervals, method, |output| outputs.push(output.clone()))
            .expect("valid loads");
        assert_eq!(outputs.len(), 6);
        let (mut state, mut through) = ([300.0; 2], 0.0);
        for (i, output) in outputs.iter().enumerate() {
            if i > 0 {
                let (end, jump) = step(method, if i <= 2 { 5.0 } else { 10.0 }, state);
                state = end;
                through += JOINT * jump;
            }
            let case = format!("{method:?} at {} s", output.time);
            assert_state(&mesh, output, &case);
            assert_element(&mesh, &output.values, 0, [HELD[0], state[0], state[0], state[0]], &case);
            assert_element(&mesh, &output.values, 1, [state[1], state[1], state[1], HELD[1]], &case);
            assert_close(output.heat.interfaces["joint"], through, 2000.0, &format!("{case}: interface"));
        }
    }
}

/// Exact temperatures `a` and `b` of [`transient_problem`]. With `u = T - T_∞`, `T_∞ = (350, 325)`, the equations are
/// `u' = M u` with `M = [-3/12  2/12; 2/24  -4/24]`, whose trace -5/12 and determinant 1/36 give the rates
/// `λ = 5/24 ∓ √(25/576 - 1/36) = 1/12, 1/3` in 1/s. The eigenvectors `(2/12, 3/12 - λ)` are `(1, 1)` and `(2, -1)`, so
/// the start `u = (-50, -25)` is `-100/3 (1, 1) - 25/3 (2, -1)`.
fn exact(time: f64) -> [f64; 2] {
    let (slow, fast) = (-100.0 / 3.0 * (-time / 12.0).exp(), -25.0 / 3.0 * (-time / 3.0).exp());
    [350.0 + slow + 2.0 * fast, 325.0 + slow - fast]
}

/// The derivation of [`exact`]: values at the start, and the equations by central differences, whose relative error is
/// `(δ / 3 s)² / 6` = 2e-8.
#[test]
fn exact_solution_satisfies_the_equations() {
    for (value, start) in exact(0.0).into_iter().zip([300.0, 300.0]) {
        assert!((value - start).abs() < 1e-10);
    }
    for time in [1.0, 5.0, 20.0] {
        let (before, after) = (exact(time - 1e-3), exact(time + 1e-3));
        let flows = flows(exact(time));
        for i in 0..2 {
            let rate = HEAT_CONTENT[i] * (after[i] - before[i]) / 2e-3;
            assert!((rate - flows[i]).abs() < 1e-5 * 100.0, "{rate} and {} W at {time} s", flows[i]);
        }
    }
}

/// Automatic steps with an interface. `tolerance` limits the error that a step adds at any node. TR-BDF2 does not enlarge
/// earlier errors in the norm `√(12 a² + 24 b²)`, in which an error `e` at every node is `√36 e`; an error of this size
/// at a single node is at most `√(36 / 12) e < 2 e`. So the errors of n steps add up to less than `2 n` tolerances.
#[test]
fn interface_with_automatic_steps() {
    let (mesh, model, capacities, loads) = transient_problem();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let mut outputs = Vec::new();
    let tolerance = 1e-3;
    problem
        .solve_adaptive(Value::Uniform(300.0), &loads, &[20.0, 60.0], tolerance, |output| {
            outputs.push(output.clone());
        })
        .expect("valid loads");
    assert!(outputs.len() > 3);
    for (n, output) in outputs.iter().enumerate() {
        let case = format!("after {n} steps, at {} s", output.time);
        assert_state(&mesh, output, &case);
        let [a, b] = exact(output.time);
        for (element, local, expected) in [(0, 1, a), (1, 0, b)] {
            let error = output.values[mesh.elements().nodes(element)[local]] - expected;
            assert!(error.abs() <= 2.0 * n as f64 * tolerance + 400.0 * TOLERANCE, "{case}: {error:e} K");
        }
    }
}

/// Two parts without any contact to the outside exchange heat until they are equally warm. A steady problem has no solution
/// here. With 5 and 10 J/K per node, 2400 J warm both by 2400 / 60 = 40 K, from 300 K to 340 K. The source puts them into the
/// upper part, `72 W/m³ · 1/3 m³ · 100 s`, so the `20 · 40` = 800 J of the lower part cross the joint against its normal.
///
/// The resistance between the far nodes is 2 K/W, so the difference fades with about (1/20 + 1/40) / 2 = 0.04 1/s. Each of
/// the last four steps of 2.5e5 s of the first-order method divides it by about 1e4.
#[test]
fn insulated_parts_reach_a_common_temperature() {
    let mesh = split(two_elements());
    let model = model(JOINT / AREA, []);
    let capacities = named([("lower", CAPACITY), ("upper", CAPACITY)]);
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let loads = ThermalLoads {
        sources: named([("upper", Value::Table(&[(0.0, 72.0), (100.0, 72.0), (100.0, 0.0)]))]),
        ..Default::default()
    };
    let intervals = [Interval { end: 100.0, steps: 4 }, Interval { end: 1e6, steps: 4 }];
    let mut last = None;
    problem
        .solve(Value::Uniform(300.0), &loads, &intervals, TimeMethod::BackwardEuler, |output| {
            last = Some(output.clone());
        })
        .expect("valid loads");
    let last = last.expect("outputs");
    for value in &last.values {
        assert_close(*value, 340.0, 340.0, "final temperature");
    }
    // The lower part has warmed by 40 K with 20 J/K.
    assert_close(last.heat.interfaces["joint"], -800.0, 2400.0, "interface");
    assert_close(last.stored, 2400.0, 2400.0, "stored");
}

/// The same two parts start with temperatures of their own, 300 K and 360 K, which jump at the joint. Without a source, they meet at `(20 · 300 + 40 · 360) / 60` = 340 K, and `20 · 40` = 800 J cross the joint. No function of the position
/// can describe this start, because both sides of the joint have the same position.
#[test]
fn parts_start_with_temperatures_of_their_own() {
    let mesh = split(two_elements());
    let model = model(JOINT / AREA, []);
    let capacities = constant(&named([("lower", CAPACITY), ("upper", CAPACITY)]));
    let problem = TransientConduction::new(&mesh, &model, &capacities, &SparseCholesky).expect("valid model");
    let mut initial = vec![300.0; mesh.nodes().len()];
    for &element in mesh.region("upper").expect("a region").elements() {
        mesh.elements().nodes(element).iter().for_each(|&node| initial[node] = 360.0);
    }
    let loads = ThermalLoads::default();
    let mut states = Vec::new();
    problem
        .solve(&initial, &loads, &[Interval { end: 1e6, steps: 4 }], TimeMethod::BackwardEuler, |state| {
            states.push(state.clone());
        })
        .expect("valid loads");
    for (found, expected) in states[0].values.iter().zip(&initial) {
        assert_close(*found, *expected, 340.0, "at the start");
    }
    let last = &states[4];
    last.values.iter().for_each(|&value| assert_close(value, 340.0, 340.0, "at the end"));
    assert_close(last.heat.interfaces["joint"].abs(), 800.0, 2400.0, "through the joint");
    assert_close(last.stored, 0.0, 2400.0, "stored");

    // What does not belong to the mesh is refused.
    let run = |initial: &[f64]| problem.solve_adaptive(initial, &loads, &[1.0], 0.1, |_| ()).map(|_| ());
    let count = initial.len();
    assert_eq!(run(&initial[1..]), Err(ThermalError::StateSize { expected: count, found: count - 1 }));
    initial[2] = -1.0;
    let error = run(&initial).expect_err("below absolute zero");
    assert!(matches!(error, ThermalError::InvalidValue { value: -1.0, .. }), "{error}");
}

/// A steady state stays as it is, also where it jumps at a joint. A run that continues an earlier one with a method of one step gives the same states as a run without a break.
#[test]
fn a_transient_continues_an_earlier_result() {
    let (mesh, model, capacities, loads) = transient_problem();
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
    let run = |initial: &[f64], steps: usize, loads: &ThermalLoads<'_>| {
        let mut states = Vec::new();
        let intervals = [Interval { end: 5.0 * steps as f64, steps }];
        problem
            .solve(initial, loads, &intervals, TimeMethod::BackwardEuler, |state| {
                states.push(state.values.clone())
            })
            .expect("valid loads");
        states
    };
    let steady = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let steady = steady.solve(&loads).expect("valid loads").values;
    for values in run(&steady, 3, &loads) {
        values.iter().zip(&steady).for_each(|(&a, &b)| assert_close(a, b, 400.0, "steady"));
    }
    let start = vec![300.0; mesh.nodes().len()];
    let whole = run(&start, 6, &loads);
    let first = run(&start, 2, &loads);
    let rest = run(&first[2], 4, &loads);
    for (found, expected) in rest.iter().zip(&whole[2..]) {
        found.iter().zip(expected).for_each(|(&a, &b)| assert_close(a, b, 400.0, "continued"));
    }
}

fn model_error(mesh: &Mesh, model: &ConductionModel) -> ThermalError {
    SteadyConduction::new(mesh, model, &SparseCholesky).expect_err("invalid model")
}

/// Every split surface needs a conductance, and no other one can have it.
#[test]
fn conductances_belong_to_split_surfaces() {
    let whole = Mesh::new(two_elements()).expect("valid mesh");
    let parts = split(two_elements());
    let valid = model(5.0, ["origin", "tip"]);
    let with = |name: &str, value: f64| {
        let mut model = valid.clone();
        model.conductances.insert(name.into(), value);
        model
    };
    let mut without = valid.clone();
    without.conductances.clear();

    assert!(SteadyConduction::new(&parts, &valid, &SparseCholesky).is_ok());
    assert!(SteadyConduction::new(&whole, &without, &SparseCholesky).is_ok());
    assert_eq!(model_error(&parts, &without), ThermalError::MissingConductance("joint".into()));
    assert_eq!(model_error(&whole, &valid), ThermalError::NotSplit("joint".into()));
    // Two conductances for the same faces.
    let mut data = two_elements();
    let (_, faces) = data.surfaces.iter().find(|(name, _)| name == "joint").expect("a surface").clone();
    data.surfaces.push(("cover".into(), faces));
    let both = Mesh::new(data).and_then(|mesh| mesh.split(&["cover", "joint"])).expect("valid mesh");
    let expected = ThermalError::OverlappingInterfaces { first: "cover".into(), second: "joint".into() };
    assert_eq!(model_error(&both, &with("cover", 1.0)), expected);
    // A surface on the boundary.
    assert_eq!(model_error(&parts, &with("lower_a", 5.0)), ThermalError::NotSplit("lower_a".into()));
    // Like for all other quantities, names of other groups are as unknown as misspelled ones.
    for name in ["nowhere", "origin", "lower"] {
        match model_error(&parts, &with(name, 5.0)) {
            ThermalError::UnknownName { name: found, .. } => assert_eq!(found, name),
            other => panic!("{name}: {other}"),
        }
    }
    // Transient problems check the same.
    let capacities = named([("lower", CAPACITY), ("upper", CAPACITY)]);
    let error = TransientConduction::new(&parts, &without, &constant(&capacities), &SparseCholesky).err();
    assert_eq!(error, Some(ThermalError::MissingConductance("joint".into())));
}

#[test]
fn conductances_are_zero_or_positive_and_finite() {
    let mesh = split(two_elements());
    for bad in [-5.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        match model_error(&mesh, &model(bad, ["origin", "tip"])) {
            ThermalError::Conductance { name, value } => {
                assert_eq!((name.as_str(), value.to_bits()), ("joint", bad.to_bits()));
            }
            other => panic!("{bad}: {other}"),
        }
    }
    for good in [0.0, 1e-300, 1e12] {
        let model = model(good, ["origin", "tip"]);
        assert!(SteadyConduction::new(&mesh, &model, &SparseCholesky).is_ok(), "{good} W/(m² K)");
    }
}

/// Splitting does not turn the joint into a boundary: there is still material on both sides, so it exchanges no heat with
/// the surroundings. A heat flux there has no defined side either.
#[test]
fn a_split_surface_is_no_boundary() {
    let mesh = split(two_elements());
    let mut film = model(5.0, ["origin", "tip"]);
    film.film_coefficients.insert("joint".into(), 10.0);
    assert_eq!(model_error(&mesh, &film), ThermalError::InternalSurface("joint".into()));

    let loads = ThermalLoads {
        temperatures: named([("origin", Value::Uniform(300.0)), ("tip", Value::Uniform(300.0))]),
        fluxes: named([("joint", Value::Uniform(10.0))]),
        ..Default::default()
    };
    let error = solve(&mesh, &model(5.0, ["origin", "tip"]), &loads).expect_err("no defined side");
    assert_eq!(error, ThermalError::FluxAtInterface("joint".into()));

    // Nor does it under another name of the same faces, which are split although this surface is not.
    let mut data = two_elements();
    let (_, faces) = data.surfaces.iter().find(|(name, _)| name == "joint").expect("a surface").clone();
    data.surfaces.push(("cover".into(), faces));
    let mut loads = loads;
    loads.fluxes = named([("cover", Value::Uniform(10.0))]);
    let error = solve(&split(data), &model(5.0, ["origin", "tip"]), &loads).expect_err("no defined side");
    assert_eq!(error, ThermalError::FluxAtInterface("cover".into()));
}

/// An interface holds a part only if it conducts and if the other side is held.
#[test]
fn parts_behind_insulating_interfaces_float() {
    let mesh = split(two_elements());
    let floating = |model: &ConductionModel| match model_error(&mesh, model) {
        ThermalError::Floating(region) => region,
        other => panic!("{other}"),
    };
    assert_eq!(floating(&model(0.0, ["origin"])), "upper");
    assert_eq!(floating(&model(0.0, ["tip"])), "lower");
    // Nothing holds either part, whether or not they exchange heat.
    for conductance in [0.0, 5.0] {
        assert!(["lower", "upper"].contains(&floating(&model(conductance, [])).as_str()));
    }
    let mut film = model(0.0, []);
    film.film_coefficients.insert("upper_a".into(), 10.0);
    assert_eq!(floating(&film), "lower");
    // With convection on one side and an interface that conducts, both are held, and so is each on its own.
    film.conductances.insert("joint".into(), 5.0);
    assert!(SteadyConduction::new(&mesh, &film, &SparseCholesky).is_ok());
    assert!(SteadyConduction::new(&mesh, &model(0.0, ["origin", "tip"]), &SparseCholesky).is_ok());
    // A transient problem has a solution in any case.
    let capacities = named([("lower", CAPACITY), ("upper", CAPACITY)]);
    assert!(
        TransientConduction::new(&mesh, &model(0.0, []), &constant(&capacities), &SparseCholesky).is_ok()
    );
}

/// A temperature prescribed on the interface itself holds both sides, although they do not exchange heat.
#[test]
fn a_prescribed_temperature_holds_both_sides_of_an_interface() {
    let mesh = split(two_elements());
    let model = model(0.0, ["joint", "origin"]);
    let loads = ThermalLoads {
        temperatures: named([("joint", Value::Uniform(350.0)), ("origin", Value::Uniform(300.0))]),
        ..Default::default()
    };
    let found = solve(&mesh, &model, &loads).expect("both parts are held");
    for (node, tag) in mesh.node_tags().iter().enumerate() {
        // Node 50 is the tip of the upper element, which nothing else holds.
        let expected = if *tag == 10 { 300.0 } else { 350.0 };
        assert_close(found.values[node], expected, 1.0, &format!("node {tag}"));
    }
}

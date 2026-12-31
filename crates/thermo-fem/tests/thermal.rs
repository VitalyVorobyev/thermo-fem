//! Steady conduction on one or two elements: temperatures and heat flows calculated by hand, and invalid input.

use std::collections::BTreeMap;

use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::Conductivity;
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::{
    ConductionModel, HeatBalance, SteadyConduction, SteadyTemperature, ThermalError, ThermalLoads, Value,
};

/// Precision of the direct solver with margin, relative to the largest number in the comparison.
const TOLERANCE: f64 = 1e-10;

#[track_caller]
fn assert_close(found: f64, expected: f64, scale: f64) {
    assert!((found - expected).abs() <= TOLERANCE * scale, "{found} instead of {expected}");
}

fn isotropic(value: f64) -> Conductivity {
    Conductivity::isotropic(value).expect("positive")
}

fn named<T>(pairs: impl IntoIterator<Item = (&'static str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

fn model<const K: usize, const F: usize, const P: usize>(
    conductivities: [(&'static str, f64); K],
    films: [(&'static str, f64); F],
    prescribed: [&'static str; P],
) -> ConductionModel {
    ConductionModel {
        emissivities: BTreeMap::new(),
        conductivities: named(conductivities.map(|(name, k)| (name, isotropic(k)))),
        film_coefficients: named(films),
        prescribed: prescribed.into_iter().map(str::to_owned).collect(),
        conductances: BTreeMap::new(),
    }
}

fn solve(
    mesh: &Mesh,
    model: &ConductionModel,
    loads: &ThermalLoads<'_>,
) -> Result<SteadyTemperature, ThermalError> {
    SteadyConduction::new(mesh, model, &SparseCholesky)?.solve(loads)
}

fn model_error(mesh: &Mesh, model: &ConductionModel) -> ThermalError {
    SteadyConduction::new(mesh, model, &SparseCholesky).err().expect("invalid model")
}

/// The reference tetrahedron. Node tags are ten times one plus the index.
///
/// `bottom` is its face at z = 0 (nodes 0, 1, 2), `front` at y = 0 (0, 1, 3), `side` at x = 0 (0, 2, 3), each with an
/// area of 1/2 m²; `slope` is the fourth face.
fn one_element() -> MeshData {
    let surface = |name: &str, nodes| (name.to_owned(), Triangles::Tri3(vec![nodes]));
    MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        node_tags: vec![10, 20, 30, 40],
        elements: Elements::Tet4(vec![[0, 1, 2, 3]]),
        element_tags: vec![1],
        regions: vec![("body".into(), vec![0])],
        surfaces: vec![
            surface("bottom", [0, 1, 2]),
            surface("front", [0, 1, 3]),
            surface("side", [0, 2, 3]),
            surface("slope", [1, 2, 3]),
        ],
        node_sets: vec![("top".into(), vec![3])],
    }
}

/// All four kinds of heat flow on one linear element of volume 1/6 with k = 12 W/(m K). Its conduction matrix is
/// `k / 6 [3 -1 -1 -1; -1 1 0 0; -1 0 1 0; -1 0 0 1]`, in W/K.
///
/// Prescribed at the bottom: T = 300, 310, 320 K at nodes 0, 1, 2. The flux of 60 W/m² on `side` gives 30 W, 10 W to
/// each of its nodes. The source of 240 W/m³ gives 40 W, 10 W to each node. Convection on `front` with
/// h = 24 W/(m² K) to 350 K has the matrix `h A / 12 [2 1 1; 1 2 1; 1 1 2] = [2 1 1; 1 2 1; 1 1 2]` and the load
/// `h A 350 / 3 = 1400` W per node. The equation of node 3 is
///
/// ```text
/// 2 (T - 300) + 300 + 310 + 2 T = 10 + 10 + 1400,   so T = 352.5 K.
/// ```
///
/// Convection brings `h A (350 - (300 + 310 + 352.5) / 3) = 350` W. The equations of nodes 0, 1, 2 lack -322.5, -117.5
/// and 20 W, together -420 W.
#[test]
fn one_linear_element_by_hand() {
    let mesh = Mesh::new(one_element()).expect("valid mesh");
    let model = model([("body", 12.0)], [("front", 24.0)], ["bottom"]);
    let bottom = |[x, y, _]: [f64; 3]| 300.0 + 10.0 * x + 20.0 * y;
    let loads = ThermalLoads {
        surroundings: BTreeMap::new(),
        temperatures: named([("bottom", Value::Function(&bottom))]),
        ambient: named([("front", Value::Uniform(350.0))]),
        fluxes: named([("side", Value::Uniform(60.0))]),
        sources: named([("body", Value::Uniform(240.0))]),
    };
    let found = solve(&mesh, &model, &loads).expect("valid problem");
    for (value, expected) in found.values.iter().zip([300.0, 310.0, 320.0, 352.5]) {
        assert_close(*value, expected, 350.0);
    }
    assert_eq!(found.values[..3], [300.0, 310.0, 320.0], "prescribed values are kept as they are");
    for (flows, name, expected) in [
        (&found.heat.prescribed, "bottom", -420.0),
        (&found.heat.convection, "front", 350.0),
        (&found.heat.fluxes, "side", 30.0),
        (&found.heat.sources, "body", 40.0),
    ] {
        assert_eq!(flows.keys().collect::<Vec<_>>(), [name]);
        assert_close(flows[name], expected, 420.0);
    }
    assert_close(found.heat.total_inflow(), 420.0, 420.0);
    assert!(found.heat.imbalance().abs() < 1e-9 * 420.0);

    // Flux and source where the temperature is prescribed change only the heat that holds it: 20 W/m² on the bottom
    // are 10 W. A flux on the same surface as convection adds to it.
    let mut more = loads.clone();
    more.fluxes.insert("bottom".into(), Value::Uniform(20.0));
    let with_bottom = solve(&mesh, &model, &more).expect("valid problem");
    assert_close(with_bottom.values[3], 352.5, 350.0);
    assert_close(with_bottom.heat.fluxes["bottom"], 10.0, 420.0);
    assert_close(with_bottom.heat.prescribed["bottom"], -430.0, 420.0);
    // 48 W/m² on `front` are 8 W more at node 3, which has 4 W/K.
    more.fluxes.insert("front".into(), Value::Uniform(48.0));
    let with_front = solve(&mesh, &model, &more).expect("valid problem");
    assert_close(with_front.values[3], 354.5, 350.0);
    assert_close(with_front.heat.convection["front"], 350.0 - 12.0 * 2.0 / 3.0, 420.0);
}

/// Surfaces may overlap. Each flux counts: `twice` covers `side` again, so node 3 gets (60 + 30) / 6 = 15 W through
/// its 2 W/K.
#[test]
fn fluxes_of_overlapping_surfaces_add() {
    let mut data = one_element();
    data.surfaces.push(("twice".into(), Triangles::Tri3(vec![[0, 2, 3]])));
    let mesh = Mesh::new(data).expect("valid mesh");
    let loads = ThermalLoads {
        temperatures: named([("bottom", Value::Uniform(300.0))]),
        fluxes: named([("side", Value::Uniform(60.0)), ("twice", Value::Uniform(30.0))]),
        ..Default::default()
    };
    let found = solve(&mesh, &model([("body", 12.0)], [], ["bottom"]), &loads).expect("valid problem");
    assert_close(found.values[3], 307.5, 300.0);
    assert_close(found.heat.fluxes["side"], 30.0, 45.0);
    assert_close(found.heat.fluxes["twice"], 15.0, 45.0);
    assert_close(found.heat.prescribed["bottom"], -45.0, 45.0);
}

/// Two surfaces and a node set prescribe the temperature of every node, so that nothing is left to solve. With
/// T = 300 + 100 x and k = 12, the equations of the nodes lack 2 · (-100, 100, 0, 0) W. Shared nodes count for the name
/// that comes first in the alphabet.
#[test]
fn nodes_with_several_names_count_for_the_first() {
    let field = |x: [f64; 3]| 300.0 + 100.0 * x[0];
    for (names, flows) in [(["a", "b"], [-200.0, 200.0]), (["b", "a"], [0.0, 0.0])] {
        let mut data = one_element();
        // The first name goes to `side` (nodes 0, 2, 3), the second to `bottom` (nodes 0, 1, 2).
        data.surfaces[2].0 = names[0].into();
        data.surfaces[0].0 = names[1].into();
        let mesh = Mesh::new(data).expect("valid mesh");
        let loads = ThermalLoads {
            temperatures: named(["a", "b", "top"].map(|name| (name, Value::Function(&field)))),
            ..Default::default()
        };
        let model = model([("body", 12.0)], [], ["a", "b", "top"]);
        let found = solve(&mesh, &model, &loads).expect("valid problem");
        assert_eq!(found.values, [300.0, 400.0, 300.0, 300.0]);
        for (name, expected) in names.into_iter().zip(flows) {
            assert_close(found.heat.prescribed[name], expected, 200.0);
        }
        // All nodes of the set belong to another name, which is no reason to leave it out.
        assert_close(found.heat.prescribed["top"], 0.0, 200.0);
        assert!(found.heat.imbalance().abs() < 1e-9 * 200.0);
    }
}

/// Elements 101 and 102 share the face `joint` with the node tags 20, 30, 40 and the area √3/2 m². `origin` and `tip`
/// are the nodes on both sides of it.
fn two_elements() -> MeshData {
    let surface = |name: &str, nodes| (name.to_owned(), Triangles::Tri3(nodes));
    MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0; 3]],
        node_tags: vec![10, 20, 30, 40, 50],
        elements: Elements::Tet4(vec![[0, 1, 2, 3], [1, 2, 3, 4]]),
        element_tags: vec![101, 102],
        regions: vec![("lower".into(), vec![0]), ("upper".into(), vec![1])],
        surfaces: vec![
            surface("bottom", vec![[0, 1, 2]]),
            surface("front", vec![[0, 1, 3]]),
            surface("joint", vec![[1, 2, 3]]),
            surface("mixed", vec![[1, 2, 3], [0, 1, 2]]),
            surface("both", vec![[0, 1, 2]]),
        ],
        node_sets: vec![
            ("origin".into(), vec![0]),
            ("tip".into(), vec![4]),
            ("corner".into(), vec![1]),
            ("both".into(), vec![4]),
        ],
    }
}

/// Heat released at the joint of two materials, with both far nodes at T₀. Cyclic exchange of the axes maps the body
/// to itself, so the joint has one temperature T. The gradients are (T - T₀) (1, 1, 1) in the lower element of volume
/// 1/6, and (T₀ - T) / 2 (1, 1, 1) in the upper one of volume 1/3, which gives the conductances
///
/// ```text
/// k₁ · 3 / 6 = 1 W/K for k₁ = 2,   k₂ · 3/4 / 3 = 2 W/K for k₂ = 8 W/(m K).
/// ```
///
/// With 3 K of temperature rise, q √3/2 = 9 W flow: 3 W to the origin and 6 W to the tip.
#[test]
fn flux_on_an_internal_surface_is_released_once_to_both_sides() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let model = model([("lower", 2.0), ("upper", 8.0)], [], ["origin", "tip"]);
    let loads = ThermalLoads {
        temperatures: named(["origin", "tip"].map(|name| (name, Value::Uniform(300.0)))),
        fluxes: named([("joint", Value::Uniform(18.0 / 3.0_f64.sqrt()))]),
        ..Default::default()
    };
    let found = solve(&mesh, &model, &loads).expect("valid problem");
    for (value, expected) in found.values.iter().zip([300.0, 303.0, 303.0, 303.0, 300.0]) {
        assert_close(*value, expected, 300.0);
    }
    assert_close(found.heat.fluxes["joint"], 9.0, 9.0);
    assert_close(found.heat.prescribed["origin"], -3.0, 9.0);
    assert_close(found.heat.prescribed["tip"], -6.0, 9.0);
}

#[test]
fn balance_adds_all_flows() {
    let heat = HeatBalance {
        radiation: BTreeMap::new(),
        prescribed: named([("a", -7.0), ("b", 2.0)]),
        convection: named([("a", -4.0)]),
        fluxes: named([("c", 3.0), ("d", -1.0)]),
        sources: named([("body", 8.0)]),
        interfaces: BTreeMap::new(),
    };
    assert_eq!(heat.imbalance(), 1.0);
    assert_eq!(heat.total_inflow(), 13.0);
    assert_eq!((HeatBalance::default().imbalance(), HeatBalance::default().total_inflow()), (0.0, 0.0));
}

/// Model and loads that are valid for [`two_elements`].
fn valid_model() -> ConductionModel {
    model([("lower", 2.0), ("upper", 8.0)], [("front", 5.0)], ["bottom"])
}

fn valid_loads() -> ThermalLoads<'static> {
    ThermalLoads {
        surroundings: BTreeMap::new(),
        temperatures: named([("bottom", Value::Uniform(300.0))]),
        ambient: named([("front", Value::Uniform(290.0))]),
        fluxes: named([("joint", Value::Uniform(10.0))]),
        sources: named([("upper", Value::Uniform(20.0))]),
    }
}

#[test]
fn names_of_the_model_are_checked() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    assert!(solve(&mesh, &valid_model(), &valid_loads()).is_ok());

    fn error<T>(mesh: &Mesh, change: impl FnOnce(&mut ConductionModel) -> T) -> ThermalError {
        let mut model = valid_model();
        change(&mut model);
        model_error(mesh, &model)
    }
    let unknown = |error: ThermalError, expected: &str| match error {
        ThermalError::UnknownName { name, .. } => assert_eq!(name, expected),
        other => panic!("{other}"),
    };
    let missing = error(&mesh, |m| m.conductivities.remove("upper"));
    assert_eq!(missing, ThermalError::MissingConductivity("upper".into()));
    unknown(error(&mesh, |m| m.conductivities.insert("nowhere".into(), isotropic(1.0))), "nowhere");
    // Names of another kind of group are as unknown as misspelled ones.
    unknown(error(&mesh, |m| m.conductivities.insert("bottom".into(), isotropic(1.0))), "bottom");
    unknown(error(&mesh, |m| m.film_coefficients.insert("nowhere".into(), 1.0)), "nowhere");
    unknown(error(&mesh, |m| m.film_coefficients.insert("tip".into(), 1.0)), "tip");
    unknown(error(&mesh, |m| m.prescribed.insert("nowhere".into())), "nowhere");
    unknown(error(&mesh, |m| m.prescribed.insert("lower".into())), "lower");
    let ambiguous = error(&mesh, |m| m.prescribed.insert("both".into()));
    assert_eq!(ambiguous, ThermalError::AmbiguousName("both".into()));
}

#[test]
fn film_coefficients_are_checked() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let error = |name: &str, value: f64| {
        let mut model = valid_model();
        model.film_coefficients.insert(name.into(), value);
        model_error(&mesh, &model)
    };
    for bad in [0.0, -5.0, f64::NAN, f64::INFINITY] {
        match error("front", bad) {
            ThermalError::FilmCoefficient { name, value } => {
                assert_eq!((name.as_str(), value.to_bits()), ("front", bad.to_bits()));
            }
            other => panic!("{bad}: {other}"),
        }
    }
    // One internal face is enough.
    for name in ["joint", "mixed"] {
        assert_eq!(error(name, 5.0), ThermalError::InternalSurface(name.into()));
    }
}

#[test]
fn names_in_a_load_case_are_those_of_the_model() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let model = valid_model();
    let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
    fn error<T>(
        problem: &SteadyConduction<'_>,
        change: impl FnOnce(&mut ThermalLoads<'static>) -> T,
    ) -> ThermalError {
        let mut loads = valid_loads();
        change(&mut loads);
        problem.solve(&loads).expect_err("invalid loads")
    }
    let mismatch = |error: ThermalError, expected: (&str, &str)| match error {
        ThermalError::Mismatch { name, problem, .. } => assert_eq!((name.as_str(), problem), expected),
        other => panic!("{other}"),
    };
    let (missing, extra) = ("missing in the load case", "not part of the model");
    mismatch(error(&problem, |l| l.temperatures.clear()), ("bottom", missing));
    mismatch(error(&problem, |l| l.ambient.clear()), ("front", missing));
    // These names exist in the mesh, and `front` even in the model, but for another quantity.
    let value = Value::Uniform(300.0);
    mismatch(error(&problem, |l| l.temperatures.insert("tip".into(), value)), ("tip", extra));
    mismatch(error(&problem, |l| l.temperatures.insert("front".into(), value)), ("front", extra));
    mismatch(error(&problem, |l| l.ambient.insert("bottom".into(), value)), ("bottom", extra));

    let unknown = |error: ThermalError, expected: &str| match error {
        ThermalError::UnknownName { name, .. } => assert_eq!(name, expected),
        other => panic!("{expected}: {other}"),
    };
    for name in ["nowhere", "tip", "lower"] {
        unknown(error(&problem, |l| l.fluxes.insert(name.into(), value)), name);
    }
    for name in ["nowhere", "bottom"] {
        unknown(error(&problem, |l| l.sources.insert(name.into(), value)), name);
    }
    // A case with errors leaves the problem usable.
    assert!(problem.solve(&valid_loads()).is_ok());
}

#[test]
fn values_are_checked_where_they_are_used() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let model = valid_model();
    let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
    type Quantity = for<'a, 'b> fn(&'b mut ThermalLoads<'a>) -> &'b mut BTreeMap<String, Value<'a>>;
    let quantities: [(Quantity, &str, bool); 4] = [
        (|l| &mut l.temperatures, "bottom", true),
        (|l| &mut l.ambient, "front", true),
        (|l| &mut l.fluxes, "joint", false),
        (|l| &mut l.sources, "upper", false),
    ];
    for (quantity, name, is_temperature) in quantities {
        for bad in [f64::NAN, f64::INFINITY, 0.0, -20.0] {
            // Wrong only in a part of the surface or region, which contains a node and quadrature points.
            let partly = move |x: [f64; 3]| if x[1] > 0.3 || x[2] > 0.3 { bad } else { 300.0 };
            for value in [Value::Uniform(bad), Value::Function(&partly)] {
                let mut loads = valid_loads();
                quantity(&mut loads).insert(name.into(), value);
                let result = problem.solve(&loads);
                if bad.is_finite() && !is_temperature {
                    assert!(result.is_ok(), "{name}: heat may leave the body or be zero");
                    continue;
                }
                match result {
                    Err(ThermalError::InvalidValue { name: found, value: reported, at, .. }) => {
                        assert_eq!((found.as_str(), reported.to_bits()), (name, bad.to_bits()));
                        if let Value::Function(f) = value {
                            assert_eq!(f(at).to_bits(), bad.to_bits(), "{name}: not the value at {at:?}");
                        }
                    }
                    other => panic!("{name} = {bad}: {other:?}"),
                }
            }
        }
    }
}

/// `bottom` and the node set `corner` share the node with tag 20, `bottom` and `side` an edge.
#[test]
fn shared_nodes_need_equal_temperatures() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let model = model([("lower", 2.0), ("upper", 8.0)], [], ["bottom", "corner", "front"]);
    let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let solve = |bottom, corner, front| {
        let temperatures =
            named([("bottom", Value::Uniform(bottom)), ("corner", Value::Uniform(corner)), ("front", front)]);
        problem.solve(&ThermalLoads { temperatures, ..Default::default() })
    };
    assert!(solve(300.0, 300.0, Value::Uniform(300.0)).is_ok());
    // Different away from the common edge only.
    let rising = |x: [f64; 3]| 300.0 + 50.0 * x[2];
    let found = solve(300.0, 300.0, Value::Function(&rising)).expect("equal on the edge");
    assert_eq!(found.values[..4], [300.0, 300.0, 300.0, 350.0]);

    let conflict = |result: Result<SteadyTemperature, ThermalError>| match result {
        Err(ThermalError::ConflictingTemperatures { first, second, node }) => {
            let mut names = [first, second];
            names.sort();
            (names.join(" "), node)
        }
        other => panic!("{other:?}"),
    };
    let (names, node) = conflict(solve(300.0, 301.0, Value::Uniform(300.0)));
    assert!(names.contains("corner") && node == 20, "{names} at {node}");
    let (names, node) = conflict(solve(300.0, 300.0, Value::Uniform(301.0)));
    assert!(names.contains("front") && [10, 20].contains(&node), "{names} at {node}");
    // Functions for the same field may differ by rounding, but not by more.
    assert!(solve(300.0, 300.0 * (1.0 + 1e-12), Value::Uniform(300.0)).is_ok());
    conflict(solve(300.0, 300.0 * (1.0 + 1e-7), Value::Uniform(300.0)));
    // Only at one end of the edge.
    let tilted = |x: [f64; 3]| 300.0 + 5.0 * (1.0 - x[0]);
    assert_eq!(conflict(solve(300.0, 300.0, Value::Function(&tilted))), ("bottom front".into(), 10));
}

/// Two elements in the regions `held` and `loose`, which have the nodes `common` in common. The node sets `near` and
/// `away` hold one other node of the first and the second element. `base` is a face of the first element that has only
/// a node in common with the second, `side` one that contains all common nodes, `far` one of the second.
fn two_parts(common: &[usize]) -> Mesh {
    // The second element is the mirror image of the first at the z axis or at the origin.
    let (mut nodes, second) = match common {
        // One edge: the z axis between nodes 0 and 3.
        [0, 3] => (vec![[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], [0, 4, 5, 3]),
        // One node: the origin.
        [0] => (vec![[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], [0, 4, 5, 6]),
        _ => (vec![[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0], [5.0, 0.0, 1.0]], [4, 5, 6, 7]),
    };
    let mut data = one_element();
    data.nodes.append(&mut nodes);
    data.node_tags = (1..=data.nodes.len() as u64).collect();
    data.elements = Elements::Tet4(vec![[0, 1, 2, 3], second]);
    data.element_tags = vec![1, 2];
    data.regions = vec![("held".into(), vec![0]), ("loose".into(), vec![1])];
    data.surfaces = vec![
        ("base".into(), Triangles::Tri3(vec![[1, 2, 3]])),
        ("side".into(), Triangles::Tri3(vec![[0, 2, 3]])),
        ("far".into(), Triangles::Tri3(vec![[second[1], second[2], second[3]]])),
    ];
    data.node_sets = vec![("near".into(), vec![1]), ("away".into(), vec![second[1]])];
    Mesh::new(data).expect("valid mesh")
}

/// A part without a prescribed temperature or convection of its own has no determined temperature, and a heat flux
/// into it does not change that.
///
/// This includes parts that touch another one only along an edge or at a node. Lines and points have no area, so heat
/// crosses them only with an infinite temperature gradient: the resistance of a contact of radius r grows like ln(1/r)
/// for an edge and like 1/r for a node. The shared unknown would hide this behind a temperature that depends on the
/// mesh.
#[test]
fn a_part_that_nothing_holds_is_named() {
    let conductivities = [("held", 2.0), ("loose", 8.0)];
    for common in [&[][..], &[0], &[0, 3]] {
        let mesh = two_parts(common);
        // The temperature of a surface holds only the parts whose faces lie on it.
        for model in [
            model(conductivities, [], ["near"]),
            model(conductivities, [], ["side"]),
            model(conductivities, [("base", 5.0)], []),
        ] {
            let error = model_error(&mesh, &model);
            assert_eq!(error, ThermalError::Floating("loose".into()), "common nodes {common:?}");
        }
        // Each part held on its own, one of them by convection.
        for held in
            [model(conductivities, [], ["away", "near"]), model(conductivities, [("far", 5.0)], ["side"])]
        {
            assert!(SteadyConduction::new(&mesh, &held, &SparseCholesky).is_ok(), "common nodes {common:?}");
        }
    }
    // Parts that share a face are one part.
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let conductivities = [("lower", 2.0), ("upper", 8.0)];
    assert!(SteadyConduction::new(&mesh, &model(conductivities, [], ["tip"]), &SparseCholesky).is_ok());
    let error = model_error(&mesh, &model(conductivities, [], []));
    assert!(matches!(&error, ThermalError::Floating(name) if name == "lower" || name == "upper"), "{error}");
}

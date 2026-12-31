//! Comparison with CalculiX on the same mesh, node by node.

use std::collections::HashMap;

use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, Orientation};
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::{
    ConductionModel, Interval, SteadyConduction, SteadyTemperature, ThermalLoads, TimeMethod,
    TransientConduction, Value,
};
use thermo_fem_io::read_msh;
use validation::{read_nodal, reference_path};

fn range(values: &[f64]) -> f64 {
    values.iter().fold(f64::MIN, |a, &b| a.max(b)) - values.iter().fold(f64::MAX, |a, &b| a.min(b))
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "one value per node");
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

/// Aluminium and a circuit board with its axes turned about z, heated in the board and cooled by three films.
#[test]
fn two_material_block() {
    let mesh = read_msh(reference_path("two_material_block", "mesh.msh")).expect("mesh");
    let turned =
        Orientation::from_matrix([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]).expect("rotation");
    let films = [("sink", 2500.0, 288.15), ("top", 12.0, 308.15), ("side", 40.0, 298.15)];
    let model = ConductionModel {
        conductivities: [
            ("aluminium".into(), Conductivity::isotropic(167.0).expect("positive")),
            ("board".into(), Conductivity::orthotropic([20.0, 5.0, 0.4], &turned).expect("positive")),
        ]
        .into(),
        film_coefficients: films.map(|(name, film, _)| (name.into(), film)).into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        ambient: films.map(|(name, _, ambient)| (name.into(), Value::Uniform(ambient))).into(),
        sources: [("board".into(), Value::Uniform(6e5))].into(),
        ..Default::default()
    };
    let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let result = problem.solve(&loads).expect("solvable");

    let reference: HashMap<_, _> = read_nodal("two_material_block")
        .expect("reference")
        .into_iter()
        .map(|record| (record.node, record.temperature.expect("a temperature")))
        .collect();
    assert_eq!(reference.len(), mesh.nodes().len());
    let expected: Vec<_> = mesh.node_tags().iter().map(|tag| reference[tag]).collect();
    let deviation = largest_difference(&result.values, &expected) / range(&expected);
    println!("deviation {deviation:.2e} of the temperature range");
    // CalculiX integrates films with 3 points per face, which alone makes a difference of 2.2e-5.
    assert!(deviation <= 1e-4, "{deviation:e}");

    // The board fills 0.05 x 0.05 x 0.012 m³.
    assert!((result.heat.sources["board"] / 18.0 - 1.0).abs() <= 1e-12);
    assert!(result.heat.imbalance().abs() <= 1e-9 * result.heat.total_inflow());
}

/// Module of resin with a source, on a panel of aluminium that radiates to a cold sky. The module radiates to the room, and its
/// top also has convection. No temperature is prescribed: the panel reaches about 432 K.
///
/// CalculiX integrates radiation, like films, with 3 points per face, `(1/6, 1/6)`, `(2/3, 1/6)` and `(1/6, 2/3)`. This is not exact for
/// `T⁴ N`. A separate program agrees with CalculiX to 2.2e-7 with this rule, the rounding of the output, and to 5.5e-5 with
/// exact integrals of convection and radiation. With 10790 instead of 4919 nodes, 2.7e-5 remain. An emissivity that is wrong by 1 %
/// changes the temperature by 1.1e-2 of the range on the panel, and by 2.6e-3 on the sides of the module.
#[test]
fn radiating_module() {
    const CASE: &str = "radiating_module";
    let mesh = read_msh(reference_path(CASE, "mesh.msh")).expect("mesh");
    let radiating = [("sky", 0.85, 80.0), ("top", 0.9, 293.15), ("sides", 0.6, 320.0)];
    let model = ConductionModel {
        conductivities: [("panel", 167.0), ("module", 0.8)]
            .map(|(name, k)| (name.into(), Conductivity::isotropic(k).expect("positive")))
            .into(),
        film_coefficients: [("top".into(), 12.0)].into(),
        emissivities: radiating.map(|(name, emissivity, _)| (name.into(), emissivity)).into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        ambient: [("top".into(), Value::Uniform(298.15))].into(),
        surroundings: radiating.map(|(name, _, t)| (name.into(), Value::Uniform(t))).into(),
        sources: [("module".into(), Value::Uniform(1.6e6))].into(),
        ..Default::default()
    };
    let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let result = problem.solve(&loads).expect("solvable");

    let reference: HashMap<_, _> = read_nodal(CASE)
        .expect("reference")
        .into_iter()
        .map(|record| (record.node, record.temperature.expect("a temperature")))
        .collect();
    assert_eq!(reference.len(), mesh.nodes().len());
    let expected: Vec<_> = mesh.node_tags().iter().map(|tag| reference[tag]).collect();
    let deviation = largest_difference(&result.values, &expected) / range(&expected);
    println!("deviation {deviation:.2e} of the temperature range {:.1} K", range(&expected));
    assert!(deviation <= 1e-4, "{deviation:e}");

    // The module fills 20 x 16 x 12 mm³.
    assert!((result.heat.sources["module"] / 6.144 - 1.0).abs() <= 1e-12);
    assert!(result.heat.imbalance().abs() <= 1e-9 * result.heat.total_inflow());
    // Two thirds of the heat leave through the panel. These flows follow from the reference with 3 points per face, whose error is
    // below 3e-6 of each flow.
    for (name, heat) in [("sky", -4.027935), ("top", -0.823504), ("sides", -0.554595)] {
        assert!((result.heat.radiation[name] / heat - 1.0).abs() <= 1e-4, "{:?}", result.heat);
    }
    assert!((result.heat.convection["top"] / -0.737966 - 1.0).abs() <= 1e-4, "{:?}", result.heat);
}

/// Module, steel base and aluminium upright that warm up from 295.15 K. The module has full power for 600 s and less
/// after that; the radiation absorbed by the upright grows during the first 60 s.
#[test]
fn warmup_assembly() {
    const CASE: &str = "warmup_assembly";
    /// Output times in s. The source jumps at the fifth, and the flux has a kink at the third.
    const ENDS: [f64; 7] = [5.0, 20.0, 60.0, 200.0, 600.0, 800.0, 2400.0];
    /// Largest deviations relative to the temperature range at the same time. CalculiX integrates the heat capacity of an
    /// element with 4 points. At 5 s the temperature still changes steeply inside the elements of the module, and this
    /// rule alone makes a difference of 8.1e-4 on this mesh. It fades with time, to 4.0e-5 at 20 s and 1e-5 at 60 s. The
    /// 3 points per face for films add at most 1.4e-5, and the error in time of the reference is at most 6e-5, at the
    /// last output. From 20 s on, the usual tolerance for equal meshes therefore applies.
    const TOLERANCES: [f64; 7] = [1e-3, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4];

    let mesh = read_msh(reference_path(CASE, "mesh.msh")).expect("mesh");
    let films = [("mount", 150.0, 290.15), ("air", 25.0, 298.15)];
    let model = ConductionModel {
        conductivities: [("base", 15.0), ("upright", 167.0), ("module", 2.0)]
            .map(|(name, k)| (name.into(), Conductivity::isotropic(k).expect("positive")))
            .into(),
        film_coefficients: films.map(|(name, film, _)| (name.into(), film)).into(),
        ..Default::default()
    };
    // Density times specific heat in J/(m³ K).
    let capacities = [("base", 8000.0 * 500.0), ("upright", 2700.0 * 900.0), ("module", 1850.0 * 1000.0)]
        .map(|(name, capacity)| (name.into(), capacity))
        .into();
    let loads = ThermalLoads {
        ambient: films.map(|(name, _, ambient)| (name.into(), Value::Uniform(ambient))).into(),
        fluxes: [("lit".into(), Value::Table(&[(0.0, 0.0), (60.0, 5000.0)]))].into(),
        sources: [("module".into(), Value::Table(&[(600.0, 1e7), (600.0, 3e6)]))].into(),
        ..Default::default()
    };
    let problem = TransientConduction::new(&mesh, &model, &capacities, &SparseCholesky).expect("valid model");
    // States at the output times, with the same number of steps before each.
    let integrate = &|steps: usize| {
        let intervals = ENDS.map(|end| Interval { end, steps });
        let mut states = Vec::new();
        problem
            .solve(Value::Uniform(295.15), &loads, &intervals, TimeMethod::TrBdf2, |state| {
                states.push(state.clone());
            })
            .expect("solvable");
        let states: Vec<_> = states.into_iter().skip(steps).step_by(steps).collect();
        assert_eq!(states.len(), ENDS.len());
        states
    };
    // At the same time, because the finest run takes longer than the others together.
    let [coarse, medium, fine] = std::thread::scope(|scope| {
        [16, 32, 64]
            .map(|steps| scope.spawn(move || integrate(steps)))
            .map(|run| run.join().expect("solvable"))
    });

    let records = read_nodal(CASE).expect("reference");
    assert_eq!(records.len(), ENDS.len() * mesh.nodes().len());
    let reference: HashMap<_, _> = records
        .iter()
        .map(|record| ((record.time.to_bits(), record.node), record.temperature.expect("a temperature")))
        .collect();

    for (i, (end, tolerance)) in ENDS.into_iter().zip(TOLERANCES).enumerate() {
        let expected: Vec<_> = mesh.node_tags().iter().map(|&tag| reference[&(end.to_bits(), tag)]).collect();
        let range = range(&expected);
        let state = &fine[i];
        assert!((state.time / end - 1.0).abs() <= 1e-12);
        let deviation = largest_difference(&state.values, &expected) / range;
        let changes = [(&coarse, &medium), (&medium, &fine)]
            .map(|(a, b)| largest_difference(&a[i].values, &b[i].values) / range);
        println!("{end} s: deviation {deviation:.1e}, changes {:.1e} and {:.1e}", changes[0], changes[1]);
        assert!(deviation <= tolerance, "{end} s: {deviation:e}");
        // A second-order method gains a factor of 4 with each halving, so the error that remains is a third of the
        // last change: about 1e-5 at most, a tenth of the strictest tolerance.
        assert!(changes[1] <= 3.5e-5, "{end} s: {:e}", changes[1]);
        assert!((3.4..4.6).contains(&(changes[0] / changes[1])), "{end} s: {changes:?}");

        // Heat supplied so far: 1e7 and later 3e6 W/m³ in 14 x 18 x 4 mm³, and 5000 W/m² on 30 x 24 mm² after the ramp.
        let source = 1.008e-6 * (1e7 * end.min(600.0) + 3e6 * (end - 600.0).max(0.0));
        let flux = 3.6 * if end < 60.0 { end * end / 120.0 } else { end - 30.0 };
        assert!((state.heat.sources["module"] / source - 1.0).abs() <= 1e-10);
        assert!((state.heat.fluxes["lit"] / flux - 1.0).abs() <= 1e-10);
        // The sum of all heat flows is the heat stored. Rounding is small compared with the heat supplied.
        assert!((state.heat.imbalance() - state.stored).abs() <= 1e-10 * (source + flux));
    }
}

/// Ceramic module with a source on a panel of aluminium that passes from sun to shadow: the surroundings of the panel warm up from 280 K to 400 K within
/// 300 s, stay there until 1000 s, and jump to 80 K. The top of the module radiates to a room and has convection.
///
/// Largest deviations from CalculiX at the output times, relative to the range of the temperature at the same time, for the given steps in the five intervals.
///
/// CalculiX uses backward Euler, loads at the end of an increment, 4 points for the heat capacity and 3 points for each radiating face. A separate program with these rules and the
/// same increments and extrapolation agrees with the reference to 5.1e-6, the rounding of the output. It gives the influence of each difference:
/// - The error in time that remains in the reference is at most 5.1e-5. Backward Euler with twice the increments alone would leave 9.4e-3.
/// - The 4 points for the capacity make 1.2e-4 after 60 s, 7e-5 after 300 s, and less later. With 2741 instead of 1619 nodes, 5.7e-5 remain at 60 s.
/// - The 3 points for radiation and convection make 1.6e-6, because each radiating face has a nearly uniform temperature.
///
/// An emissivity that is wrong by 1 % changes the temperature by 2.3e-4 of the range after 60 s and by 5.5e-3 to 5.3e-2 later.
fn orbiting_module(steps: [usize; 5]) -> [f64; 5] {
    const CASE: &str = "orbiting_module";
    const ENDS: [f64; 5] = [60.0, 300.0, 1000.0, 1060.0, 2000.0];
    let mesh = read_msh(reference_path(CASE, "mesh.msh")).expect("mesh");
    let model = ConductionModel {
        conductivities: [("panel", 167.0), ("module", 4.0)]
            .map(|(name, k)| (name.into(), Conductivity::isotropic(k).expect("positive")))
            .into(),
        film_coefficients: [("top".into(), 12.0)].into(),
        emissivities: [("sky".into(), 0.85), ("top".into(), 0.9)].into(),
        ..Default::default()
    };
    let capacities = [("panel".into(), 2700.0 * 900.0), ("module".into(), 4000.0 * 1000.0)].into();
    let sky = [(0.0, 280.0), (300.0, 400.0), (1000.0, 400.0), (1000.0, 80.0)];
    let loads = ThermalLoads {
        ambient: [("top".into(), Value::Uniform(298.15))].into(),
        surroundings: [("sky".into(), Value::Table(&sky)), ("top".into(), Value::Uniform(280.0))].into(),
        sources: [("module".into(), Value::Uniform(1.5e6))].into(),
        ..Default::default()
    };
    let problem = TransientConduction::new(&mesh, &model, &capacities, &SparseCholesky).expect("valid model");
    let intervals: Vec<_> = ENDS.into_iter().zip(steps).map(|(end, steps)| Interval { end, steps }).collect();
    let mut states = Vec::new();
    problem
        .solve(Value::Uniform(293.15), &loads, &intervals, TimeMethod::TrBdf2, |state| {
            if ENDS.contains(&state.time) {
                states.push(state.clone());
            }
        })
        .expect("solvable");
    assert_eq!(states.len(), ENDS.len(), "every end is met exactly");

    let records = read_nodal(CASE).expect("reference");
    assert_eq!(records.len(), ENDS.len() * mesh.nodes().len());
    let reference: HashMap<_, _> = records
        .iter()
        .map(|record| ((record.time.to_bits(), record.node), record.temperature.expect("a temperature")))
        .collect();
    std::array::from_fn(|i| {
        let state = &states[i];
        let tags = mesh.node_tags().iter();
        let expected: Vec<_> = tags.map(|&tag| reference[&(ENDS[i].to_bits(), tag)]).collect();
        // The module fills 20 x 16 x 10 mm³. More heat passes through the panel than stays.
        let supplied = 4.8 * ENDS[i];
        assert!((state.heat.sources["module"] / supplied - 1.0).abs() <= 1e-10, "{:?}", state.heat);
        assert!((state.heat.imbalance() - state.stored).abs() <= 1e-9 * supplied, "{:?}", state.heat);
        largest_difference(&state.values, &expected) / range(&expected)
    })
}

/// A few steps in each interval. The error of the steps is at most 4e-4 of the range here, from the changes between runs with more steps, so the limit for
/// changing temperatures applies.
#[test]
fn orbiting_module_with_few_steps() {
    let deviations = orbiting_module([10, 15, 30, 15, 15]);
    assert!(deviations.iter().all(|&d| d <= 1e-3), "{deviations:?}");
}

/// With steps that leave an error in time of at most 2.5e-5, the sum of the differences above is 2e-4 after 60 s and 1e-4 later. In the separate program, exact integrals
/// and the same steps give 1.6e-4, 5.9e-5, 7.0e-5, 7.9e-5 and 3.4e-5.
#[test]
#[ignore = "slow: 340 nonlinear steps"]
fn orbiting_module_with_many_steps() {
    const TOLERANCES: [f64; 5] = [2e-4, 1e-4, 1e-4, 1e-4, 1e-4];
    let deviations = orbiting_module([40, 60, 120, 60, 60]);
    assert!(deviations.iter().zip(TOLERANCES).all(|(&d, limit)| d <= limit), "{deviations:?}");
}

/// The mesh of `pressed_module`, and the meshes derived from it.
struct PressedModule {
    mesh: Mesh,
}

impl PressedModule {
    const CASE: &str = "pressed_module";
    /// Height of the joint and thickness of the layer in m.
    const JOINT: f64 = 0.008;
    const THICKNESS: f64 = 1e-4;
    /// In W/(m² K).
    const CONDUCTANCE: f64 = 2000.0;

    fn read() -> Self {
        Self { mesh: read_msh(reference_path(Self::CASE, "mesh.msh")).expect("mesh") }
    }

    /// Nodes with the layer `factor` times as thick; what lies above it moves along.
    fn nodes(&self, factor: f64) -> Vec<[f64; 3]> {
        let top = Self::JOINT + Self::THICKNESS;
        let height = |z: f64| {
            if z <= Self::JOINT + 1e-9 {
                z
            } else if z < top - 1e-9 {
                Self::JOINT + factor * (z - Self::JOINT)
            } else {
                z + (factor - 1.0) * Self::THICKNESS
            }
        };
        self.mesh.nodes().iter().map(|&[x, y, z]| [x, y, height(z)]).collect()
    }

    /// A mesh of the elements of `regions` in the order of the file, with the given nodes, some of which are `replaced` by
    /// others.
    fn build(&self, nodes: &[[f64; 3]], regions: &[&str], replaced: &HashMap<usize, usize>) -> Mesh {
        let Elements::Tet10(all) = self.mesh.elements() else { panic!("quadratic elements") };
        let kept: Vec<_> = (0..all.len())
            .filter(|&e| regions.contains(&self.mesh.regions()[self.mesh.element_regions()[e]].name()))
            .collect();
        let mut index = HashMap::new();
        let mut used = Vec::new();
        let mut number = |n: usize| {
            let n = *replaced.get(&n).unwrap_or(&n);
            *index.entry(n).or_insert_with(|| {
                used.push(n);
                used.len() - 1
            })
        };
        let elements = kept.iter().map(|&e| all[e].map(&mut number)).collect();
        let surfaces = ["cold", "lit", "seat"].map(|name| {
            let facets = self.mesh.surface(name).expect("surface").facets();
            let triangle = |face| {
                let mut nodes = self.mesh.face_nodes(face).map(&mut number);
                std::array::from_fn(|_| nodes.next().expect("six nodes"))
            };
            (name.to_owned(), Triangles::Tri6(facets.iter().map(|f| f.face).map(triangle).collect()))
        });
        let data = MeshData {
            nodes: used.iter().map(|&n| nodes[n]).collect(),
            node_tags: used.iter().map(|&n| self.mesh.node_tags()[n]).collect(),
            elements: Elements::Tet10(elements),
            element_tags: kept.iter().map(|&e| self.mesh.element_tags()[e]).collect(),
            regions: regions
                .iter()
                .map(|&name| {
                    let of_region =
                        |&i: &usize| self.mesh.regions()[self.mesh.element_regions()[kept[i]]].name() == name;
                    (name.to_owned(), (0..kept.len()).filter(of_region).collect())
                })
                .collect(),
            surfaces: surfaces.into(),
            node_sets: Vec::new(),
        };
        Mesh::new(data).expect("valid mesh")
    }

    fn solve(mesh: &Mesh, layer: Option<f64>, conductance: Option<f64>) -> SteadyTemperature {
        let materials = [("base", Some(15.0)), ("module", Some(50.0)), ("layer", layer)];
        let model = ConductionModel {
            conductivities: materials
                .into_iter()
                .filter_map(|(name, k)| Some((name.into(), Conductivity::isotropic(k?).expect("positive"))))
                .collect(),
            conductances: conductance.map(|h| ("seat".to_owned(), h)).into_iter().collect(),
            prescribed: ["cold".to_owned()].into(),
            ..Default::default()
        };
        let loads = ThermalLoads {
            temperatures: [("cold".into(), Value::Uniform(293.15))].into(),
            fluxes: [("lit".into(), Value::Uniform(2e4))].into(),
            sources: [("module".into(), Value::Uniform(1e6))].into(),
            ..Default::default()
        };
        let problem = SteadyConduction::new(mesh, &model, &SparseCholesky).expect("valid model");
        problem.solve(&loads).expect("solvable")
    }

    /// Temperatures of base and module, element by element, with the joint as a layer `factor` times as thick that keeps
    /// its conductance.
    fn with_layer(&self, factor: f64) -> Vec<f64> {
        let mesh = self.build(&self.nodes(factor), &["base", "module", "layer"], &HashMap::new());
        let conductivity = Self::CONDUCTANCE * factor * Self::THICKNESS;
        let found = Self::solve(&mesh, Some(conductivity), None);
        let solid = |&e: &usize| mesh.regions()[mesh.element_regions()[e]].name() != "layer";
        let elements = (0..mesh.elements().len()).filter(solid);
        elements.flat_map(|e| mesh.elements().nodes(e).iter().map(|&n| found.values[n])).collect()
    }

    /// The same temperatures with an interface instead of the layer, and the heat through it.
    fn with_interface(&self) -> (Vec<f64>, f64) {
        // The nodes of the module at the joint are replaced by those of the base below them.
        let place = |n: usize| [0, 1].map(|d| (self.mesh.nodes()[n][d] * 1e8).round() as i64);
        let at_height = |z: f64| {
            (0..self.mesh.nodes().len()).filter(move |&n| (self.mesh.nodes()[n][2] - z).abs() < 1e-9)
        };
        let below: HashMap<_, _> = at_height(Self::JOINT).map(|n| (place(n), n)).collect();
        let replaced = at_height(Self::JOINT + Self::THICKNESS).map(|n| (n, below[&place(n)])).collect();
        let whole = self.build(&self.nodes(0.0), &["base", "module"], &replaced);
        let mesh = whole.split(&["seat"]).expect("internal surface");
        let found = Self::solve(&mesh, None, Some(Self::CONDUCTANCE));
        let elements = 0..mesh.elements().len();
        let values =
            elements.flat_map(|e| mesh.elements().nodes(e).iter().map(|&n| found.values[n])).collect();
        (values, found.heat.interfaces["seat"])
    }

    /// Temperatures of CalculiX in the same order, for the committed mesh with the layer.
    fn reference(&self) -> Vec<f64> {
        let temperatures: HashMap<_, _> = read_nodal(Self::CASE)
            .expect("reference")
            .into_iter()
            .map(|record| (record.node, record.temperature.expect("a temperature")))
            .collect();
        let mesh = self.build(&self.nodes(1.0), &["base", "module"], &HashMap::new());
        (0..mesh.elements().len())
            .flat_map(|e| mesh.elements().nodes(e).iter().map(|&n| temperatures[&mesh.node_tags()[n]]))
            .collect()
    }
}

/// A module pressed on a base, once with an interface and once, in CalculiX, with a layer of 0.1 mm of the conductivity
/// `h_c t` = 0.2 W/(m K) between them. Below the module, the temperature of the base varies by 16 K, and the flux with it.
///
/// Base and module have the same elements in both models, so that two differences remain:
/// - The layer also conducts along the joint, with `h_c t²`. This part vanishes with the square of the thickness. It
///   is measured here with layers that are 4, 2 and 1 times as thick, solved without interface on the same mesh.
/// - The temperature inside a layer element is quadratic. It cannot follow a jump that is quadratic along the face and grows
///   through the thickness, while the interface can. This part does not depend on the thickness, and decreases with the size
///   of the elements: from 2.2e-4 of the temperature range over 1.1e-4 to 0.8e-4 for elements of 3.5, 2.5 and 1.8 mm at
///   the joint, measured with a separate program and CalculiX.
///
/// Together they are 1.15e-4 on this mesh, far below the limit of 1e-3. A conductance that is wrong by 1 % changes the
/// module by 0.1 K, or 1.9e-3 of the range.
#[test]
fn pressed_module() {
    let module = PressedModule::read();
    let expected = module.reference();
    let range = range(&expected);
    let layers = [4.0, 2.0, 1.0].map(|factor| module.with_layer(factor));

    // The same mesh and model as in CalculiX.
    let parity = largest_difference(&layers[2], &expected) / range;
    println!("layer: deviation {parity:.2e} of the temperature range");
    assert!(parity <= 1e-4, "{parity:e}");

    let (found, heat) = module.with_interface();
    let deviation = largest_difference(&found, &expected) / range;
    let changes = [0, 1].map(|i| largest_difference(&layers[i], &layers[i + 1]) / range);
    println!("interface: deviation {deviation:.2e}, changes with the thickness {changes:?}");
    assert!(deviation <= 1e-3, "{deviation:e}");
    // Second order: halving the thickness divides its influence by 4, and a third of the last change is what remains of
    // it in the reference.
    assert!((3.4..4.6).contains(&(changes[0] / changes[1])), "{changes:?}");
    assert!(changes[1] / 3.0 <= 1e-4, "{changes:?}");

    // The module receives 6.08 W, which leave through the joint, against the normal of the base.
    assert!((heat / -6.08 - 1.0).abs() <= 1e-9, "{heat} W");
}

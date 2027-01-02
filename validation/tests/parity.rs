//! Comparison with CalculiX on the same mesh, node by node.

use std::collections::BTreeMap;
use std::collections::HashMap;

use thermo_fem::elastic::{ElasticJoint, ElasticLoads, ElasticModel, Elastostatics, Support, VectorValue};
use thermo_fem::enclosure::Enclosure;
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{
    Conductivity, Elasticity, EngineeringConstants, Expansion, HeatCapacity, Orientation,
};
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::{
    ConductionModel, Interval, SteadyConduction, SteadyTemperature, ThermalLoads, TimeMethod,
    TransientConduction, Value,
};
use thermo_fem_io::read_msh;
use validation::{read_nodal, reference_path};

/// Heat capacities in J/(m³ K) that do not depend on the temperature.
fn constant(values: &BTreeMap<String, f64>) -> BTreeMap<String, HeatCapacity> {
    values
        .iter()
        .map(|(name, &value)| (name.clone(), HeatCapacity::constant(value).expect("positive")))
        .collect()
}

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
    assert!(result.heat.net_flow().abs() <= 1e-9 * result.heat.total_inflow());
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
    assert!(result.heat.net_flow().abs() <= 1e-9 * result.heat.total_inflow());
    // Two thirds of the heat leave through the panel. These flows follow from the reference with 3 points per face, whose error is
    // below 3e-6 of each flow.
    for (name, heat) in [("sky", -4.027935), ("top", -0.823504), ("sides", -0.554595)] {
        assert!((result.heat.radiation[name] / heat - 1.0).abs() <= 1e-4, "{:?}", result.heat);
    }
    assert!((result.heat.convection["top"] / -0.737966 - 1.0).abs() <= 1e-4, "{:?}", result.heat);
}

/// Chip on a board under a lid. Radiation in the closed cavity between them carries 0.2 W of the 2.24 W. Without it, temperatures would differ by 9 % of their range, and by 0.3 % without the shadow of the chip.
///
/// The view factors of CalculiX are approximate. A separate program with exact ones differs from the reference by 8.4e-4 of the temperature range, and by 1.3e-7 with the view factors and rules of
/// CalculiX, so these are the only cause (`docs/VERIFICATION.md`). The view factors here may be wrong by 1e-3, which adds up to 9e-5. This makes 9.3e-4 together.
///
/// The results of the separate program are the stricter reference, as far as view factors within 1e-3 allow: 1e-4 of the range and 1e-3 of the heat of the chip. It has exact factors from 112 points of each face to all
/// other faces. Four times as many points change the temperatures by 3e-7 of the range.
#[test]
fn covered_chip() {
    const CASE: &str = "covered_chip";
    /// Corners of the chip, the board and the lid, inside and outside, with temperatures in K.
    const CORNERS: [([f64; 3], f64); 7] = [
        ([0.014, 0.012, 0.006], 440.7497),
        ([0.014, 0.012, 0.002], 431.4813),
        ([0.0, 0.0, 0.0], 314.1762),
        ([0.038, 0.03, 0.01], 319.1213),
        ([0.008, 0.006, 0.012], 326.1838),
        ([0.04, 0.032, 0.002], 317.5170),
        ([0.05, 0.04, 0.0], 306.6019),
    ];
    let mesh = read_msh(reference_path(CASE, "mesh.msh")).expect("mesh");
    let films = ["base", "lid_top"];
    let cavity = Enclosure::closed([("lid_inside", 0.3), ("chip_faces", 0.8), ("board_inside", 0.9)]);
    let model = ConductionModel {
        conductivities: [("board", 1.0), ("chip", 20.0), ("lid", 15.0)]
            .map(|(name, k)| (name.into(), Conductivity::isotropic(k).expect("positive")))
            .into(),
        film_coefficients: films.map(|name| (name.into(), 30.0)).into(),
        enclosures: [("cavity".into(), cavity)].into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        ambient: films.map(|name| (name.into(), Value::Uniform(300.0))).into(),
        sources: [("chip".into(), Value::Uniform(7e6))].into(),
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
    let range = range(&expected);
    let deviation = largest_difference(&result.values, &expected) / range;
    println!("deviation {deviation:.2e} of the temperature range {range:.1} K");
    assert!(deviation <= 1e-3, "{deviation:e}");

    for (corner, expected) in CORNERS {
        let is_here = |x: &[f64; 3]| x.iter().zip(corner).all(|(a, b)| (a - b).abs() < 1e-9);
        let node = mesh.nodes().iter().position(is_here).expect("a node at the corner");
        let error = (result.values[node] - expected) / range;
        println!("{corner:?}: {:.4} K, {error:.1e} of the range", result.values[node]);
        assert!(error.abs() <= 1e-4, "{corner:?}: {} instead of {expected} K", result.values[node]);
    }
    for (name, heat) in [("lid_inside", 0.155_818), ("chip_faces", -0.195_602), ("board_inside", 0.039_784)] {
        let found = result.heat.radiation[name];
        println!("{name}: {found:.6} W, expected {heat} W");
        assert!((found - heat).abs() <= 1e-3 * 0.1956, "{name}: {found} instead of {heat} W");
    }
    // The chip fills 10 x 8 x 4 mm³.
    assert!((result.heat.sources["chip"] / 2.24 - 1.0).abs() <= 1e-12);
    assert!(result.heat.net_flow().abs() <= 1e-9 * result.heat.total_inflow());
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
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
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
        assert!((state.heat.net_flow() - state.stored).abs() <= 1e-10 * (source + flux));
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
    let problem = TransientConduction::new(&mesh, &model, &constant(&capacities), &SparseCholesky)
        .expect("valid model");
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
        assert!((state.heat.net_flow() - state.stored).abs() <= 1e-9 * supplied, "{:?}", state.heat);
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

/// Circuit board with a chip, glued to the two rails of a housing-like part of aluminium. Conduction and elasticity are solved one after the other, each with one
/// factorization for both load cases:
/// - Operation: the chip heats, one end of the housing has a prescribed temperature, and three surfaces have convection. Only thermal strain acts. Adhesive and
///   board are free of stress at raised temperatures, so that the parts would be bent even at 20 °C.
/// - Handling: other temperatures, and in addition a pressure on the chip, a traction on the overhanging end of the board and a force on its corner, an
///   acceleration of 500 m/s², a volume force in the chip, and one support moved by 5 µm.
///
/// The supports prevent the six rigid-body motions and nothing else. One of them holds a direction at an angle to the global axes.
///
/// CalculiX integrates films with 3 points per face. A separate program agrees with its temperatures to 4.8e-7 and 1.3e-6 of the range in the two cases with this
/// rule, the rounding of the output, and to 1.07e-5 and 7.6e-6 with exact integrals. The displacement depends little on this, and agrees to 1.6e-7 and 5.9e-8.
///
/// The limit of 1e-4 is strict enough to notice each input. The mechanical loads contribute between 0.6 % (volume force) and 20 % (pressure) of the largest
/// displacement. An error of 1 % changes the displacement by 1.1e-2 or more for the expansion of the board along the axes 1 and 2, by 1.7e-4 to 2.6e-3 for its
/// moduli, and by 7e-5 to 6e-4 for its Poisson ratios. Exchanging `ν23` and `ν13` changes it by 2.5e-4, and `G23` and `G13` by 3.2e-3. A stress-free
/// temperature that is wrong by 1 K changes it by 2.2e-3 (adhesive) and 7.2e-3 (board).
#[test]
fn bonded_board() {
    const CASE: &str = "bonded_board";
    let mesh = read_msh(reference_path(CASE, "mesh.msh")).expect("mesh");
    let turned =
        Orientation::from_matrix([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]).expect("rotation");

    let conduction = ConductionModel {
        conductivities: [
            ("housing".into(), Conductivity::isotropic(167.0).expect("positive")),
            ("adhesive".into(), Conductivity::isotropic(1.0).expect("positive")),
            ("board".into(), Conductivity::orthotropic([20.0, 5.0, 0.4], &turned).expect("positive")),
            ("chip".into(), Conductivity::isotropic(25.0).expect("positive")),
        ]
        .into(),
        film_coefficients: [("underside", 60.0), ("upper", 15.0), ("lid", 15.0)]
            .map(|(name, film)| (name.into(), film))
            .into(),
        prescribed: ["cold".to_owned()].into(),
        ..Default::default()
    };
    let conduction = SteadyConduction::new(&mesh, &conduction, &SparseCholesky).expect("valid model");
    let temperature = |cold: f64, ambient: [f64; 3], source: f64| {
        let ambient = ["underside", "upper", "lid"].into_iter().zip(ambient);
        let loads = ThermalLoads {
            temperatures: [("cold".into(), Value::Uniform(cold))].into(),
            ambient: ambient.map(|(name, t)| (name.into(), Value::Uniform(t))).collect(),
            sources: [("chip".into(), Value::Uniform(source))].into(),
            ..Default::default()
        };
        let result = conduction.solve(&loads).expect("solvable");
        // The chip fills 16 x 12 x 2 mm³.
        assert!((result.heat.sources["chip"] / (source * 3.84e-7) - 1.0).abs() <= 1e-12);
        result.values
    };
    let temperatures = [
        temperature(293.15, [298.15, 308.15, 308.15], 4e6),
        temperature(283.15, [288.15, 303.15, 293.15], 1e6),
    ];

    let board = EngineeringConstants {
        young: [22e9, 19e9, 9e9],
        poisson: [0.38, 0.4, 0.15],
        shear: [2.2e9, 2.5e9, 4e9],
    };
    let along = |directions: &[[f64; 3]]| Support::along(directions).expect("independent directions");
    let model = ElasticModel {
        elasticities: [
            ("housing".into(), Elasticity::isotropic(69e9, 0.33).expect("stable")),
            ("adhesive".into(), Elasticity::isotropic(2.5e9, 0.38).expect("stable")),
            ("board".into(), Elasticity::orthotropic(&board, &turned).expect("stable")),
            ("chip".into(), Elasticity::isotropic(300e9, 0.22).expect("stable")),
        ]
        .into(),
        densities: [("housing", 2700.0), ("adhesive", 1200.0), ("board", 1850.0), ("chip", 3900.0)]
            .map(|(name, density)| (name.into(), density))
            .into(),
        expansions: [
            ("housing".into(), Expansion::isotropic(23.6e-6).expect("finite")),
            ("adhesive".into(), Expansion::isotropic(60e-6).expect("finite")),
            ("board".into(), Expansion::orthotropic([14e-6, 17e-6, 45e-6], &turned).expect("finite")),
            ("chip".into(), Expansion::isotropic(7e-6).expect("finite")),
        ]
        .into(),
        stress_free_temperatures: [
            ("housing", 293.15),
            ("adhesive", 353.15),
            ("board", 393.15),
            ("chip", 293.15),
        ]
        .map(|(name, t)| (name.into(), t))
        .into(),
        supports: [
            ("p_fixed".into(), Support::fixed()),
            ("p_guide".into(), along(&[[-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])),
            ("p_rest".into(), along(&[[0.0, 0.0, 1.0]])),
        ]
        .into(),
        ..Default::default()
    };
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let uniform = |name: &str, value| [(name.to_owned(), VectorValue::Uniform(value))].into();
    let operation = ElasticLoads { temperature: Some(&temperatures[0]), ..Default::default() };
    let handling = ElasticLoads {
        displacements: uniform("p_rest", [0.0, 0.0, 5e-6]),
        pressures: [("lid".into(), Value::Uniform(1e5))].into(),
        tractions: uniform("edge", [2e4, 1e5, -5e4]),
        forces: uniform("tip", [1.0, -2.0, -3.0]),
        body_forces: uniform("chip", [1e7, 0.0, 0.0]),
        gravity: Some([0.0, -300.0, -400.0]),
        temperature: Some(&temperatures[1]),
    };

    let records = read_nodal(CASE).expect("reference");
    assert_eq!(records.len(), 2 * mesh.nodes().len());
    // CalculiX gives the cases as steps that end at 1 and 2.
    for (time, name, loads, temperature) in
        [(1.0, "operation", operation, &temperatures[0]), (2.0, "handling", handling, &temperatures[1])]
    {
        let reference: HashMap<_, _> =
            records.iter().filter(|record| record.time == time).map(|record| (record.node, record)).collect();
        let expected: Vec<_> = mesh.node_tags().iter().map(|tag| reference[tag]).collect();

        let expected_t: Vec<_> = expected.iter().map(|r| r.temperature.expect("a temperature")).collect();
        let deviation_t = largest_difference(temperature, &expected_t) / range(&expected_t);

        let found = problem.solve(&loads).expect("solvable").values;
        let norm = |v: [f64; 3]| v.iter().map(|c| c * c).sum::<f64>().sqrt();
        let (mut difference, mut largest) = (0.0_f64, 0.0_f64);
        for (u, record) in found.iter().zip(&expected) {
            let v = record.displacement.expect("a displacement");
            difference = difference.max(norm([0, 1, 2].map(|i| u[i] - v[i])));
            largest = largest.max(norm(v));
        }
        let deviation_u = difference / largest;
        println!(
            "{name}: deviations {deviation_t:.2e} of {:.1} K and {deviation_u:.2e} of {:.1} µm",
            range(&expected_t),
            1e6 * largest
        );
        assert!(deviation_t <= 1e-4, "{name}: T {deviation_t:e}");
        assert!(deviation_u <= 1e-4, "{name}: u {deviation_u:e}");
    }
}

/// Free bracket of aluminium with a boss of steel, pushed at two faces and a corner off its centre of mass. CalculiX gets the forces of inertia as nodal loads from a separate program,
/// `inertia.py`, and supports that carry nothing. The program also removes the mean motion of the mass from the displacement. Both codes have the same elements and consistent
/// loads, so that only the solvers and the rounding of the output differ.
///
/// The accelerations are closed forms: the body consists of three cuboids, and each load acts at the centre of its face. They were evaluated with numpy.
#[test]
fn free_bracket() {
    const CASE: &str = "free_bracket";
    let mesh = read_msh(reference_path(CASE, "mesh.msh")).expect("mesh");
    let model = ElasticModel {
        elasticities: [
            ("bracket".into(), Elasticity::isotropic(70e9, 0.33).expect("stable")),
            ("boss".into(), Elasticity::isotropic(200e9, 0.28).expect("stable")),
        ]
        .into(),
        densities: [("bracket".into(), 2700.0), ("boss".into(), 7850.0)].into(),
        ..Default::default()
    };
    let loads = ElasticLoads {
        tractions: [
            ("lug".into(), VectorValue::Uniform([4e5, -1.5e5, 2e5])),
            ("pad".into(), VectorValue::Uniform([1e5, 3e5, -6e5])),
        ]
        .into(),
        forces: [("corner".into(), VectorValue::Uniform([-2.0, 3.0, 5.0]))].into(),
        ..Default::default()
    };
    let problem = Elastostatics::unsupported(&mesh, &model, &SparseCholesky).expect("valid model");
    let found = problem.solve(&loads).expect("solvable");

    let acceleration = found.acceleration.expect("a body without supports");
    assert!((acceleration.mass / 0.031_422_4 - 1.0).abs() <= 1e-9, "{} kg", acceleration.mass);
    let linear = [1_565.762_004_175, 343.703_854_575_1, -681.042_822_954_3];
    let angular = [-42_430.684_660_42, 259_338.114_067_2, 106_116.629_792_1];
    for (found, expected) in [(acceleration.linear, linear), (acceleration.angular, angular)] {
        let scale = expected.iter().fold(0.0, |max: f64, v: &f64| max.max(v.abs()));
        // The mesh file rounds coordinates to 16 digits, and the numbers above have 10.
        assert!(largest_difference(&found, &expected) <= 1e-9 * scale, "{found:?} instead of {expected:?}");
    }

    let reference: HashMap<_, _> =
        read_nodal(CASE).expect("reference").into_iter().map(|record| (record.node, record)).collect();
    assert_eq!(reference.len(), mesh.nodes().len());
    let norm = |v: [f64; 3]| v.iter().map(|c| c * c).sum::<f64>().sqrt();
    let (mut difference, mut largest) = (0.0_f64, 0.0_f64);
    for (u, tag) in found.values.iter().zip(mesh.node_tags()) {
        let v = reference[tag].displacement.expect("a displacement");
        difference = difference.max(norm([0, 1, 2].map(|i| u[i] - v[i])));
        largest = largest.max(norm(v));
    }
    let deviation = difference / largest;
    println!("deviation {deviation:.2e} of {:.3} µm", 1e6 * largest);
    assert!(deviation <= 1e-4, "{deviation:e}");
}

/// A copper block on a ceramic carrier, which is glued on an aluminium plate with an elastic joint. The block heats, one end of the plate is cold, and the three materials expand differently, so that the assembly bends.
/// The joint passes the heat through a conductance. It opens by up to 1.1 µm and closes by up to 1.6 µm, and its sides slide by up to 3.1 µm, where the largest displacement is 14.3 µm.
///
/// In CalculiX the joint is a contact of type `TIED` between faces, whose stick stiffness is the tangential one. Both are linear in both directions, without a limit of friction. CalculiX integrates
/// the product of the tractions and the test functions by a rule that is exact for quadratic functions on flat triangles, and the faces of both sides match. So the discrete equations are the same as here,
/// and what remains is rounding: the output has single precision, which resolves 3e-5 K, or 1e-6 of the temperature range, and 6e-8 of the displacement. A separate program without common code agrees with the reference to 5e-7 in T and 4e-8 in u.
///
/// The limit of 1e-4 finds small errors of the joint: 1 % in the normal stiffness changes the displacement by 7.4e-4, in the tangential one by 1.6e-3, and in the conductance by 1.1e-3.
#[test]
fn glued_carrier() {
    const CASE: &str = "glued_carrier";
    const COLD: f64 = 293.15;
    let mesh = read_msh(reference_path(CASE, "mesh.msh")).expect("mesh");
    let mesh = mesh.split(&["glue"]).expect("internal surface");

    let conduction = ConductionModel {
        conductivities: [("plate", 167.0), ("carrier", 25.0), ("block", 390.0)]
            .map(|(name, k)| (name.into(), Conductivity::isotropic(k).expect("positive")))
            .into(),
        conductances: [("glue".into(), 5000.0)].into(),
        prescribed: ["cold".to_owned()].into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: [("cold".into(), Value::Uniform(COLD))].into(),
        sources: [("block".into(), Value::Uniform(5e7))].into(),
        ..Default::default()
    };
    let conduction = SteadyConduction::new(&mesh, &conduction, &SparseCholesky).expect("valid model");
    let heat = conduction.solve(&loads).expect("solvable");
    // The block fills 10 x 8 x 3 mm³, and all of its 12 W pass through the glue.
    let through = heat.heat.interfaces["glue"];
    assert!((through.abs() / 12.0 - 1.0).abs() <= 1e-9, "{through} W");

    let along = |directions: &[[f64; 3]]| Support::along(directions).expect("independent directions");
    let materials =
        [("plate", 70e9, 0.33, 23.6e-6), ("carrier", 300e9, 0.22, 7e-6), ("block", 120e9, 0.34, 17e-6)];
    let model = ElasticModel {
        elasticities: materials
            .map(|(name, young, poisson, _)| {
                (name.into(), Elasticity::isotropic(young, poisson).expect("stable"))
            })
            .into(),
        expansions: materials
            .map(|(name, _, _, expansion)| (name.into(), Expansion::isotropic(expansion).expect("finite")))
            .into(),
        stress_free_temperatures: materials.map(|(name, ..)| (name.into(), COLD)).into(),
        supports: [
            ("p_fixed".into(), Support::fixed()),
            ("p_guide".into(), along(&[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
            ("p_rest".into(), along(&[[0.0, 0.0, 1.0]])),
        ]
        .into(),
        joints: [("glue".into(), ElasticJoint { normal: 1e12, tangential: 4e11 })].into(),
        ..Default::default()
    };
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let found = problem
        .solve(&ElasticLoads { temperature: Some(&heat.values), ..Default::default() })
        .expect("solvable");

    // A node of the joint has one record for each side, with the name of its region.
    let records = read_nodal(CASE).expect("reference");
    assert_eq!(records.len(), mesh.nodes().len());
    let reference: HashMap<_, _> =
        records.iter().map(|record| ((record.node, record.region.as_deref()), record)).collect();
    assert_eq!(reference.len(), records.len(), "every record has its own node");
    let of_node = |n: usize, region: &str| {
        let tag = mesh.node_tags()[n];
        *reference.get(&(tag, None)).unwrap_or_else(|| &reference[&(tag, Some(region))])
    };
    let norm = |v: [f64; 3]| v.iter().map(|c| c * c).sum::<f64>().sqrt();
    let mut expected_t = Vec::new();
    let (mut difference_t, mut difference_u, mut largest) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (e, &region) in mesh.element_regions().iter().enumerate() {
        for &n in mesh.elements().nodes(e) {
            let record = of_node(n, mesh.regions()[region].name());
            let t = record.temperature.expect("a temperature");
            let v = record.displacement.expect("a displacement");
            expected_t.push(t);
            difference_t = difference_t.max((heat.values[n] - t).abs());
            difference_u = difference_u.max(norm([0, 1, 2].map(|i| found.values[n][i] - v[i])));
            largest = largest.max(norm(v));
        }
    }
    let (deviation_t, deviation_u) = (difference_t / range(&expected_t), difference_u / largest);
    println!(
        "deviations {deviation_t:.2e} of {:.1} K and {deviation_u:.2e} of {:.1} µm",
        range(&expected_t),
        1e6 * largest
    );
    assert!(deviation_t <= 1e-4, "T {deviation_t:e}");
    assert!(deviation_u <= 1e-4, "u {deviation_u:e}");

    // Nothing but the glue holds the carrier and the block, and nothing loads them, so that the forces of the glue are in equilibrium. Their scale is that of the traction k u on 28 x 20 mm².
    let rest = norm(found.forces.joints["glue"]);
    assert!(rest <= 1e-10 * 1e12 * largest * 5.6e-4, "{rest} N");
}

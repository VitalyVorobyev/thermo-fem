//! Comparison with CalculiX on the same mesh, node by node.

use std::collections::HashMap;

use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, Orientation};
use thermo_fem::thermal::{
    ConductionModel, Interval, SteadyConduction, ThermalLoads, TimeMethod, TransientConduction, Value,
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

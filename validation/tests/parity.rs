//! Comparison with CalculiX on the same mesh, node by node.

use std::collections::HashMap;

use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, Orientation};
use thermo_fem::thermal::{ConductionModel, SteadyConduction, ThermalLoads, Value};
use thermo_fem_io::read_msh;
use validation::{read_nodal, reference_path};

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
    let range = |values: &[f64]| {
        values.iter().fold(f64::MIN, |a, &b| a.max(b)) - values.iter().fold(f64::MAX, |a, &b| a.min(b))
    };
    let expected: Vec<_> = mesh.node_tags().iter().map(|tag| reference[tag]).collect();
    let differences = result.values.iter().zip(&expected).map(|(found, expected)| (found - expected).abs());
    let deviation = differences.fold(0.0, f64::max) / range(&expected);
    println!("deviation {deviation:.2e} of the temperature range");
    // CalculiX integrates films with 3 points per face, which alone makes a difference of 2.2e-5.
    assert!(deviation <= 1e-4, "{deviation:e}");

    // The board fills 0.05 x 0.05 x 0.012 m³.
    assert!((result.heat.sources["board"] / 18.0 - 1.0).abs() <= 1e-12);
    assert!(result.heat.imbalance().abs() <= 1e-9 * result.heat.total_inflow());
}

//! Temperature and deformation of a circuit board glued into a housing, described in Rust.
//!
//! `cargo run --release -p thermo-fem-io --example assembly -- [mesh.msh] [result.vtu]`

#![allow(clippy::print_stdout)] // results are printed

use std::error::Error;
use std::path::{Path, PathBuf};

use thermo_fem::elastic::{ElasticLoads, ElasticModel, Elastostatics, Support};
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, Elasticity, EngineeringConstants, Expansion, Orientation};
use thermo_fem::recover::nodal_stress;
use thermo_fem::surface::SurfaceView;
use thermo_fem::thermal::{ConductionModel, SteadyConduction, ThermalLoads, Value};
use thermo_fem_io::{Field, FieldValues, read_msh, write_vtu};

const MESH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation/reference/bonded_board/mesh.msh");

// ANCHOR: models
/// What conducts heat, and where heat leaves. Materials belong to regions of the mesh, conditions to its surfaces.
fn conduction_model(board_axes: &Orientation) -> Result<ConductionModel, Box<dyn Error>> {
    Ok(ConductionModel {
        conductivities: [
            ("housing".into(), Conductivity::isotropic(167.0)?),
            ("adhesive".into(), Conductivity::isotropic(1.0)?),
            ("board".into(), Conductivity::orthotropic([20.0, 5.0, 0.4], board_axes)?),
            ("chip".into(), Conductivity::isotropic(25.0)?),
        ]
        .into(),
        film_coefficients: [("underside".into(), 60.0), ("upper".into(), 15.0), ("lid".into(), 15.0)].into(),
        prescribed: ["cold".into()].into(),
        ..Default::default()
    })
}

/// How the parts deform, and what holds them: three points that prevent all rigid motions and nothing else.
fn elastic_model(board_axes: &Orientation) -> Result<ElasticModel, Box<dyn Error>> {
    let board = EngineeringConstants {
        young: [22e9, 19e9, 9e9],
        poisson: [0.38, 0.4, 0.15], // ν23, ν13, ν12
        shear: [2.2e9, 2.5e9, 4e9], // G23, G13, G12
    };
    Ok(ElasticModel {
        elasticities: [
            ("housing".into(), Elasticity::isotropic(69e9, 0.33)?),
            ("adhesive".into(), Elasticity::isotropic(2.5e9, 0.38)?),
            ("board".into(), Elasticity::orthotropic(&board, board_axes)?),
            ("chip".into(), Elasticity::isotropic(300e9, 0.22)?),
        ]
        .into(),
        expansions: [
            ("housing".into(), Expansion::isotropic(23.6e-6)?),
            ("adhesive".into(), Expansion::isotropic(60e-6)?),
            ("board".into(), Expansion::orthotropic([14e-6, 17e-6, 45e-6], board_axes)?),
            ("chip".into(), Expansion::isotropic(7e-6)?),
        ]
        .into(),
        // The adhesive cured at 80 °C, and the board at 120 °C.
        stress_free_temperatures: [
            ("housing".into(), 293.15),
            ("adhesive".into(), 353.15),
            ("board".into(), 393.15),
            ("chip".into(), 293.15),
        ]
        .into(),
        supports: [
            ("p_fixed".into(), Support::fixed()),
            ("p_guide".into(), Support::along(&[[-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])?),
            ("p_rest".into(), Support::along(&[[0.0, 0.0, 1.0]])?),
        ]
        .into(),
        ..Default::default()
    })
}
// ANCHOR_END: models

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args_os().skip(1).map(PathBuf::from);
    let mesh = arguments.next().unwrap_or_else(|| MESH.into());
    let output = arguments.next().unwrap_or_else(|| std::env::temp_dir().join("assembly.vtu"));
    run(&mesh, &output).map(|_| ())
}

/// Returns temperature and displacement at the nodes.
fn run(mesh: &Path, output: &Path) -> Result<Solution, Box<dyn Error>> {
    // ANCHOR: solve
    let mesh = read_msh(mesh)?;
    // The columns are the material axes of the board.
    let board_axes = Orientation::from_matrix([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])?;

    // Assembles and factorizes. Every further load case takes a fraction of the time.
    let conduction = SteadyConduction::new(&mesh, &conduction_model(&board_axes)?, &SparseCholesky)?;
    let temperature = conduction.solve(&ThermalLoads {
        temperatures: [("cold".into(), Value::Uniform(293.15))].into(),
        ambient: [
            ("underside".into(), Value::Uniform(298.15)),
            ("upper".into(), Value::Uniform(308.15)),
            ("lid".into(), Value::Uniform(308.15)),
        ]
        .into(),
        sources: [("chip".into(), Value::Uniform(4e6))].into(), // W/m³
        ..Default::default()
    })?;

    let elastic = Elastostatics::new(&mesh, &elastic_model(&board_axes)?, &SparseCholesky)?;
    let displacement =
        elastic.solve(&ElasticLoads { temperature: Some(&temperature.values), ..Default::default() })?;
    // ANCHOR_END: solve

    // ANCHOR: evaluate
    let lid = SurfaceView::new(&mesh, "lid")?;
    let motion = lid.rigid_fit(&displacement.values)?;
    println!("mean temperature of the lid: {:.2} K", lid.mean(&temperature.values)?);
    println!("its centre moves by {:?} m", motion.translation);
    println!("it turns by {:?} rad", motion.rotation);
    println!("and is {:.1e} m from flat (root mean square)", motion.residual);
    println!("heat through the cold end: {:.3} W", temperature.heat.prescribed["cold"]);
    // ANCHOR_END: evaluate

    // ANCHOR: write
    let stress = nodal_stress(&mesh, &elastic.stresses(&displacement, Some(&temperature.values))?)?;
    let fields = [
        Field { name: "temperature", values: FieldValues::Scalar(&temperature.values) },
        Field { name: "displacement", values: FieldValues::Vector(&displacement.values) },
        Field { name: "stress", values: FieldValues::Stress(&stress) },
    ];
    write_vtu(output, &mesh, &fields, &[])?;
    // ANCHOR_END: write
    println!("results written to {}", output.display());
    Ok((temperature.values, displacement.values))
}

type Solution = (Vec<f64>, Vec<[f64; 3]>);

/// CalculiX solved the same problem on the same mesh.
#[test]
fn agrees_with_the_reference() {
    let output = std::env::temp_dir().join(format!("thermo-fem-assembly-{}.vtu", std::process::id()));
    let (temperature, displacement) = run(MESH.as_ref(), &output).expect("solvable");
    std::fs::remove_file(&output).expect("the result file");
    let tags = read_msh(MESH).expect("mesh").node_tags().to_vec();
    let reference = Path::new(MESH).with_file_name("nodal.csv");
    let reference = thermo_fem_io::read_nodal(reference).expect("reference");
    let reference: std::collections::HashMap<_, _> =
        reference.iter().filter(|row| row.time == 1.0).map(|row| (row.node, row)).collect();
    for ((tag, t), u) in tags.iter().zip(&temperature).zip(&displacement) {
        let row = reference[tag];
        // 1e-4 of the ranges of 32 K and 65 µm.
        assert!((t - row.temperature.expect("a temperature")).abs() <= 3.2e-3, "node {tag}: {t} K");
        let expected = row.displacement.expect("a displacement");
        assert!((0..3).all(|i| (u[i] - expected[i]).abs() <= 6.5e-9), "node {tag}: {u:?} m");
    }
}

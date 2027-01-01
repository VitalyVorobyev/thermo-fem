//! Solves the load cases of a problem file, steady or transient, and prints the highest temperature.
//!
//! `cargo run --release -p thermo-fem-io --example problem_file -- [problem.toml]`

#![allow(clippy::print_stdout)] // results are printed

use std::error::Error;

use thermo_fem::elastic::{ElasticError, Elastostatics};
use thermo_fem::linsolve::{Automatic, SparseCholesky};
use thermo_fem::thermal::{SteadyConduction, TransientConduction, Value};
use thermo_fem_io::{LoadCase, read_msh, read_problem};

const PROBLEM: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation/cases/pressed_module/problem.toml");

fn main() -> Result<(), Box<dyn Error>> {
    run(&std::env::args().nth(1).unwrap_or_else(|| PROBLEM.into())).map(|_| ())
}

/// Highest temperature in K of a case at a time in s.
type Highest = (String, f64, f64);

fn run(path: &str) -> Result<Vec<Highest>, Box<dyn Error>> {
    let mut highest = Vec::new();
    let mut show = |case: &str, time: f64, temperatures: &[f64]| {
        let largest = temperatures.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        println!("{case} at {time} s: up to {largest:.2} K");
        highest.push((case.to_owned(), time, largest));
    };

    // ANCHOR: solve
    let problem = read_problem(path)?;
    // Checks all names, and separates the parts at joints.
    let mesh = problem.prepare_mesh(read_msh(&problem.mesh)?)?;

    let elastic = problem.elastic.as_ref();
    let elastic = elastic.map(|model| Elastostatics::new(&mesh, model, &SparseCholesky)).transpose()?;
    let deform = |case: &LoadCase, temperature: Option<&[f64]>| -> Result<(), ElasticError> {
        if let Some(elastic) = &elastic {
            let displacement = elastic.solve(&case.mechanical.loads(temperature))?;
            println!("forces of the supports: {:?} N", displacement.forces.supports);
        }
        Ok(())
    };

    if let Some(transient) = &problem.transient {
        let capacities = &transient.capacities;
        let conduction = TransientConduction::new(&mesh, &problem.model, capacities, &SparseCholesky)?;
        for (name, case) in &problem.cases {
            let loads = case.loads();
            let initial = Value::Uniform(transient.initial);
            // Output times, and the times at which a load jumps.
            let ends = loads.interval_ends(&transient.output_times);
            conduction.try_solve_adaptive(initial, &loads, &ends, transient.tolerance, |state| {
                if transient.output_times.contains(&state.time) {
                    show(name, state.time, &state.values);
                    deform(case, Some(&state.values))?;
                }
                Ok::<_, Box<dyn Error>>(())
            })?;
        }
    } else if problem.has_temperature() {
        let conduction = SteadyConduction::new(&mesh, &problem.model, &Automatic::default())?;
        for (name, case) in &problem.cases {
            let temperature = conduction.solve(&case.loads())?;
            show(name, 0.0, &temperature.values);
            deform(case, Some(&temperature.values))?;
        }
    } else {
        for (_, case) in &problem.cases {
            deform(case, None)?;
        }
    }
    // ANCHOR_END: solve
    Ok(highest)
}

/// CalculiX solved the same problems on the same meshes: a warm-up, two cases with deformation, and a joint.
#[test]
fn agrees_with_the_reference() {
    // Largest deviations relative to the temperature range, as in the comparisons of whole fields, which explain the two larger ones: changes inside
    // the elements soon after the start, and the joint, which is a thin layer in the reference.
    let limits: [(&str, &[f64]); 3] = [
        ("warmup_assembly", &[1e-3, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4]),
        ("bonded_board", &[1e-4; 2]),
        ("pressed_module", &[1e-3]),
    ];
    for (case, limits) in limits {
        let validation = concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation");
        let found = run(&format!("{validation}/cases/{case}/problem.toml")).expect("solvable");
        let reference = thermo_fem_io::read_nodal(format!("{validation}/reference/{case}/nodal.csv"));
        let reference = reference.expect("reference");
        assert_eq!(found.len(), limits.len());
        for ((name, time, highest), limit) in found.iter().zip(limits) {
            // In the reference, the steady cases are steps that end at 1 and 2.
            let time = match name.as_str() {
                "operation" => 1.0,
                "handling" => 2.0,
                _ => *time,
            };
            let of_time = reference.iter().filter(|row| row.time == time);
            let values: Vec<f64> = of_time.map(|row| row.temperature.expect("a temperature")).collect();
            let largest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let smallest = values.iter().copied().fold(f64::INFINITY, f64::min);
            let deviation = (highest - largest).abs() / (largest - smallest);
            assert!(deviation <= *limit, "{case}, {name} at {time}: {deviation:e}");
        }
    }
}

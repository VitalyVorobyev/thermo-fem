//! Command-line interface for `thermo-fem`.

use std::error::Error;
use std::ffi::{OsStr, OsString};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::mesh::Mesh;
use thermo_fem::thermal::{SteadyConduction, TransientConduction, Value};
use thermo_fem_io::{
    CaseResult, Field, FieldValues, MshError, NodalRecord, Problem, ProblemError, read_msh, read_problem,
    write_collection, write_nodal, write_report, write_vtu,
};

const USAGE: &str = "\
usage: thermo-fem solve <problem.toml> [--output <directory>] [--csv]

Solves steady or transient heat conduction for every load case of a problem file.

  --output <directory>  where to write the results (default: results)
  --csv                 also write nodal.csv with the temperature of every node
  --help, --version

Results: report.json and, for each load case, <case>.vtu if the problem is steady. If it is transient,
<case>-0001.vtu and so on for each output time, and <case>.pvd to open them together in ParaView.
Files of the same name are replaced.";

fn main() -> ExitCode {
    // Paths need not be valid UTF-8, options are.
    let arguments: Vec<OsString> = std::env::args_os().skip(1).collect();
    let result = match arguments.first().and_then(|first| first.to_str()) {
        Some("--help" | "-h") => print(USAGE),
        Some("--version" | "-V") => print(concat!("thermo-fem ", env!("CARGO_PKG_VERSION"))),
        Some("solve") => solve(&arguments[1..]),
        _ => Err(USAGE.into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

/// Prints a line. A reader who does not want the rest, such as `head`, is no error.
fn print(line: &str) -> Result<(), Box<dyn Error>> {
    match writeln!(std::io::stdout(), "{line}") {
        Err(error) if error.kind() != ErrorKind::BrokenPipe => Err(error.into()),
        _ => Ok(()),
    }
}

fn is_option(argument: &OsStr) -> bool {
    argument.as_encoded_bytes().starts_with(b"--")
}

fn solve(arguments: &[OsString]) -> Result<(), Box<dyn Error>> {
    let mut arguments = arguments.iter();
    let path = match arguments.next() {
        Some(path) if !is_option(path) => Path::new(path),
        _ => return Err(USAGE.into()),
    };
    let mut output = PathBuf::from("results");
    let mut csv = false;
    while let Some(option) = arguments.next() {
        match option.to_str() {
            Some("--csv") => csv = true,
            Some("--output") => match arguments.next() {
                Some(directory) if !is_option(directory) => output = directory.into(),
                _ => return Err("--output needs a directory".into()),
            },
            _ => return Err(format!("unknown option {}\n\n{USAGE}", option.display()).into()),
        }
    }

    let problem = read_problem(path).map_err(|error| match error {
        // This one names the file itself.
        ProblemError::Io { .. } => error.to_string(),
        _ => format!("{}: {error}", path.display()),
    })?;
    let mesh = read_msh(&problem.mesh).map_err(|error| match error {
        MshError::Io { .. } => error.to_string(),
        _ => format!("{}: {error}", problem.mesh.display()),
    })?;
    problem.check_names(&mesh).map_err(|error| format!("{}: {error}", path.display()))?;
    let results = calculate(&mesh, &problem)?;
    write(&output, &mesh, &results, csv)
        .map_err(|error| format!("cannot write to {}: {error}", output.display()).into())
}

/// Solves all load cases.
fn calculate(mesh: &Mesh, problem: &Problem) -> Result<Vec<(String, CaseResult)>, Box<dyn Error>> {
    let mut results = Vec::new();
    let failed = |name: &str, error| format!("load case `{name}`: {error}");
    match &problem.transient {
        None => {
            let conduction = SteadyConduction::new(mesh, &problem.model, &SparseCholesky)?;
            for (name, case) in &problem.cases {
                let result = conduction.solve(&case.loads()).map_err(|error| failed(name, error))?;
                results.push((name.clone(), CaseResult::Steady(result)));
            }
        }
        Some(transient) => {
            let conduction =
                TransientConduction::new(mesh, &problem.model, &transient.capacities, &SparseCholesky)?;
            for (name, case) in &problem.cases {
                let mut outputs = Vec::new();
                let initial = Value::Uniform(transient.initial);
                let loads = case.loads();
                let ends = loads.interval_ends(&transient.output_times);
                // The ends of intervals are met exactly.
                let statistics = conduction
                    .solve_adaptive(initial, &loads, &ends, transient.tolerance, |state| {
                        if transient.output_times.contains(&state.time) {
                            outputs.push(state.clone());
                        }
                    })
                    .map_err(|error| failed(name, error))?;
                results.push((name.clone(), CaseResult::Transient(outputs, statistics)));
            }
        }
    }
    Ok(results)
}

/// Time in s and temperatures in K of every output. A steady state has the time 0.
fn states(result: &CaseResult) -> Vec<(f64, &[f64])> {
    match result {
        CaseResult::Steady(result) => vec![(0.0, &result.values)],
        CaseResult::Transient(outputs, _) => {
            outputs.iter().map(|state| (state.time, &state.values[..])).collect()
        }
    }
}

fn write(
    output: &Path,
    mesh: &Mesh,
    results: &[(String, CaseResult)],
    csv: bool,
) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(output)?;
    for (name, result) in results {
        let mut files = Vec::new();
        for (index, (time, values)) in states(result).into_iter().enumerate() {
            let file = match result {
                CaseResult::Steady(_) => format!("{name}.vtu"),
                CaseResult::Transient(..) => format!("{name}-{:04}.vtu", index + 1),
            };
            let temperature = Field { name: "T", values: FieldValues::Scalar(values) };
            write_vtu(output.join(&file), mesh, &[temperature], &[])?;
            files.push((time, file));
        }
        if let CaseResult::Transient(..) = result {
            write_collection(output.join(format!("{name}.pvd")), &files)?;
        }
    }
    if csv {
        let mut records = Vec::new();
        for (name, result) in results {
            for (time, values) in states(result) {
                let nodes = mesh.node_tags().iter().zip(mesh.nodes()).zip(values);
                records.extend(nodes.map(|((&node, &position), &temperature)| NodalRecord {
                    time,
                    node,
                    position,
                    temperature: Some(temperature),
                    displacement: None,
                    case: Some(name.clone()),
                    region: None,
                }));
            }
        }
        write_nodal(output.join("nodal.csv"), &records)?;
    }
    write_report(output.join("report.json"), mesh, "sparse Cholesky", results)?;
    // Last, so that all files exist whatever happens to the messages.
    for (name, result) in results {
        for (time, values) in states(result) {
            let [low, high] =
                [f64::min, f64::max].map(|f| values.iter().copied().reduce(f).unwrap_or(f64::NAN));
            let at = match result {
                CaseResult::Steady(_) => String::new(),
                CaseResult::Transient(..) => format!(" at {time} s"),
            };
            print(&format!("{name}{at}: {low:.3} to {high:.3} K"))?;
        }
    }
    print(&format!("results written to {}", output.display()))
}

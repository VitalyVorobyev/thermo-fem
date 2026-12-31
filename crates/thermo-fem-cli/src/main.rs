//! Command-line interface for `thermo-fem`.

use std::error::Error;
use std::ffi::{OsStr, OsString};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::mesh::Mesh;
use thermo_fem::thermal::{SteadyConduction, SteadyTemperature};
use thermo_fem_io::{
    Field, FieldValues, MshError, NodalRecord, ProblemError, read_msh, read_problem, write_nodal,
    write_report, write_vtu,
};

const USAGE: &str = "\
usage: thermo-fem solve <problem.toml> [--output <directory>] [--csv]

Solves steady heat conduction for every load case of a problem file.

  --output <directory>  where to write the results (default: results)
  --csv                 also write nodal.csv with the temperature of every node
  --help, --version

Results: <case>.vtu for each load case and report.json. Files of the same name are replaced.";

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
    let conduction = SteadyConduction::new(&mesh, &problem.model, &SparseCholesky)?;
    let mut results = Vec::new();
    for (name, loads) in &problem.cases {
        let result = conduction.solve(loads).map_err(|error| format!("load case `{name}`: {error}"))?;
        results.push((name.clone(), result));
    }
    write(&output, &mesh, &results, csv)
        .map_err(|error| format!("cannot write to {}: {error}", output.display()).into())
}

fn write(
    output: &Path,
    mesh: &Mesh,
    results: &[(String, SteadyTemperature)],
    csv: bool,
) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(output)?;
    for (name, result) in results {
        let temperature = Field { name: "T", values: FieldValues::Scalar(&result.values) };
        write_vtu(output.join(format!("{name}.vtu")), mesh, &[temperature], &[])?;
    }
    if csv {
        let records = results.iter().flat_map(|(name, result)| {
            let nodes = mesh.node_tags().iter().zip(mesh.nodes()).zip(&result.values);
            nodes.map(move |((&node, &position), &temperature)| NodalRecord {
                time: 0.0,
                node,
                position,
                temperature: Some(temperature),
                displacement: None,
                case: Some(name.clone()),
                region: None,
            })
        });
        write_nodal(output.join("nodal.csv"), &records.collect::<Vec<_>>())?;
    }
    write_report(output.join("report.json"), mesh, "sparse Cholesky", results)?;
    // Last, so that all files exist whatever happens to the messages.
    for (name, result) in results {
        let [low, high] =
            [f64::min, f64::max].map(|f| result.values.iter().copied().reduce(f).unwrap_or(f64::NAN));
        print(&format!("{name}: {low:.3} to {high:.3} K"))?;
    }
    print(&format!("results written to {}", output.display()))
}

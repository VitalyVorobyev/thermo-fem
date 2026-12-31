//! Command-line interface for `thermo-fem`.

use std::collections::HashMap;
use std::error::Error;
use std::ffi::{OsStr, OsString};
use std::fmt::{Display, Formatter};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::mesh::Mesh;
use thermo_fem::thermal::{SteadyConduction, ThermalError, TransientConduction, Value};
use thermo_fem_io::{
    Field, FieldValues, MshError, NodalRecord, NodalWriter, OutputReport, Problem, ProblemError, Report,
    read_msh, read_problem, write_collection, write_vtu,
};

const USAGE: &str = "\
usage: thermo-fem solve <problem.toml> [--output <directory>] [--csv]

Solves steady or transient heat conduction for every load case of a problem file.

  --output <directory>  where to write the results (default: results)
  --csv                 also write nodal.csv with the temperature of every node
  --help, --version

Results: report.json and, for each load case, <case>.vtu if the problem is steady. If it is transient,
<case>-0001.vtu and so on for each output time, and <case>.pvd to open them together in ParaView.
Files of the same name are replaced. If a load case fails, the results it reached and the other cases
are still written.";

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
            print_error(&error);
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

/// Prints an error. If nobody can read it, the exit code still tells of it, and the calculation must go on.
fn print_error(message: &impl Display) {
    let _ = writeln!(std::io::stderr(), "{message}");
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
    let joints: Vec<_> = problem.model.conductances.keys().map(String::as_str).collect();
    let mesh = mesh.split(&joints).map_err(|error| format!("{}: conductance: {error}", path.display()))?;
    calculate(&mesh, &problem, &output, csv)
}

/// For each node that shares its tag with others, the region it belongs to.
fn regions_at_joints(mesh: &Mesh) -> Vec<Option<String>> {
    let mut count = HashMap::new();
    mesh.node_tags().iter().for_each(|tag| *count.entry(tag).or_insert(0) += 1);
    let mut regions = vec![None; mesh.nodes().len()];
    for (element, &region) in mesh.element_regions().iter().enumerate() {
        for &node in mesh.elements().nodes(element) {
            if regions[node].is_none() && count[&mesh.node_tags()[node]] > 1 {
                regions[node] = Some(mesh.regions()[region].name().to_owned());
            }
        }
    }
    regions
}

/// Why a load case ended early.
enum Failure {
    /// It cannot be solved. This does not affect other cases.
    Solver(ThermalError),
    /// Its results cannot be written, and so nor can those of other cases.
    Output(Box<dyn Error>),
}

impl From<ThermalError> for Failure {
    fn from(error: ThermalError) -> Self {
        Self::Solver(error)
    }
}

impl Display for Failure {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Solver(error) => error.fmt(f),
            Self::Output(error) => error.fmt(f),
        }
    }
}

/// Solves all load cases and writes temperatures as soon as they are known. A case that fails keeps the results it has, and does
/// not stop the others.
fn calculate(mesh: &Mesh, problem: &Problem, output: &Path, csv: bool) -> Result<(), Box<dyn Error>> {
    let no_access = |error: Box<dyn Error>| format!("cannot write to {}: {error}", output.display());
    let open = || Results::create(output, mesh, problem, csv).map_err(no_access);
    let mut failed = 0;
    // At once, because an error of the output can follow.
    let mut check = |name: &str, failure: Option<Failure>| match failure {
        None => Ok(()),
        Some(Failure::Output(error)) => Err(no_access(error)),
        Some(Failure::Solver(error)) => {
            failed += 1;
            print_error(&format!("load case `{name}`: {error}"));
            Ok(())
        }
    };
    let mut results;
    match &problem.transient {
        None => {
            let conduction = SteadyConduction::new(mesh, &problem.model, &SparseCholesky)?;
            results = open()?;
            for (name, case) in &problem.cases {
                let result = conduction.solve(&case.loads()).map_err(Failure::Solver).and_then(|state| {
                    results.write(name, None, &state.values).map_err(Failure::Output)?;
                    Ok(state)
                });
                results.report.add_steady(name, result.as_ref().map_err(Failure::to_string));
                let reported = results.write_report();
                check(name, result.err())?;
                reported.map_err(no_access)?;
            }
        }
        Some(transient) => {
            let conduction =
                TransientConduction::new(mesh, &problem.model, &transient.capacities, &SparseCholesky)?;
            results = open()?;
            for (name, case) in &problem.cases {
                let initial = Value::Uniform(transient.initial);
                let loads = case.loads();
                let ends = loads.interval_ends(&transient.output_times);
                let (mut files, mut outputs) = (Vec::new(), Vec::new());
                let result: Result<_, Failure> =
                    conduction.try_solve_adaptive(initial, &loads, &ends, transient.tolerance, |state| {
                        // The ends of intervals are met exactly.
                        if transient.output_times.contains(&state.time) {
                            let number = files.len() + 1;
                            let file = results.write(name, Some((number, state.time)), &state.values);
                            files.push((state.time, file.map_err(Failure::Output)?));
                            outputs.push(OutputReport::new(state));
                        }
                        Ok(())
                    });
                // Both also after an error, for the outputs that exist.
                let listed = write_collection(output.join(format!("{name}.pvd")), &files);
                let (statistics, failure) = match result {
                    Ok(statistics) => (Ok(statistics), None),
                    Err(failure) => (Err(failure.to_string()), Some(failure)),
                };
                results.report.add_transient(name, outputs, statistics);
                let reported = results.write_report();
                check(name, failure)?;
                listed.map_err(|error| no_access(error.into()))?;
                reported.map_err(no_access)?;
            }
        }
    }
    // Last, so that all files exist whatever happens to the messages.
    for message in &results.messages {
        print(message)?;
    }
    print(&format!("results written to {}", output.display()))?;
    match failed {
        0 => Ok(()),
        _ => Err(format!("{failed} of {} load cases failed", problem.cases.len()).into()),
    }
}

/// Name of the VTU file of a load case, with the number of the output if it is transient.
fn vtu_name(case: &str, output: Option<usize>) -> String {
    match output {
        None => format!("{case}.vtu"),
        Some(number) => format!("{case}-{number:04}.vtu"),
    }
}

/// Files with the results.
struct Results<'a> {
    directory: &'a Path,
    mesh: &'a Mesh,
    /// As given by [`regions_at_joints`].
    regions: Vec<Option<String>>,
    nodal: Option<NodalWriter>,
    report: Report,
    messages: Vec<String>,
}

impl<'a> Results<'a> {
    /// Prepares the directory. Files that this run will write must not remain from an earlier one if it fails or is interrupted.
    fn create(
        directory: &'a Path,
        mesh: &'a Mesh,
        problem: &Problem,
        csv: bool,
    ) -> Result<Self, Box<dyn Error>> {
        std::fs::create_dir_all(directory)?;
        // First, so that no report describes files that are gone.
        let report = Report::new(mesh, "sparse Cholesky");
        report.write(directory.join("report.json"))?;
        for (case, _) in &problem.cases {
            let outputs = problem.transient.as_ref().map_or(0, |transient| transient.output_times.len());
            // The first two in any case, because the problem may have been of the other kind before.
            let files = [vtu_name(case, None), format!("{case}.pvd")];
            let files = files.into_iter().chain((1..=outputs).map(|number| vtu_name(case, Some(number))));
            for path in files.map(|file| directory.join(file)) {
                match std::fs::remove_file(&path) {
                    // Writing the result will report a directory of this name.
                    Err(error) if error.kind() != ErrorKind::NotFound && !path.is_dir() => {
                        return Err(format!("{}: {error}", path.display()).into());
                    }
                    _ => {}
                }
            }
        }
        let nodal = csv.then(|| NodalWriter::create(directory.join("nodal.csv"))).transpose()?;
        Ok(Self { directory, mesh, regions: regions_at_joints(mesh), nodal, report, messages: Vec::new() })
    }

    /// Writes temperatures in K. `output` is the number and the time in s of an output, and `None` for a steady state, which has
    /// the time 0 in `nodal.csv`. Returns the name of the VTU file.
    fn write(
        &mut self,
        case: &str,
        output: Option<(usize, f64)>,
        values: &[f64],
    ) -> Result<String, Box<dyn Error>> {
        let (file, time, at) = match output {
            None => (vtu_name(case, None), 0.0, String::new()),
            Some((number, time)) => (vtu_name(case, Some(number)), time, format!(" at {time} s")),
        };
        let temperature = Field { name: "T", values: FieldValues::Scalar(values) };
        write_vtu(self.directory.join(&file), self.mesh, &[temperature], &[])?;
        if let Some(nodal) = &mut self.nodal {
            let nodes = self.mesh.node_tags().iter().zip(self.mesh.nodes()).zip(values).zip(&self.regions);
            nodal.write(nodes.map(|(((&node, &position), &temperature), region)| NodalRecord {
                time,
                node,
                position,
                temperature: Some(temperature),
                displacement: None,
                case: Some(case.to_owned()),
                region: region.clone(),
            }))?;
        }
        let [low, high] = [f64::min, f64::max].map(|f| values.iter().copied().reduce(f).unwrap_or(f64::NAN));
        self.messages.push(format!("{case}{at}: {low:.3} to {high:.3} K"));
        Ok(file)
    }

    /// Writes the report on the cases so far.
    fn write_report(&self) -> Result<(), Box<dyn Error>> {
        Ok(self.report.write(self.directory.join("report.json"))?)
    }
}

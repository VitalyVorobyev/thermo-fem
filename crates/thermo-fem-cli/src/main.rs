//! Command-line interface for `thermo-fem`.

use std::error::Error;
use std::ffi::{OsStr, OsString};
use std::fmt::{Display, Formatter};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use thermo_fem::elastic::Elastostatics;
use thermo_fem::enclosure::ViewFactors;
use thermo_fem::linsolve::{Automatic, ConjugateGradients, LinearSolver, Multigrid, SparseCholesky};
use thermo_fem::mesh::{Mesh, Tie};
use thermo_fem::recover::{nodal_stress, von_mises};
use thermo_fem::thermal::{SteadyConduction, ThermalError, TransientConduction, Value};
use thermo_fem_io::{
    Deformation, Field, FieldValues, LoadCase, NodalRecord, NodalWriter, OutputReport, Problem, ProblemError,
    Report, nodal_rows, read_problem, write_collection, write_vtu,
};

const USAGE: &str = "\
usage: thermo-fem solve <problem.toml> [--output <directory>] [--csv] [--solver <name>]

Solves steady or transient heat conduction for every load case of a problem file, and the deformation and
stress by temperature and mechanical loads if the problem has supports.

  --output <directory>  where to write the results (default: results)
  --csv                 also write nodal.csv with temperature and displacement of every node
  --solver <name>       how to solve for temperature and displacement: direct, which is best for thin parts,
                        many load cases and time steps, but needs much memory for large models; iterative;
                        or automatic (default), which is direct as long as that takes less than 2 GB, or
                        8 GB for the displacement of models with nearly incompressible regions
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
    let (automatic, for_temperature, for_deformation) =
        (Automatic::default(), ConjugateGradients::default(), Multigrid::default());
    let mut solvers = Solvers { of_temperature: &automatic, of_deformation: &automatic };
    while let Some(option) = arguments.next() {
        match option.to_str() {
            Some("--csv") => csv = true,
            Some("--output") => match arguments.next() {
                Some(directory) if !is_option(directory) => output = directory.into(),
                _ => return Err("--output needs a directory".into()),
            },
            Some("--solver") => {
                solvers = match arguments.next().and_then(|name| name.to_str()) {
                    Some("automatic") => Solvers { of_temperature: &automatic, of_deformation: &automatic },
                    Some("direct") => {
                        Solvers { of_temperature: &SparseCholesky, of_deformation: &SparseCholesky }
                    }
                    Some("iterative") => {
                        Solvers { of_temperature: &for_temperature, of_deformation: &for_deformation }
                    }
                    _ => return Err("--solver needs one of automatic, direct and iterative".into()),
                }
            }
            _ => return Err(format!("unknown option {}\n\n{USAGE}", option.display()).into()),
        }
    }

    let in_problem = |error: ProblemError| match error {
        // These name the file themselves.
        ProblemError::Io { .. } | ProblemError::MeshFile { .. } => error.to_string(),
        _ => format!("{}: {error}", path.display()),
    };
    let problem = read_problem(path).map_err(in_problem)?;
    let mesh = problem.read_mesh().map_err(in_problem)?;
    let rows = csv.then(|| nodal_rows(&mesh)).transpose();
    let rows = rows.map_err(|error| {
        let files: Vec<_> = problem.meshes.iter().map(|path| path.display().to_string()).collect();
        format!("{}: {error}, or solve without --csv", files.join(", "))
    })?;
    calculate(&mesh, &problem, solvers, &output, rows)
}

struct Solvers<'a> {
    of_temperature: &'a dyn LinearSolver,
    of_deformation: &'a dyn LinearSolver,
}

/// Why a load case ended early.
enum Failure {
    /// It cannot be solved. This does not affect other cases.
    Solver(Box<dyn Error>),
    /// Its results cannot be written, and so nor can those of other cases.
    Output(Box<dyn Error>),
}

impl From<ThermalError> for Failure {
    fn from(error: ThermalError) -> Self {
        Self::Solver(error.into())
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

/// Results of elasticity in one load case.
#[derive(Clone)]
struct Deformed {
    deformation: Deformation,
    /// Stress in Pa in the order xx, yy, zz, yz, xz, xy, as mean over the points of each element.
    of_elements: Vec<[f64; 6]>,
}

/// Deformation and stress in a load case with the temperature in K at every node, or `None` if the problem has no supports.
fn deform(
    mesh: &Mesh,
    elastic: Option<&Elastostatics<'_>>,
    case: &LoadCase,
    temperature: Option<&[f64]>,
) -> Result<Option<Deformed>, Failure> {
    let solve = |elastic: &Elastostatics<'_>| -> Result<_, Box<dyn Error>> {
        let displacement = elastic.solve(&case.mechanical.loads(temperature))?;
        let stresses = elastic.stresses(&displacement, temperature)?;
        let mean = |points: &[[f64; 6]; 4]| std::array::from_fn(|c| points.iter().map(|s| 0.25 * s[c]).sum());
        let of_elements = stresses.iter().map(mean).collect();
        let stress = nodal_stress(mesh, &stresses)?;
        Ok(Deformed { deformation: Deformation { displacement, stress }, of_elements })
    };
    elastic.map(solve).transpose().map_err(Failure::Solver)
}

/// Solves all load cases and writes results as soon as they are known. A case that fails keeps the results it has, and does
/// not stop the others.
///
/// With `rows`, also writes `nodal.csv`.
fn calculate(
    mesh: &Mesh,
    problem: &Problem,
    solvers: Solvers<'_>,
    output: &Path,
    rows: Option<Rows<'_>>,
) -> Result<(), Box<dyn Error>> {
    let no_access = |error: Box<dyn Error>| format!("cannot write to {}: {error}", output.display());
    let elastic = problem.elastic.as_ref();
    let elastic = elastic.map(|model| Elastostatics::new(mesh, model, solvers.of_deformation)).transpose()?;
    let elastic = elastic.as_ref();
    let open = |of_temperature: Option<&str>| {
        let of_deformation = elastic.map(Elastostatics::solver_name);
        let solver = match (of_temperature, of_deformation) {
            (Some(of_temperature), Some(of_deformation)) if of_temperature != of_deformation => {
                format!("{of_temperature} for temperature, {of_deformation} for deformation")
            }
            (Some(name), _) | (None, Some(name)) => name.to_owned(),
            (None, None) => String::new(),
        };
        Results::create(output, mesh, problem, &solver, rows).map_err(no_access)
    };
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
            let conduction = problem
                .has_temperature()
                .then(|| SteadyConduction::new(mesh, &problem.model, solvers.of_temperature))
                .transpose()?;
            results = open(conduction.as_ref().map(SteadyConduction::solver_name))?;
            for (name, factors) in conduction.iter().flat_map(SteadyConduction::view_factors) {
                results.add_enclosure(name, factors, problem);
            }
            for (name, case) in &problem.cases {
                let (mut state, mut deformation) = (None, None);
                let mut solve = || {
                    if let Some(conduction) = &conduction {
                        state = Some(conduction.solve(&case.loads())?);
                    }
                    let temperature = state.as_ref().map(|state| &state.values[..]);
                    let deformed = deform(mesh, elastic, case, temperature);
                    deformation = deformed.as_ref().ok().cloned().flatten();
                    // The temperature also if there is no deformation to go with it.
                    if temperature.is_some() || deformation.is_some() {
                        let written = results.write(name, None, temperature, deformation.as_ref());
                        written.map_err(Failure::Output)?;
                    }
                    deformed.map(|_| ())
                };
                let failure = solve().err();
                let error = failure.as_ref().map(Failure::to_string);
                results.report.add_steady(
                    mesh,
                    name,
                    state.as_ref(),
                    deformation.as_ref().map(|deformed| &deformed.deformation),
                    error,
                );
                let reported = results.write_report();
                check(name, failure)?;
                reported.map_err(no_access)?;
            }
        }
        Some(transient) => {
            let conduction = TransientConduction::new(
                mesh,
                &problem.model,
                &transient.capacities,
                solvers.of_temperature,
            )?;
            results = open(Some(conduction.solver_name()))?;
            for (name, factors) in conduction.view_factors() {
                results.add_enclosure(name, factors, problem);
            }
            for (name, case) in &problem.cases {
                let initial = Value::Uniform(transient.initial);
                let loads = case.loads();
                let ends = loads.interval_ends(&transient.output_times);
                let (mut files, mut outputs) = (Vec::new(), Vec::new());
                // The first one. The temperatures do not depend on the deformation, and so go on.
                let mut not_deformed = None;
                let result: Result<_, Failure> =
                    conduction.try_solve_adaptive(initial, &loads, &ends, transient.tolerance, |state| {
                        // The ends of intervals are met exactly.
                        if transient.output_times.contains(&state.time) {
                            let number = files.len() + 1;
                            let deformed = deform(mesh, elastic, case, Some(&state.values));
                            let deformation = deformed.as_ref().ok().and_then(Option::as_ref);
                            let at = Some((number, state.time));
                            let file = results.write(name, at, Some(&state.values), deformation);
                            files.push((state.time, file.map_err(Failure::Output)?));
                            outputs.push(OutputReport::new(
                                mesh,
                                state,
                                deformation.map(|deformed| &deformed.deformation),
                            ));
                            if let Err(error) = deformed {
                                let at = state.time;
                                not_deformed.get_or_insert_with(|| format!("deformation at {at} s: {error}"));
                            }
                        }
                        Ok(())
                    });
                // Both also after an error, for the outputs that exist.
                let listed = write_collection(output.join(format!("{name}.pvd")), &files);
                let (statistics, failure) = match (result, not_deformed) {
                    (Ok(statistics), error) => (Some(statistics), error.map(|e| Failure::Solver(e.into()))),
                    (Err(Failure::Solver(error)), Some(first)) => {
                        (None, Some(Failure::Solver(format!("{first}; {error}").into())))
                    }
                    (Err(failure), _) => (None, Some(failure)),
                };
                let error = failure.as_ref().map(Failure::to_string);
                results.report.add_transient(name, outputs, statistics, error);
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

/// Node and region of every row of an output in `nodal.csv`, see [`nodal_rows`].
type Rows<'a> = Vec<(usize, Option<&'a str>)>;

/// The file `nodal.csv`.
struct Nodal<'a> {
    file: NodalWriter,
    rows: Rows<'a>,
}

/// Difference between both sides of a tie without conductance, relative to the range of all temperatures, above which a message advises smaller elements there.
const LARGE_DIFFERENCE: f64 = 0.05;

/// Files with the results.
struct Results<'a> {
    directory: &'a Path,
    mesh: &'a Mesh,
    /// Ties without conductance, where both sides should have the same temperature.
    bonded: Vec<&'a Tie>,
    nodal: Option<Nodal<'a>>,
    report: Report,
    messages: Vec<String>,
}

impl<'a> Results<'a> {
    /// Prepares the directory. Files that this run will write must not remain from an earlier one if it fails or is interrupted.
    fn create(
        directory: &'a Path,
        mesh: &'a Mesh,
        problem: &Problem,
        solver: &str,
        rows: Option<Rows<'a>>,
    ) -> Result<Self, Box<dyn Error>> {
        std::fs::create_dir_all(directory)?;
        // First, so that no report describes files that are gone.
        let report = Report::new(mesh, solver);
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
        let nodal = match rows {
            Some(rows) => Some(Nodal { file: NodalWriter::create(directory.join("nodal.csv"))?, rows }),
            None => None,
        };
        let messages = mesh.ties().iter().map(|tie| {
            let (area, gap) = (tie.covered_area(), tie.largest_gap());
            format!("tie {}: {area:.4e} m² covered, gaps up to {gap:.1e} m", tie.name())
        });
        let messages = messages.collect();
        let is_bonded = |tie: &&Tie| !problem.model.conductances.contains_key(tie.name());
        let bonded = mesh.ties().iter().filter(is_bonded).collect();
        Ok(Self { directory, mesh, bonded, nodal, report, messages })
    }

    /// Describes what the surfaces of an enclosure see.
    fn add_enclosure(&mut self, name: &str, factors: &ViewFactors, problem: &Problem) {
        self.report.add_enclosure(name, factors);
        let seen = if problem.model.enclosures.get(name).is_some_and(|enclosure| enclosure.is_open) {
            let share =
                |surface| Some(format!("{surface} {:.1} %", 100.0 * factors.to_surroundings(surface)?));
            let shares: Vec<_> = factors.surfaces().filter_map(share).collect();
            format!("radiation to the surroundings: {}", shares.join(", "))
        } else {
            format!("sums of the view factors within {:.1e} of 1", factors.largest_deficit())
        };
        self.messages.push(format!("enclosure {name}: {} faces, {seen}", factors.face_count()));
    }

    /// Writes temperatures in K, displacements and stresses. `output` is the number and the time in s of an output, and `None` for a steady state, which has
    /// the time 0 in `nodal.csv`. Returns the name of the VTU file.
    fn write(
        &mut self,
        case: &str,
        output: Option<(usize, f64)>,
        temperature: Option<&[f64]>,
        deformed: Option<&Deformed>,
    ) -> Result<String, Box<dyn Error>> {
        let (file, time, at) = match output {
            None => (vtu_name(case, None), 0.0, String::new()),
            Some((number, time)) => (vtu_name(case, Some(number)), time, format!(" at {time} s")),
        };
        let displacement = deformed.map(|deformed| &deformed.deformation.displacement.values[..]);
        let stress = deformed.map(|deformed| &deformed.deformation.stress[..]);
        let fields = [
            temperature.map(|values| Field { name: "T", values: FieldValues::Scalar(values) }),
            displacement.map(|values| Field { name: "u", values: FieldValues::Vector(values) }),
            stress.map(|values| Field { name: "stress", values: FieldValues::Stress(values) }),
            stress.map(|values| Field { name: "von_mises", values: FieldValues::VonMises(values) }),
        ];
        let fields: Vec<_> = fields.into_iter().flatten().collect();
        let of_elements = deformed.map(|deformed| &deformed.of_elements[..]);
        let equivalent: Option<Vec<_>> = of_elements.map(|values| values.iter().map(von_mises).collect());
        let in_elements = [
            of_elements.map(|values| Field { name: "element_stress", values: FieldValues::Tensor(values) }),
            equivalent
                .as_deref()
                .map(|values| Field { name: "element_von_mises", values: FieldValues::Scalar(values) }),
        ];
        let in_elements: Vec<_> = in_elements.into_iter().flatten().collect();
        write_vtu(self.directory.join(&file), self.mesh, &fields, &in_elements)?;
        if let Some(Nodal { file, rows }) = &mut self.nodal {
            file.write(rows.iter().map(|&(node, region)| NodalRecord {
                time,
                node: self.mesh.node_tags()[node],
                position: self.mesh.nodes()[node],
                temperature: temperature.map(|values| values[node]),
                displacement: displacement.map(|values| values[node]),
                case: Some(case.to_owned()),
                region: region.map(str::to_owned),
            }))?;
        }
        let mut parts = Vec::new();
        if let Some(values) = temperature {
            let extreme = |f: fn(f64, f64) -> f64| values.iter().copied().reduce(f).unwrap_or(f64::NAN);
            let [low, high] = [extreme(f64::min), extreme(f64::max)];
            parts.push(format!("{low:.3} to {high:.3} K"));
            for tie in &self.bonded {
                // A range far below the temperature is that of rounding.
                let share = tie.mean_difference(self.mesh, values) / (high - low).max(1e-6 * high);
                if share > LARGE_DIFFERENCE {
                    parts.push(format!(
                        "temperatures on both sides of the tie {} differ by {:.0} % of this range, use smaller elements there",
                        tie.name(),
                        100.0 * share
                    ));
                }
            }
        }
        if let Some(values) = displacement {
            let square = values.iter().map(|u| u.iter().map(|v| v * v).sum()).fold(0.0, f64::max);
            parts.push(format!("displacement up to {:.3e} m", square.sqrt()));
        }
        if let Some(regions) = stress {
            let values = regions.iter().flat_map(|region| &region.values);
            let largest = values.map(von_mises).fold(0.0, f64::max);
            parts.push(format!("von Mises stress up to {largest:.3e} Pa"));
        }
        self.messages.push(format!("{case}{at}: {}", parts.join(", ")));
        Ok(file)
    }

    /// Writes the report on the cases so far.
    fn write_report(&self) -> Result<(), Box<dyn Error>> {
        Ok(self.report.write(self.directory.join("report.json"))?)
    }
}

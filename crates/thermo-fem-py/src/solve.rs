//! Solution of all load cases of a problem.

use std::path::PathBuf;
use std::sync::Arc;

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use thermo_fem::elastic::Elastostatics;
use thermo_fem::linsolve::{Automatic, ConjugateGradients, LinearSolver, Multigrid, SparseCholesky};
use thermo_fem::mesh::Mesh as Checked;
use thermo_fem::recover::nodal_stress;
use thermo_fem::surface::SurfaceView;
use thermo_fem::thermal::{SteadyConduction, TransientConduction, Value};
use thermo_fem_io::{
    Deformation, Field, FieldValues, LoadCase, OutputReport, Problem, Report, parse_problem, write_vtu,
};

use crate::mesh::{Mesh, rows};
use crate::{Failure, file};

/// Fields of one steady load case, or of one output time.
#[pyclass(frozen, module = "thermo_fem._native")]
pub(crate) struct State {
    mesh: Arc<Checked>,
    temperature: Option<Vec<f64>>,
    deformed: Option<Deformed>,
}

struct Deformed {
    deformation: Deformation,
    /// Mean stress of every element in Pa, in the order xx, yy, zz, yz, xz, xy.
    of_elements: Vec<[f64; 6]>,
}

/// A centroid, translation, rotation and residual.
type RigidFit = ([f64; 3], [f64; 3], [f64; 3], f64);

#[pymethods]
impl State {
    fn temperature<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.temperature.as_ref().map(|values| PyArray1::from_slice(py, values))
    }

    fn displacement<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let values = self.deformed.as_ref().map(|d| d.deformation.displacement.values.clone());
        values.map(|values| rows(py, values)).transpose()
    }

    fn element_stress<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        self.deformed.as_ref().map(|d| rows(py, d.of_elements.clone())).transpose()
    }

    /// Nodes of each region with their stress, or nothing without deformation.
    #[allow(clippy::type_complexity)]
    fn nodal_stress<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Vec<(String, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<f64>>)>> {
        let Some(deformed) = &self.deformed else { return Ok(Vec::new()) };
        let regions = self.mesh.regions().iter().zip(&deformed.deformation.stress);
        let arrays = |(region, stress): (&thermo_fem::mesh::Region, &thermo_fem::recover::RegionStress)| {
            let nodes = stress.nodes.iter().map(|&node| node as i64).collect();
            Ok((region.name().into(), PyArray1::from_vec(py, nodes), rows(py, stress.values.clone())?))
        };
        regions.map(arrays).collect()
    }

    /// Mean of values at all nodes over one side of a surface.
    fn surface_mean(
        &self,
        surface: &str,
        opposite: bool,
        values: PyReadonlyArray1<'_, f64>,
    ) -> Result<f64, Failure> {
        let values: Vec<f64> = values.as_array().iter().copied().collect();
        Ok(self.view(surface, opposite)?.mean(&values)?)
    }

    fn rigid_motion(&self, surface: &str, opposite: bool) -> Result<Option<RigidFit>, Failure> {
        let Some(deformed) = &self.deformed else { return Ok(None) };
        let fit = self.view(surface, opposite)?.rigid_fit(&deformed.deformation.displacement.values)?;
        Ok(Some((fit.centroid, fit.translation, fit.rotation, fit.residual)))
    }

    /// Closest points of a surface: their nodes with weights, one row for each point, and their positions.
    #[allow(clippy::type_complexity)]
    fn surface_points<'py>(
        &self,
        py: Python<'py>,
        surface: &str,
        opposite: bool,
        points: PyReadonlyArray2<'py, f64>,
    ) -> Result<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>), Failure>
    {
        if points.shape()[1] != 3 {
            let found = points.shape()[1];
            return Err(Failure::Input(format!(
                "points: expected three coordinates in each row, not {found}"
            )));
        }
        let points: Vec<_> =
            points.as_array().rows().into_iter().map(|row| [row[0], row[1], row[2]]).collect();
        let count = points.len();
        let (nodes, weights, positions) = py.detach(|| {
            let view = self.view(surface, opposite)?;
            let (mut nodes, mut weights, mut positions) = (Vec::new(), Vec::new(), Vec::with_capacity(count));
            for position in points {
                check_signals()?;
                let point = view.closest(position)?;
                for (node, weight) in view.weights(point)? {
                    nodes.push(node as i64);
                    weights.push(weight);
                }
                positions.push(view.position(point)?);
            }
            Ok::<_, Failure>((nodes, weights, positions))
        })?;
        let per_point = match self.mesh.elements() {
            thermo_fem::mesh::Elements::Tet4(_) => 3,
            thermo_fem::mesh::Elements::Tet10(_) => 6,
        };
        let nodes = PyArray1::from_vec(py, nodes).reshape([count, per_point])?;
        let weights = PyArray1::from_vec(py, weights).reshape([count, per_point])?;
        Ok((nodes, weights, rows(py, positions)?))
    }

    /// Nodes of one side of a surface, ascending.
    fn surface_nodes<'py>(
        &self,
        py: Python<'py>,
        surface: &str,
        opposite: bool,
    ) -> Result<Bound<'py, PyArray1<i64>>, Failure> {
        let nodes = self.view(surface, opposite)?.nodal_weights();
        Ok(PyArray1::from_vec(py, nodes.into_iter().map(|(node, _)| node as i64).collect()))
    }

    fn write_vtu(&self, py: Python<'_>, path: PathBuf) -> Result<(), Failure> {
        py.detach(|| {
            let deformed = self.deformed.as_ref();
            let stress = deformed.map(|deformed| &deformed.deformation.stress[..]);
            let fields = [
                self.temperature.as_ref().map(|t| Field { name: "T", values: FieldValues::Scalar(t) }),
                deformed.map(|deformed| Field {
                    name: "u",
                    values: FieldValues::Vector(&deformed.deformation.displacement.values),
                }),
                stress.map(|stress| Field { name: "stress", values: FieldValues::Stress(stress) }),
                stress.map(|stress| Field { name: "von_mises", values: FieldValues::VonMises(stress) }),
            ];
            let equivalent = deformed
                .map(|d| d.of_elements.iter().map(thermo_fem::recover::von_mises).collect::<Vec<_>>());
            let of_elements = [
                deformed
                    .map(|d| Field { name: "element_stress", values: FieldValues::Tensor(&d.of_elements) }),
                equivalent
                    .as_ref()
                    .map(|values| Field { name: "element_von_mises", values: FieldValues::Scalar(values) }),
            ];
            let fields: Vec<_> = fields.into_iter().flatten().collect();
            let of_elements: Vec<_> = of_elements.into_iter().flatten().collect();
            Ok(write_vtu(path, &self.mesh, &fields, &of_elements)?)
        })
    }
}

impl State {
    fn view(&self, surface: &str, opposite: bool) -> Result<SurfaceView<'_>, Failure> {
        let view = SurfaceView::new(&self.mesh, surface)?;
        if !opposite {
            return Ok(view);
        }
        view.opposite().ok_or_else(|| {
            Failure::Input(format!("surface `{surface}` lies on the boundary and has one side"))
        })
    }
}

/// Results of all load cases.
#[pyclass(frozen, module = "thermo_fem._native")]
pub(crate) struct Solution {
    mesh: Arc<Checked>,
    /// As JSON, the same as `report.json` of the command line.
    #[pyo3(get)]
    report: String,
    /// One state for each case of a steady problem, otherwise one for each output time.
    ///
    /// A case without a solution has the output times that it reached.
    #[pyo3(get)]
    cases: Vec<(String, Vec<Py<State>>)>,
    /// Why cases are not complete, and whether wrong input is the reason. The others do not suffer from it.
    #[pyo3(get)]
    failures: Vec<(String, bool)>,
}

#[pymethods]
impl Solution {
    /// The mesh that the results belong to.
    fn mesh(&self) -> Mesh {
        Mesh::of(&self.mesh)
    }
}

/// Checks a problem file without its mesh, and returns its entries. Messages name the line.
#[pyfunction]
pub(crate) fn read_entries<'py>(py: Python<'py>, path: PathBuf) -> Result<Bound<'py, PyAny>, Failure> {
    let named = |error: String| Failure::Input(format!("{}: {error}", path.display()));
    let text = std::fs::read_to_string(&path)
        .map_err(|source| file(&source, format!("cannot read {}: {source}", path.display())))?;
    parse_problem(&text).map_err(|error| named(error.to_string()))?;
    let entries: toml::Table = toml::from_str(&text).map_err(|error| named(error.to_string()))?;
    pythonize::pythonize(py, &entries).map_err(Failure::input)
}

/// Solves all load cases of a description with the entries of a problem file.
#[pyfunction]
pub(crate) fn solve(
    py: Python<'_>,
    mesh: &Mesh,
    description: &Bound<'_, PyAny>,
    solver: &str,
) -> Result<Solution, Failure> {
    let problem = Problem::from_description(&mut pythonize::Depythonizer::from_object(description))?;
    let data = mesh.data.clone();
    let (mesh, Calculated { report, cases, failures }) = py.detach(|| {
        let mesh = Arc::new(problem.build_mesh(data)?);
        let calculated = calculate(&mesh, &problem, solver)?;
        Ok::<_, Failure>((mesh, calculated))
    })?;
    let report = serde_json::to_string(&report).map_err(Failure::solve)?;
    let cases = cases.into_iter().map(|(name, states)| {
        let states = states.into_iter().map(|state| Py::new(py, state)).collect::<PyResult<_>>()?;
        Ok((name, states))
    });
    Ok(Solution { mesh, report, cases: cases.collect::<PyResult<_>>()?, failures })
}

/// Lets Ctrl-C end a calculation in which other Python threads run.
fn check_signals() -> Result<(), Failure> {
    Ok(Python::attach(|py| py.check_signals())?)
}

struct Calculated {
    report: Report,
    cases: Vec<(String, Vec<State>)>,
    failures: Vec<(String, bool)>,
}

/// Lets the other cases go on if one fails. Only others than its own errors end the calculation, such as Ctrl-C.
fn of_case(failure: Failure, case: &str) -> Result<(String, bool), Failure> {
    match failure.at(&format!("load case `{case}`")) {
        Failure::Input(message) => Ok((message, true)),
        Failure::Solve(message) => Ok((message, false)),
        other => Err(other),
    }
}

fn calculate(mesh: &Arc<Checked>, problem: &Problem, solver: &str) -> Result<Calculated, Failure> {
    let (of_temperature, of_deformation): (Box<dyn LinearSolver>, Box<dyn LinearSolver>) = match solver {
        "automatic" => (Box::new(Automatic::default()), Box::new(Automatic::default())),
        "direct" => (Box::new(SparseCholesky), Box::new(SparseCholesky)),
        "iterative" => (Box::new(ConjugateGradients::default()), Box::new(Multigrid::default())),
        other => {
            let expected = "expected \"automatic\", \"direct\" or \"iterative\"";
            return Err(Failure::Input(format!("solver: {expected}, not \"{other}\"")));
        }
    };
    let elastic = problem.elastostatics(mesh, &*of_deformation)?;
    let elastic = elastic.as_ref();
    let report = |name: Option<&'static str>| {
        let mut names: Vec<_> = name.into_iter().chain(elastic.map(Elastostatics::solver_name)).collect();
        names.dedup();
        Report::new(mesh, &names.join(", "))
    };
    let (mut cases, mut failures) = (Vec::new(), Vec::new());
    let Some(transient) = &problem.transient else {
        let conduction = problem
            .has_temperature()
            .then(|| SteadyConduction::new(mesh, &problem.model, &*of_temperature))
            .transpose()?;
        let mut report = report(conduction.as_ref().map(SteadyConduction::solver_name));
        for (name, factors) in conduction.iter().flat_map(SteadyConduction::view_factors) {
            report.add_enclosure(name, factors);
        }
        for (name, case) in &problem.cases {
            check_signals()?;
            let (mut state, mut deformed) = (None, None);
            let mut solve = || {
                if let Some(conduction) = &conduction {
                    state = Some(conduction.solve(&case.loads())?);
                }
                deformed = deform(mesh, elastic, case, state.as_ref().map(|state| &state.values[..]))?;
                Ok::<_, Failure>(())
            };
            let failure = solve().err().map(|failure| of_case(failure, name)).transpose()?;
            let error = failure.as_ref().map(|(message, _)| message.clone());
            failures.extend(failure);
            report.add_steady(mesh, name, state.as_ref(), deformed.as_ref().map(|d| &d.deformation), error);
            let temperature = state.map(|state| state.values);
            // The temperature also if there is no deformation to go with it.
            let exists = temperature.is_some() || deformed.is_some();
            let state = exists.then(|| State { mesh: mesh.clone(), temperature, deformed });
            cases.push((name.clone(), state.into_iter().collect()));
        }
        return Ok(Calculated { report, cases, failures });
    };
    let conduction = TransientConduction::new(mesh, &problem.model, &transient.capacities, &*of_temperature)?;
    let mut report = report(Some(conduction.solver_name()));
    for (name, factors) in conduction.view_factors() {
        report.add_enclosure(name, factors);
    }
    for (name, case) in &problem.cases {
        let loads = case.loads();
        let ends = loads.interval_ends(&transient.output_times);
        let (mut states, mut outputs) = (Vec::new(), Vec::new());
        let initial = Value::Uniform(transient.initial);
        // The first one. The temperatures do not depend on the deformation, and so go on.
        let mut not_deformed = None;
        let steps = conduction.try_solve_adaptive(initial, &loads, &ends, transient.tolerance, |state| {
            check_signals()?;
            // The ends of intervals are met exactly.
            if transient.output_times.contains(&state.time) {
                let deformed = deform(mesh, elastic, case, Some(&state.values)).unwrap_or_else(|failure| {
                    not_deformed.get_or_insert(failure.at(&format!("deformation at {} s", state.time)));
                    None
                });
                outputs.push(OutputReport::new(mesh, state, deformed.as_ref().map(|d| &d.deformation)));
                let temperature = Some(state.values.clone());
                states.push(State { mesh: mesh.clone(), temperature, deformed });
            }
            Ok::<_, Failure>(())
        });
        let (steps, unsolved) = match steps {
            Ok(steps) => (Some(steps), None),
            Err(failure) => (None, Some(failure)),
        };
        let of_case = |failure| of_case(failure, name);
        let found: Vec<_> =
            not_deformed.into_iter().chain(unsolved).map(of_case).collect::<Result<_, _>>()?;
        let messages: Vec<_> = found.iter().map(|(message, _)| &message[..]).collect();
        let error = (!messages.is_empty()).then(|| messages.join("; "));
        failures.extend(found);
        report.add_transient(name, outputs, steps, error);
        cases.push((name.clone(), states));
    }
    Ok(Calculated { report, cases, failures })
}

/// Deformation and stress with the temperature in K at every node, or `None` if the problem has no deformation.
fn deform(
    mesh: &Checked,
    elastic: Option<&Elastostatics<'_>>,
    case: &LoadCase,
    temperature: Option<&[f64]>,
) -> Result<Option<Deformed>, Failure> {
    let Some(elastic) = elastic else { return Ok(None) };
    let displacement = elastic.solve(&case.mechanical.loads(temperature))?;
    let stresses = elastic.stresses(&displacement, temperature)?;
    let mean = |points: &[[f64; 6]; 4]| std::array::from_fn(|c| points.iter().map(|s| 0.25 * s[c]).sum());
    let of_elements = stresses.iter().map(mean).collect();
    let stress = nodal_stress(mesh, &stresses)?;
    Ok(Some(Deformed { deformation: Deformation { displacement, stress }, of_elements }))
}

/// Equivalent stress of rows with the components xx, yy, zz, yz, xz, xy.
#[pyfunction]
pub(crate) fn von_mises<'py>(
    py: Python<'py>,
    stress: PyReadonlyArray2<'py, f64>,
) -> Result<Bound<'py, PyArray1<f64>>, Failure> {
    if stress.shape()[1] != 6 {
        return Err(Failure::Input(format!("expected six components of stress, not {}", stress.shape()[1])));
    }
    let values = stress.as_array();
    let values =
        values.rows().into_iter().map(|s| thermo_fem::recover::von_mises(&std::array::from_fn(|i| s[i])));
    Ok(PyArray1::from_vec(py, values.collect()))
}

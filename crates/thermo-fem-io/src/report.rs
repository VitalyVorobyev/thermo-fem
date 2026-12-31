//! Summary of a calculation as JSON.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;
use thermo_fem::mesh::{Elements, Mesh};
use thermo_fem::thermal::{HeatBalance, SteadyTemperature, StepStatistics, TransientTemperature};

/// Summary of all load cases, for `report.json`: size of the mesh, name of the linear solver and, for each case, the range of
/// temperatures in K, the heat into the body by surface and region under the keys of the problem file, and the accuracy of
/// the solution. Heat is in W for a steady state, and in J since time 0 for each output time of a transient problem.
#[derive(Debug, Serialize)]
pub struct Report {
    /// Version of this file format.
    format: u32,
    program: Program,
    mesh: MeshSize,
    solver: String,
    cases: BTreeMap<String, CaseReport>,
}

#[derive(Debug, Serialize)]
struct Program {
    name: &'static str,
    version: &'static str,
}

#[derive(Debug, Serialize)]
struct MeshSize {
    nodes: usize,
    elements: usize,
    element_type: &'static str,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum CaseReport {
    Steady {
        /// In K.
        temperature: Range,
        /// Net heat into the body in W.
        heat: HeatReport,
        backward_error: f64,
        /// Largest change of a temperature in K in each step of Newton's method. Only with radiation.
        #[serde(skip_serializing_if = "Vec::is_empty")]
        corrections: Vec<f64>,
    },
    Transient {
        #[serde(skip_serializing_if = "Option::is_none")]
        steps: Option<Steps>,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
        outputs: Vec<OutputReport>,
    },
    Failed {
        error: String,
    },
}

#[derive(Debug, Serialize)]
struct Steps {
    accepted: usize,
    rejected: usize,
    factorizations: usize,
}

/// Summary of one output time of a transient load case.
#[derive(Debug, Serialize)]
pub struct OutputReport {
    /// In s.
    time: f64,
    /// In K.
    temperature: Range,
    /// Heat into the body since time 0 in J.
    heat: HeatReport,
    /// Increase of the heat in the body since time 0 in J, from the temperatures.
    stored: f64,
}

#[derive(Debug, Serialize)]
struct Range {
    minimum: f64,
    maximum: f64,
}

#[derive(Debug, Serialize)]
struct HeatReport {
    temperature: BTreeMap<String, f64>,
    convection: BTreeMap<String, f64>,
    radiation: BTreeMap<String, f64>,
    flux: BTreeMap<String, f64>,
    source: BTreeMap<String, f64>,
    /// Through joints, out of the side of the region that comes first in the mesh. It stays in the body.
    conductance: BTreeMap<String, f64>,
    /// Heat that entered but is not stored.
    imbalance: f64,
}

impl HeatReport {
    fn new(heat: &HeatBalance, stored: f64) -> Self {
        Self {
            temperature: heat.prescribed.clone(),
            convection: heat.convection.clone(),
            radiation: heat.radiation.clone(),
            flux: heat.fluxes.clone(),
            source: heat.sources.clone(),
            conductance: heat.interfaces.clone(),
            imbalance: heat.imbalance() - stored,
        }
    }
}

impl Range {
    fn new(values: &[f64]) -> Self {
        let values = values.iter().copied();
        Self {
            minimum: values.clone().fold(f64::INFINITY, f64::min),
            maximum: values.fold(f64::NEG_INFINITY, f64::max),
        }
    }
}

impl OutputReport {
    /// Summary of the state at one output time.
    pub fn new(state: &TransientTemperature) -> Self {
        Self {
            time: state.time,
            temperature: Range::new(&state.values),
            heat: HeatReport::new(&state.heat, state.stored),
            stored: state.stored,
        }
    }
}

impl Report {
    /// Report without load cases.
    pub fn new(mesh: &Mesh, solver: &str) -> Self {
        Self {
            format: 1,
            program: Program { name: "thermo-fem", version: env!("CARGO_PKG_VERSION") },
            mesh: MeshSize {
                nodes: mesh.nodes().len(),
                elements: mesh.elements().len(),
                element_type: match mesh.elements() {
                    Elements::Tet4(_) => "Tet4",
                    Elements::Tet10(_) => "Tet10",
                },
            },
            solver: solver.into(),
            cases: BTreeMap::new(),
        }
    }

    /// Adds a steady load case, or the reason why it has no result.
    pub fn add_steady(&mut self, case: &str, result: Result<&SteadyTemperature, String>) {
        let report = match result {
            Ok(result) => CaseReport::Steady {
                temperature: Range::new(&result.values),
                heat: HeatReport::new(&result.heat, 0.0),
                backward_error: result.backward_error,
                corrections: result.corrections.clone(),
            },
            Err(error) => CaseReport::Failed { error },
        };
        self.cases.insert(case.into(), report);
    }

    /// Adds a transient load case: the outputs that were reached, and the effort or the reason why it stopped.
    pub fn add_transient(
        &mut self,
        case: &str,
        outputs: Vec<OutputReport>,
        result: Result<StepStatistics, String>,
    ) {
        let (steps, error) = match result {
            Ok(StepStatistics { accepted, rejected, factorizations }) => {
                (Some(Steps { accepted, rejected, factorizations }), None)
            }
            Err(error) => (None, Some(error)),
        };
        self.cases.insert(case.into(), CaseReport::Transient { steps, error, outputs });
    }

    /// Writes the report as JSON. An existing file is replaced only after the new one is complete, which is `<path>.tmp` until then.
    pub fn write(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let mut text = serde_json::to_string_pretty(self)?;
        text.push('\n');
        // The file that a link leads to, and not the link, is replaced. Something like `/dev/stdout` cannot be.
        let path = std::fs::canonicalize(&path).unwrap_or(path.as_ref().into());
        if path.exists() && !path.is_file() {
            return std::fs::write(path, text);
        }
        let mut temporary = path.as_os_str().to_owned();
        temporary.push(".tmp");
        let written = std::fs::write(&temporary, text).and_then(|()| std::fs::rename(&temporary, path));
        if written.is_err() {
            // Nothing can be done if this fails too, and the first error tells more.
            let _ = std::fs::remove_file(&temporary);
        }
        written
    }
}

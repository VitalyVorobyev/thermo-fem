//! Summary of a calculation as JSON.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;
use thermo_fem::elastic::{Displacement, ForceBalance};
use thermo_fem::mesh::{Elements, Mesh};
use thermo_fem::thermal::{HeatBalance, SteadyTemperature, StepStatistics, TransientTemperature};

/// Summary of all load cases, for `report.json`: size of the mesh, name of the linear solver and, for each case, the range of
/// temperatures in K, the heat into the body by surface and region under the keys of the problem file, the largest displacement in m
/// with the forces in N in the same way, and the accuracy of the solution. Heat is in W for a steady state, and in J since time 0 for each output time of a transient problem.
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
        #[serde(flatten)]
        temperature: Option<Box<SteadyReport>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        deformation: Option<Box<DeformationReport>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    Transient {
        #[serde(skip_serializing_if = "Option::is_none")]
        steps: Option<Steps>,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
        outputs: Vec<OutputReport>,
    },
}

#[derive(Debug, Serialize)]
struct SteadyReport {
    /// In K.
    temperature: Range,
    /// Net heat into the body in W.
    heat: HeatReport,
    backward_error: f64,
    /// Largest change of a temperature in K in each step of Newton's method. Only with radiation.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    corrections: Vec<f64>,
}

#[derive(Debug, Serialize)]
struct DeformationReport {
    /// Largest length of a displacement in m.
    maximum: f64,
    force: ForceReport,
    backward_error: f64,
}

/// Forces on the body in N.
#[derive(Debug, Serialize)]
struct ForceReport {
    /// Of every support in the problem.
    supports: BTreeMap<String, [f64; 3]>,
    pressure: BTreeMap<String, [f64; 3]>,
    traction: BTreeMap<String, [f64; 3]>,
    force: BTreeMap<String, [f64; 3]>,
    body_force: BTreeMap<String, [f64; 3]>,
    gravity: BTreeMap<String, [f64; 3]>,
    /// Sum of all.
    imbalance: [f64; 3],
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
    #[serde(skip_serializing_if = "Option::is_none")]
    deformation: Option<DeformationReport>,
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

impl DeformationReport {
    fn new(result: &Displacement) -> Self {
        let lengths = result.values.iter().map(|u| u.iter().map(|v| v * v).sum::<f64>().sqrt());
        Self {
            maximum: lengths.fold(0.0, f64::max),
            force: ForceReport::new(&result.forces),
            backward_error: result.backward_error,
        }
    }
}

impl ForceReport {
    fn new(forces: &ForceBalance) -> Self {
        Self {
            supports: forces.supports.clone(),
            pressure: forces.pressures.clone(),
            traction: forces.tractions.clone(),
            force: forces.forces.clone(),
            body_force: forces.body_forces.clone(),
            gravity: forces.gravity.clone(),
            imbalance: forces.imbalance(),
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
    /// Summary of the state at one output time, with the deformation if it was calculated.
    pub fn new(state: &TransientTemperature, deformation: Option<&Displacement>) -> Self {
        Self {
            time: state.time,
            temperature: Range::new(&state.values),
            heat: HeatReport::new(&state.heat, state.stored),
            stored: state.stored,
            deformation: deformation.map(DeformationReport::new),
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

    /// Adds a steady load case: the results that exist, and the reason if one is missing.
    pub fn add_steady(
        &mut self,
        case: &str,
        temperature: Option<&SteadyTemperature>,
        deformation: Option<&Displacement>,
        error: Option<String>,
    ) {
        let temperature = temperature.map(|result| {
            Box::new(SteadyReport {
                temperature: Range::new(&result.values),
                heat: HeatReport::new(&result.heat, 0.0),
                backward_error: result.backward_error,
                corrections: result.corrections.clone(),
            })
        });
        let deformation = deformation.map(|result| Box::new(DeformationReport::new(result)));
        self.cases.insert(case.into(), CaseReport::Steady { temperature, deformation, error });
    }

    /// Adds a transient load case: the outputs that were reached, the effort if it reached the last one, and the reason if a result is missing.
    pub fn add_transient(
        &mut self,
        case: &str,
        outputs: Vec<OutputReport>,
        statistics: Option<StepStatistics>,
        error: Option<String>,
    ) {
        let steps = statistics.map(|StepStatistics { accepted, rejected, factorizations }| Steps {
            accepted,
            rejected,
            factorizations,
        });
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

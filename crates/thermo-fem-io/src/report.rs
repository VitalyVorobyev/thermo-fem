//! Summary of a calculation as JSON.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;
use thermo_fem::mesh::{Elements, Mesh};
use thermo_fem::thermal::{HeatBalance, SteadyTemperature, StepStatistics, TransientTemperature};

/// Result of one load case.
#[derive(Debug, Clone)]
pub enum CaseResult {
    /// Steady state.
    Steady(SteadyTemperature),
    /// States at the output times, and the effort of the integration.
    Transient(Vec<TransientTemperature>, StepStatistics),
}

#[derive(Serialize)]
struct Report<'a> {
    /// Version of this file format.
    format: u32,
    program: Program,
    mesh: MeshSize,
    solver: &'a str,
    cases: BTreeMap<&'a str, CaseReport<'a>>,
}

#[derive(Serialize)]
struct Program {
    name: &'static str,
    version: &'static str,
}

#[derive(Serialize)]
struct MeshSize {
    nodes: usize,
    elements: usize,
    element_type: &'static str,
}

#[derive(Serialize)]
#[serde(untagged)]
enum CaseReport<'a> {
    Steady {
        /// In K.
        temperature: Range,
        /// Net heat into the body in W.
        heat: HeatReport<'a>,
        backward_error: f64,
    },
    Transient {
        steps: Steps,
        outputs: Vec<OutputReport<'a>>,
    },
}

#[derive(Serialize)]
struct Steps {
    accepted: usize,
    rejected: usize,
    factorizations: usize,
}

#[derive(Serialize)]
struct OutputReport<'a> {
    /// In s.
    time: f64,
    /// In K.
    temperature: Range,
    /// Heat into the body since time 0 in J.
    heat: HeatReport<'a>,
    /// Increase of the heat in the body since time 0 in J, from the temperatures.
    stored: f64,
}

#[derive(Serialize)]
struct Range {
    minimum: f64,
    maximum: f64,
}

#[derive(Serialize)]
struct HeatReport<'a> {
    temperature: &'a BTreeMap<String, f64>,
    convection: &'a BTreeMap<String, f64>,
    flux: &'a BTreeMap<String, f64>,
    source: &'a BTreeMap<String, f64>,
    /// Heat that entered but is not stored.
    imbalance: f64,
}

impl<'a> HeatReport<'a> {
    fn new(heat: &'a HeatBalance, stored: f64) -> Self {
        Self {
            temperature: &heat.prescribed,
            convection: &heat.convection,
            flux: &heat.fluxes,
            source: &heat.sources,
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

/// Writes `report.json`: size of the mesh, name of the linear solver and, for each load case, the range of temperatures in K,
/// the heat into the body by surface and region under the keys of the problem file, and the accuracy of the solution. Heat is in W
/// for a steady state, and in J since time 0 for each output time of a transient problem.
pub fn write_report(
    path: impl AsRef<Path>,
    mesh: &Mesh,
    solver: &str,
    cases: &[(String, CaseResult)],
) -> std::io::Result<()> {
    let cases = cases.iter().map(|(name, result)| {
        let report = match result {
            CaseResult::Steady(result) => CaseReport::Steady {
                temperature: Range::new(&result.values),
                heat: HeatReport::new(&result.heat, 0.0),
                backward_error: result.backward_error,
            },
            CaseResult::Transient(outputs, StepStatistics { accepted, rejected, factorizations }) => {
                CaseReport::Transient {
                    steps: Steps {
                        accepted: *accepted,
                        rejected: *rejected,
                        factorizations: *factorizations,
                    },
                    outputs: outputs
                        .iter()
                        .map(|state| OutputReport {
                            time: state.time,
                            temperature: Range::new(&state.values),
                            heat: HeatReport::new(&state.heat, state.stored),
                            stored: state.stored,
                        })
                        .collect(),
                }
            }
        };
        (name.as_str(), report)
    });
    let report = Report {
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
        solver,
        cases: cases.collect(),
    };
    let mut text = serde_json::to_string_pretty(&report)?;
    text.push('\n');
    std::fs::write(path, text)
}

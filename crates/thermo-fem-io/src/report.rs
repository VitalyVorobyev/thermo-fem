//! Summary of a calculation as JSON.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;
use thermo_fem::mesh::{Elements, Mesh};
use thermo_fem::thermal::SteadyTemperature;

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
struct CaseReport<'a> {
    /// In K.
    temperature: Range,
    /// Net heat into the body in W.
    heat: HeatReport<'a>,
    backward_error: f64,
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
    imbalance: f64,
}

/// Writes `report.json`: size of the mesh, name of the linear solver and, for each load case, the range of temperatures in K, the net heat in W
/// into the body by surface and region under the keys of the problem file, and the accuracy of the solution.
pub fn write_report(
    path: impl AsRef<Path>,
    mesh: &Mesh,
    solver: &str,
    cases: &[(String, SteadyTemperature)],
) -> std::io::Result<()> {
    let range = |result: &SteadyTemperature| Range {
        minimum: result.values.iter().copied().fold(f64::INFINITY, f64::min),
        maximum: result.values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    };
    let cases = cases.iter().map(|(name, result)| {
        let heat = HeatReport {
            temperature: &result.heat.prescribed,
            convection: &result.heat.convection,
            flux: &result.heat.fluxes,
            source: &result.heat.sources,
            imbalance: result.heat.imbalance(),
        };
        let report = CaseReport { temperature: range(result), heat, backward_error: result.backward_error };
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

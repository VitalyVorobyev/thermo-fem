//! Summary of a calculation as JSON.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;
use thermo_fem::elastic::{Acceleration, Displacement, ForceBalance};
use thermo_fem::enclosure::ViewFactors;
use thermo_fem::mesh::{Elements, Mesh, Tie};
use thermo_fem::recover::{RegionStress, principal_stresses, von_mises};
use thermo_fem::thermal::{HeatBalance, SteadyTemperature, StepStatistics, TransientTemperature};

/// Summary of all load cases, for `report.json`: size of the mesh, name of the linear solver and, for each case, the range of
/// temperatures in K, the heat into the body by surface and region under the keys of the problem file, the largest displacement in m
/// with the forces in N in the same way, the extreme stresses in Pa by region, and the accuracy of the solution. For each tie, the tied area in m², the largest gap in m, the heat and force it transmits and how far its two sides differ. Heat is in W for a steady state, and in J since time 0 for each output time of a transient problem.
#[derive(Debug, Serialize)]
pub struct Report {
    /// Version of this file format.
    format: u32,
    program: Program,
    mesh: MeshSize,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    ties: BTreeMap<String, TieReport>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    enclosures: BTreeMap<String, EnclosureReport>,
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

/// How two surfaces fit, which does not depend on the load case.
#[derive(Debug, Serialize)]
struct TieReport {
    dependent: String,
    independent: String,
    /// In m².
    covered_area: f64,
    /// In m, before the gap was closed.
    largest_gap: f64,
}

/// What the surfaces of an enclosure see, which does not depend on the load case.
#[derive(Debug, Serialize)]
struct EnclosureReport {
    faces: usize,
    /// Share of the radiation of every surface that reaches no other one. In a closed enclosure, this is an error of the view factors.
    to_surroundings: BTreeMap<String, f64>,
    /// Largest sum of estimated errors of the view factors of a face.
    largest_uncertainty: f64,
}

/// Root mean square of the difference between both sides of every tie, in K or m.
type Differences = BTreeMap<String, f64>;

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
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    tie_difference: Differences,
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
    /// Only without supports.
    #[serde(skip_serializing_if = "Option::is_none")]
    acceleration: Option<AccelerationReport>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    tie_difference: Differences,
    /// By region. Empty if the stress is not known.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    stress: BTreeMap<String, StressReport>,
    backward_error: f64,
}

/// Extreme stresses at the nodes of a region in Pa.
#[derive(Debug, Serialize)]
struct StressReport {
    /// Largest equivalent stress.
    von_mises: f64,
    /// Smallest and largest of all principal stresses. Positive is tension.
    principal: Range,
}

/// Motion of the body as a whole by the loads, starting from rest.
#[derive(Debug, Serialize)]
struct AccelerationReport {
    /// In kg.
    mass: f64,
    /// Centre of mass in m.
    centre: [f64; 3],
    /// Of the centre of mass in m/s².
    linear: [f64; 3],
    /// In rad/s².
    angular: [f64; 3],
}

impl AccelerationReport {
    fn new(&Acceleration { mass, centre, linear, angular, .. }: &Acceleration) -> Self {
        Self { mass, centre, linear, angular }
    }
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
    /// Of every region. Only without supports.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    inertia: BTreeMap<String, [f64; 3]>,
    /// On the part with the dependent surface. The opposite force acts on the other one.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    ties: BTreeMap<String, [f64; 3]>,
    /// Of joints that give way, on the part whose region comes first. The opposite force acts on the other one. A joint with the same region on both sides is not listed.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    joints: BTreeMap<String, [f64; 3]>,
    /// Sum of all others except those of ties and joints.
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
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    tie_difference: Differences,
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
    /// Out of the dependent side of ties. It stays in the body.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    ties: BTreeMap<String, f64>,
    /// Heat that entered but is not stored.
    imbalance: f64,
}

fn of_temperature(mesh: &Mesh, values: &[f64]) -> Differences {
    mesh.ties().iter().map(|tie| (tie.name().to_owned(), tie.mean_difference(mesh, values))).collect()
}

fn of_displacement(mesh: &Mesh, values: &[[f64; 3]]) -> Differences {
    if mesh.ties().is_empty() {
        return Differences::new();
    }
    let along = [0, 1, 2].map(|i| values.iter().map(|u| u[i]).collect::<Vec<_>>());
    let length = |tie: &Tie| along.iter().map(|u| tie.mean_difference(mesh, u).powi(2)).sum::<f64>().sqrt();
    mesh.ties().iter().map(|tie| (tie.name().to_owned(), length(tie))).collect()
}

impl HeatReport {
    fn new(mesh: &Mesh, heat: &HeatBalance, stored: f64) -> Self {
        let (ties, conductance) =
            heat.interfaces.clone().into_iter().partition(|(name, _)| mesh.tie(name).is_some());
        Self {
            temperature: heat.prescribed.clone(),
            convection: heat.convection.clone(),
            radiation: heat.radiation.clone(),
            flux: heat.fluxes.clone(),
            source: heat.sources.clone(),
            conductance,
            ties,
            imbalance: heat.net_flow() - stored,
        }
    }
}

impl StressReport {
    fn new(stress: &RegionStress) -> Self {
        let principal: Vec<_> = stress.values.iter().flat_map(principal_stresses).collect();
        Self {
            von_mises: stress.values.iter().map(von_mises).fold(0.0, f64::max),
            principal: Range::new(&principal),
        }
    }
}

/// Deformation of a load case with the stress at the nodes of each region.
#[derive(Debug, Clone)]
pub struct Deformation {
    /// Displacement and forces.
    pub displacement: Displacement,
    /// In the order of [`Mesh::regions`], see [`nodal_stress`](thermo_fem::recover::nodal_stress).
    pub stress: Vec<RegionStress>,
}

impl DeformationReport {
    fn new(mesh: &Mesh, Deformation { displacement: result, stress }: &Deformation) -> Self {
        let regions = mesh.regions().iter().map(|region| region.name().to_owned());
        let lengths = result.values.iter().map(|u| u.iter().map(|v| v * v).sum::<f64>().sqrt());
        Self {
            maximum: lengths.fold(0.0, f64::max),
            force: ForceReport::new(&result.forces),
            acceleration: result.acceleration.as_ref().map(AccelerationReport::new),
            tie_difference: of_displacement(mesh, &result.values),
            stress: regions.zip(stress.iter().map(StressReport::new)).collect(),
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
            inertia: forces.inertia.clone(),
            ties: forces.ties.clone(),
            joints: forces.joints.clone(),
            imbalance: forces.imbalance(),
        }
    }
}

impl TieReport {
    fn new(tie: &Tie) -> Self {
        Self {
            dependent: tie.dependent().into(),
            independent: tie.independent().into(),
            covered_area: tie.covered_area(),
            largest_gap: tie.largest_gap(),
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
    pub fn new(mesh: &Mesh, state: &TransientTemperature, deformation: Option<&Deformation>) -> Self {
        Self {
            time: state.time,
            temperature: Range::new(&state.values),
            heat: HeatReport::new(mesh, &state.heat, state.stored),
            tie_difference: of_temperature(mesh, &state.values),
            stored: state.stored,
            deformation: deformation.map(|deformation| DeformationReport::new(mesh, deformation)),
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
            ties: mesh.ties().iter().map(|tie| (tie.name().to_owned(), TieReport::new(tie))).collect(),
            enclosures: BTreeMap::new(),
            solver: solver.into(),
            cases: BTreeMap::new(),
        }
    }

    /// Adds the view factors of an enclosure.
    pub fn add_enclosure(&mut self, name: &str, factors: &ViewFactors) {
        let share = |surface: &str| Some((surface.to_owned(), factors.to_surroundings(surface)?));
        let report = EnclosureReport {
            faces: factors.face_count(),
            to_surroundings: factors.surfaces().filter_map(share).collect(),
            largest_uncertainty: factors.largest_uncertainty(),
        };
        self.enclosures.insert(name.into(), report);
    }

    /// Adds a steady load case: the results that exist, and the reason if one is missing.
    pub fn add_steady(
        &mut self,
        mesh: &Mesh,
        case: &str,
        temperature: Option<&SteadyTemperature>,
        deformation: Option<&Deformation>,
        error: Option<String>,
    ) {
        let temperature = temperature.map(|result| {
            Box::new(SteadyReport {
                temperature: Range::new(&result.values),
                heat: HeatReport::new(mesh, &result.heat, 0.0),
                tie_difference: of_temperature(mesh, &result.values),
                backward_error: result.backward_error,
                corrections: result.corrections.clone(),
            })
        });
        let deformation = deformation.map(|result| Box::new(DeformationReport::new(mesh, result)));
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
        let steps = statistics.map(|StepStatistics { accepted, rejected, factorizations, .. }| Steps {
            accepted,
            rejected,
            factorizations,
        });
        self.cases.insert(case.into(), CaseReport::Transient { steps, error, outputs });
    }

    /// Writes the report as JSON. An existing file is replaced only after the new one is complete, which is `<path>.tmp` until then.
    ///
    /// # Errors
    /// If the file cannot be written. The message contains its path.
    pub fn write(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let path = path.as_ref();
        self.replace(path)
            .map_err(|error| std::io::Error::new(error.kind(), format!("{}: {error}", path.display())))
    }

    fn replace(&self, path: &Path) -> std::io::Result<()> {
        let mut text = serde_json::to_string_pretty(self)?;
        text.push('\n');
        // The file that a link leads to, and not the link, is replaced. Something like `/dev/stdout` cannot be.
        let path = std::fs::canonicalize(path).unwrap_or(path.into());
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

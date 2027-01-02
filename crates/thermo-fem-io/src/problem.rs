//! Problem files, see [`read_problem`].

use std::collections::{BTreeMap, BTreeSet};
use std::mem::discriminant;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Deserializer};
use thermo_fem::elastic::{ElasticError, ElasticModel, Elastostatics};
use thermo_fem::enclosure::Enclosure;
use thermo_fem::linsolve::LinearSolver;
use thermo_fem::material::{Conductivity, HeatCapacity, Orientation};
use thermo_fem::mesh::{Facet, Mesh, MeshData, MeshError, TiedSurfaces};
use thermo_fem::thermal::{ConductionModel, ThermalLoads, Value};

use crate::description::Entry;
use crate::mechanical::{
    MechanicalLoads, Pairs, PoissonRatios, SupportEntry, elastic_model, mechanical_loads,
};
use crate::msh::{MshError, read_msh_data};
use crate::property::{ExpansionEntry, Property};

/// Content of a problem file.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Problem {
    /// Mesh files of the parts. [`read_problem`] resolves them relative to the problem file. Empty if a [description](Self::from_description) has none, whose mesh
    /// comes from [`build_mesh`](Self::build_mesh).
    pub meshes: Vec<PathBuf>,
    /// Surfaces to tie whose triangles do not match.
    pub ties: Vec<TiedSurfaces>,
    /// Names in the mesh that are deliberately not used.
    pub unused: Vec<String>,
    /// Conductivities, film coefficients, emissivities, enclosures, conductances and prescribed names. Empty if the problem is purely
    /// [mechanical](Self::has_temperature).
    pub model: ConductionModel,
    /// Elasticities, expansions, stress-free temperatures, densities, supports and joints that give way, None for a purely thermal problem. See [`elastostatics`](Self::elastostatics).
    pub elastic: Option<ElasticModel>,
    /// Whether inertia balances the loads, because the body has [no supports](Elastostatics::unsupported).
    pub inertia_relief: bool,
    /// Load cases by name, in alphabetical order. There is at least one.
    pub cases: Vec<(String, LoadCase)>,
    /// Time axis and heat capacities of a transient problem, None for a steady one.
    pub transient: Option<Transient>,
}

/// Loads and prescribed values of one case. Keys are names in the mesh.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct LoadCase {
    /// Prescribed temperatures in K.
    pub temperatures: BTreeMap<String, Course>,
    /// Ambient temperatures in K.
    pub ambient: BTreeMap<String, Course>,
    /// Temperature in K of what surfaces radiate to, and of what open enclosures see outside.
    pub surroundings: BTreeMap<String, Course>,
    /// Heat fluxes in W/m² into the body.
    pub fluxes: BTreeMap<String, Course>,
    /// Heat sources in W/m³.
    pub sources: BTreeMap<String, Course>,
    /// Mechanical loads.
    pub mechanical: MechanicalLoads,
}

/// Course of a load in time.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Course {
    /// The same at all times.
    Constant(f64),
    /// Pairs of time in s and value, as in [`Value::Table`]. Only in transient problems.
    Table(Vec<(f64, f64)>),
}

/// What a transient problem has in addition to a steady one.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Transient {
    /// Heat capacity of every region.
    pub capacities: BTreeMap<String, HeatCapacity>,
    /// Temperature in K of the whole body at time 0.
    pub initial: f64,
    /// Times of the results in s, ascending. The first one can be 0, the last one ends the calculation.
    pub output_times: Vec<f64>,
    /// Largest estimated error in K of one time step.
    pub tolerance: f64,
}

impl LoadCase {
    /// The loads in the form of the solver.
    pub fn loads(&self) -> ThermalLoads<'_> {
        fn values(courses: &BTreeMap<String, Course>) -> BTreeMap<String, Value<'_>> {
            let value = |course| match course {
                &Course::Constant(value) => Value::Uniform(value),
                Course::Table(pairs) => Value::Table(pairs),
            };
            courses.iter().map(|(name, course)| (name.clone(), value(course))).collect()
        }
        ThermalLoads {
            temperatures: values(&self.temperatures),
            ambient: values(&self.ambient),
            surroundings: values(&self.surroundings),
            fluxes: values(&self.fluxes),
            sources: values(&self.sources),
        }
    }
}

/// A problem file cannot be used.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ProblemError {
    /// The file cannot be read.
    #[error("cannot read {path}: {source}")]
    Io {
        /// File.
        path: PathBuf,
        /// Cause.
        source: std::io::Error,
    },
    /// The file is not valid TOML, or has a missing key, an unknown key or a value of the wrong type. The message
    /// contains the line.
    #[error("{0}")]
    Syntax(String),
    /// A mesh file cannot be used.
    #[error("{}", in_file(.path, .source))]
    MeshFile {
        /// File.
        path: PathBuf,
        /// Cause.
        source: MshError,
    },
    /// The parts of the mesh cannot be joined or tied. Their nodes and elements are [numbered](MeshData::join) one after another.
    #[error("the mesh of all parts: {0}")]
    Mesh(MeshError),
    /// The mesh cannot be split at the joints.
    #[error("the joints between parts: {0}")]
    Split(MeshError),
    /// The file has another format version.
    #[error("format {0} is not supported, only format 1")]
    Format(i64),
    /// A value is not usable, or a name inside the file does not match.
    #[error("{at}: {problem}")]
    Invalid {
        /// Keys leading to the value, joined by dots, such as `cases.operation.ambient.sink`.
        at: String,
        /// What is wrong.
        problem: String,
    },
    /// Names in the mesh that the problem neither uses nor lists as unused.
    #[error("the mesh has {kind} `{name}`, which the problem neither uses nor lists in `unused`")]
    UnusedName {
        /// `region`, `surface` or `node set`.
        kind: &'static str,
        /// Name in the mesh.
        name: String,
    },
    /// A name in the problem that stands for two groups of the mesh.
    #[error("{at}: `{name}` is the name of a surface and of a node set")]
    AmbiguousName {
        /// Keys leading to the name.
        at: String,
        /// Name in the problem.
        name: String,
    },
    /// A name in the problem that the mesh does not have.
    #[error("{at}: the mesh has no {kind} `{name}`")]
    UnknownName {
        /// Keys leading to the name.
        at: String,
        /// Kind of group expected.
        kind: &'static str,
        /// Name in the problem.
        name: String,
    },
}

fn in_file(path: &Path, error: &MshError) -> String {
    match error {
        // This one names the file itself.
        MshError::Io { .. } => error.to_string(),
        _ => format!("{}: {error}", path.display()),
    }
}

/// Kelvin at 0 °C.
const ZERO_CELSIUS: f64 = 273.15;

/// Read before everything else, because another version may have other keys.
#[derive(Deserialize)]
struct Version {
    format: i64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct File {
    #[serde(rename = "format")]
    _format: i64,
    /// Required in files.
    mesh: Option<MeshFiles>,
    #[serde(default)]
    unused: Vec<String>,
    #[serde(default)]
    pub ties: BTreeMap<String, TieEntry>,
    pub stress_free: Option<Temperature>,
    pub materials: BTreeMap<String, Material>,
    pub regions: BTreeMap<String, RegionEntry>,
    pub supports: Option<BTreeMap<String, SupportEntry>>,
    /// Before the first section, in place of the supports.
    #[serde(default)]
    pub inertia_relief: bool,
    #[serde(default)]
    convection: BTreeMap<String, f64>,
    #[serde(default)]
    radiation: BTreeMap<String, f64>,
    #[serde(default)]
    enclosures: BTreeMap<String, EnclosureEntry>,
    #[serde(default)]
    pub conductance: BTreeMap<String, f64>,
    #[serde(default)]
    pub stiffness: BTreeMap<String, StiffnessEntry>,
    transient: Option<TransientEntry>,
    cases: BTreeMap<String, Case>,
}

impl File {
    pub fn has_deformation(&self) -> bool {
        self.supports.is_some() || self.inertia_relief
    }
}

#[derive(Deserialize)]
#[serde(untagged, expecting = "expected the path of a mesh file or a list of paths")]
enum MeshFiles {
    One(PathBuf),
    Parts(Vec<PathBuf>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TieEntry {
    dependent: String,
    independent: String,
    max_gap: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StiffnessEntry {
    pub normal: f64,
    pub tangential: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EnclosureEntry {
    emissivities: BTreeMap<String, f64>,
    #[serde(default)]
    open: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TransientEntry {
    initial: Temperature,
    output_times: Vec<f64>,
    tolerance: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Material {
    conductivity: Option<Property<PrincipalValues>>,
    pub density: Option<f64>,
    specific_heat: Option<Property<f64>>,
    pub young: Option<Property<PrincipalValues>>,
    pub poisson: Option<Property<PoissonRatios>>,
    pub shear: Option<Property<Pairs>>,
    pub bulk: Option<Property<f64>>,
    pub expansion: Option<ExpansionEntry>,
}

#[derive(Clone, Deserialize)]
#[serde(untagged, expecting = "expected a number or a list of three numbers")]
pub(crate) enum PrincipalValues {
    Isotropic(f64),
    Orthotropic([f64; 3]),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RegionEntry {
    pub material: String,
    /// Not an array, because the TOML reader would drop surplus entries without an error.
    axes: Option<Vec<Vec<f64>>>,
    pub stress_free: Option<Temperature>,
    pub formulation: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Case {
    #[serde(default)]
    temperature: BTreeMap<String, TemperatureCourse>,
    #[serde(default)]
    ambient: BTreeMap<String, TemperatureCourse>,
    #[serde(default)]
    surroundings: BTreeMap<String, TemperatureCourse>,
    #[serde(default)]
    flux: BTreeMap<String, NumberCourse>,
    #[serde(default)]
    source: BTreeMap<String, NumberCourse>,
    #[serde(default)]
    pub displacement: BTreeMap<String, Vec<f64>>,
    #[serde(default)]
    pub pressure: BTreeMap<String, f64>,
    #[serde(default)]
    pub traction: BTreeMap<String, Vec<f64>>,
    #[serde(default)]
    pub force: BTreeMap<String, Vec<f64>>,
    #[serde(default)]
    pub body_force: BTreeMap<String, Vec<f64>>,
    pub gravity: Option<Vec<f64>>,
}

#[derive(Deserialize)]
#[serde(untagged, expecting = "expected a number in K or a text such as \"20 °C\"")]
pub(crate) enum Temperature {
    Kelvin(f64),
    WithUnit(String),
}

// The pairs are lists, because the TOML reader would drop surplus entries of a tuple without an error.

#[derive(Deserialize)]
#[serde(
    untagged,
    expecting = "expected a number in K or a text such as \"20 °C\", or a list of pairs [time, temperature]"
)]
enum TemperatureCourse {
    Constant(Temperature),
    /// Times are read like temperatures.
    Table(Vec<Vec<Temperature>>),
}

#[derive(Deserialize)]
#[serde(untagged, expecting = "expected a number or a list of pairs [time, value]")]
enum NumberCourse {
    Constant(f64),
    Table(Vec<Vec<f64>>),
}

/// Reads a problem file: which mesh, materials, boundary conditions and load cases to solve. Continue with [`Problem::read_mesh`].
///
/// # Format
/// The file is written in [TOML](https://toml.io):
///
/// ```toml
/// format = 1
/// mesh = "block.msh"              # relative to this file
/// unused = ["edge"]               # names in the mesh that have no role here
///
/// [materials.aluminium]
/// conductivity = 167.0            # W/(m K)
///
/// [materials.board]
/// conductivity = [20.0, 5.0, 0.4] # along the three material axes
///
/// [regions]
/// housing = { material = "aluminium" }
/// # The material axes 1, 2 and 3 as vectors in global coordinates.
/// board = { material = "board", axes = [[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]] }
///
/// [convection]                    # film coefficients in W/(m² K), the same for all cases
/// sink = 2500.0
///
/// [radiation]                     # emissivities, the same for all cases
/// cover = 0.9
///
/// [conductance]                   # of joints between parts in W/(m² K), the same for all cases
/// joint = 5000.0
///
/// [cases.operation]
/// ambient = { sink = "15 °C" }    # a plain number is in K
/// surroundings = { cover = "20 °C" } # what the surface radiates to
/// temperature = { base = 293.15 }
/// flux = { cover = 100.0 }        # W/m² into the body
/// source = { board = 6e5 }        # W/m³
/// ```
///
/// Parts can come from a mesh file each. Nodes at the same place are then not shared. [Ties](Mesh::with_ties) connect surfaces whose triangles do not match, perfectly or, with an entry in `conductance`, with a finite conductance for heat:
///
/// ```toml
/// mesh = ["board.msh", "chip.msh"]
///
/// [ties]
/// glue = { dependent = "chip_bottom", independent = "board_top" }
/// seat = { dependent = "ring_inside", independent = "shaft", max_gap = 2e-4 } # m, see `TiedSurfaces`
///
/// [conductance]
/// glue = 5000.0                   # W/(m² K)
/// ```
///
/// Surfaces that see each other exchange radiation in an [`Enclosure`]. One with an opening needs the temperature of what it sees there:
///
/// ```toml
/// [enclosures.housing]            # closed
/// emissivities = { lid_inside = 0.1, chip = 0.9 }
///
/// [enclosures.fins]
/// open = true
/// emissivities = { fin_sides = 0.85 }
///
/// [cases.operation]
/// surroundings = { fins = "20 °C" }
/// ```
///
/// A transient problem has a section for the time axis and heat capacities, and its loads may be lists of pairs of time
/// and value, linear in between. Two pairs with the same time make a jump:
///
/// ```toml
/// [transient]
/// initial = "20 °C"
/// output_times = [60.0, 600.0]    # s; the calculation ends at the last one
/// tolerance = 0.01                # K, for the error of one time step
///
/// [materials.aluminium]
/// conductivity = 167.0
/// density = 2700.0                # kg/m³
/// specific_heat = 900.0           # J/(kg K)
///
/// [cases.warmup]
/// source = { board = [[0.0, 0.0], [30.0, 6e5], [300.0, 6e5], [300.0, 0.0]] }
/// ```
///
/// All properties except the density can be lists of pairs of temperature and value, linear in between. For an orthotropic elasticity or one with a bulk modulus, this holds for the matrix instead of the constants. Every temperature of the result must lie within them. An expansion then needs the temperature
/// from which its coefficients count, which is not the one without stress:
///
/// ```toml
/// [materials.aluminium]
/// conductivity = [["20 °C", 167.0], ["100 °C", 175.0]]
/// expansion = { reference = "20 °C", table = [["-50 °C", 21.8e-6], ["100 °C", 23.9e-6]] }
/// ```
///
/// With supports, the problem also has a deformation, in a transient problem at every output time:
///
/// ```toml
/// stress_free = "20 °C"           # before the first section; regions can have their own
///
/// [materials.aluminium]
/// conductivity = 167.0
/// young = 70e9                    # Pa
/// poisson = 0.33
/// expansion = 23e-6               # 1/K
/// density = 2700.0                # kg/m³, only needed for gravity and inertia
///
/// [materials.board]
/// conductivity = [20.0, 5.0, 0.4]
/// young = [22e9, 19e9, 9e9]       # E1, E2, E3
/// poisson = { 12 = 0.15, 13 = 0.4, 23 = 0.38 } # ν_ij is the contraction along j under stress along i
/// shear = { 12 = 4e9, 13 = 2.5e9, 23 = 2.2e9 }
/// expansion = [14e-6, 17e-6, 45e-6]
///
/// [supports]                      # surfaces and node sets, the same for all cases
/// base = "fixed"
/// side = [[1.0, 0.0, 0.0]]        # held only along these directions
///
/// [cases.operation]
/// displacement = { base = [0.0, 0.0, 1e-6] } # m, of supports; others stay at zero
/// pressure = { cover = 1e5 }      # Pa, pushes on the body
/// traction = { side = [0.0, 1e4, 0.0] } # Pa
/// force = { tip = [0.0, 0.0, -1.0] } # N on every node of a node set
/// body_force = { board = [0.0, 0.0, -1e3] } # N/m³
/// gravity = [0.0, 0.0, -9.81]     # m/s²
/// ```
///
/// Parts of one mesh are bonded, except at surfaces with a stiffness. If there is a temperature, they need a conductance too:
///
/// ```toml
/// [stiffness]                     # of joints between parts in N/m³, the same for all cases
/// joint = { normal = 1e13, tangential = 4e12 } # without tangential stiffness, they slide
/// ```
///
/// A body without supports, such as one in free flight, has `inertia_relief = true` before the first section and no section `[supports]`. Then the loads accelerate it, and inertia balances them.
///
/// Rubber, silicone and similar materials hardly change their volume. They have an element of their own, for meshes of quadratic
/// elements, and can be given by their bulk modulus:
///
/// ```toml
/// [materials.silicone]
/// conductivity = 0.2
/// young = 2e6                     # Pa
/// bulk = 1e9                      # Pa, instead of `poisson`
/// expansion = 250e-6
///
/// [regions]
/// bond = { material = "silicone", formulation = "nearly_incompressible" }
/// ```
///
/// Regions with a Poisson's ratio of 0.49 or more must have a `formulation`, which can also be `"standard"`.
///
/// If no material has a conductivity, there is no temperature, only the deformation by mechanical loads.
///
/// Every case prescribes temperatures for the same names, because all cases share one matrix. Every region,
/// surface and node set of the mesh is used or listed in `unused`, so that a misspelt name or a forgotten condition
/// cannot go unnoticed; surfaces without a condition are insulated.
///
/// # Errors
/// If the file cannot be read, or is not valid. The message names the entry.
pub fn read_problem(path: impl AsRef<Path>) -> Result<Problem, ProblemError> {
    let path = path.as_ref();
    let text =
        std::fs::read_to_string(path).map_err(|source| ProblemError::Io { path: path.into(), source })?;
    let mut problem = parse_problem(&text)?;
    if let Some(directory) = path.parent() {
        problem.meshes.iter_mut().for_each(|mesh| *mesh = directory.join(&*mesh));
    }
    Ok(problem)
}

/// Parses the text of a problem file as [`read_problem`] does. The paths of the meshes are returned as written.
///
/// # Errors
/// If the text is not valid. The message names the entry.
pub fn parse_problem(text: &str) -> Result<Problem, ProblemError> {
    let syntax = |error: toml::de::Error| ProblemError::Syntax(error.to_string().trim_end().into());
    let version: Version = toml::from_str(text).map_err(syntax)?;
    if version.format != 1 {
        return Err(ProblemError::Format(version.format));
    }
    let file: File = toml::from_str(text).map_err(syntax)?;
    if file.mesh.is_none() {
        return Err(ProblemError::Syntax("missing field `mesh`".into()));
    }
    problem(file)
}

/// The problem that the entries describe.
fn problem(file: File) -> Result<Problem, ProblemError> {
    let has_temperature = has_temperature(&file)?;
    let mut model = ConductionModel::default();
    for (name, region) in &file.regions {
        let Some(material) = file.materials.get(&region.material) else {
            let problem = format!("there is no material `{}`", region.material);
            return Err(invalid(format!("regions.{name}.material"), problem));
        };
        if let Some(conductivity) = conductivity(name, region, material)? {
            model.conductivities.insert(name.clone(), conductivity);
        }
    }
    if let Some(name) = file.materials.keys().find(|name| file.regions.values().all(|r| r.material != **name))
    {
        return Err(invalid(format!("materials.{name}"), "no region has this material"));
    }
    for (name, material) in &file.materials {
        let density = material.density.as_ref().map(|value| vec![value]);
        let specific_heat = material.specific_heat.as_ref().map(Property::values);
        for (key, values) in [("density", density), ("specific_heat", specific_heat)] {
            let at = || format!("materials.{name}.{key}");
            let Some(values) = values else {
                if file.transient.is_some() {
                    return Err(invalid(at(), "missing, but needed for a transient problem"));
                }
                continue;
            };
            if let Some(value) = values.into_iter().find(|value| !(**value > 0.0 && value.is_finite())) {
                return Err(invalid(at(), format!("must be positive and finite, not {value}")));
            }
        }
    }
    for (name, &value) in &file.convection {
        if !(value > 0.0 && value.is_finite()) {
            let problem = format!("a film coefficient must be positive and finite, not {value}");
            return Err(invalid(format!("convection.{name}"), problem));
        }
    }
    model.film_coefficients = file.convection.clone();
    check_emissivities("radiation", &file.radiation)?;
    model.emissivities = file.radiation.clone();
    for (name, EnclosureEntry { emissivities, open }) in &file.enclosures {
        let at = format!("enclosures.{name}");
        if emissivities.is_empty() {
            return Err(invalid(format!("{at}.emissivities"), "an enclosure needs at least one surface"));
        }
        check_emissivities(&format!("{at}.emissivities"), emissivities)?;
        // Both would have their temperature under the same name in `surroundings`.
        if *open && file.radiation.contains_key(name) {
            return Err(invalid(at, "a surface in `radiation` has the same name"));
        }
        let surfaces = emissivities.clone();
        let enclosure = if *open { Enclosure::open(surfaces) } else { Enclosure::closed(surfaces) };
        model.enclosures.insert(name.clone(), enclosure);
    }
    for (name, &value) in &file.conductance {
        if !(value >= 0.0 && value.is_finite()) {
            let problem = format!("a conductance must be zero or positive and finite, not {value}");
            return Err(invalid(format!("conductance.{name}"), problem));
        }
    }
    model.conductances = file.conductance.clone();
    let elastic = elastic_model(&file, has_temperature)?;

    let Some((first_name, first)) = file.cases.first_key_value() else {
        return Err(invalid("cases", "there is no load case"));
    };
    model.prescribed = first.temperature.keys().cloned().collect();
    let mut file_names = BTreeSet::new();
    let mut cases = Vec::new();
    for (name, case) in &file.cases {
        let at = format!("cases.{name}");
        // Names of result files, also on file systems that ignore upper and lower case.
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
            return Err(invalid(at, "the name of a case may contain only letters, digits, `-` and `_`"));
        }
        if !file_names.insert(name.to_lowercase()) {
            return Err(invalid(at, "another case has the same name apart from upper and lower case"));
        }
        if !case.temperature.keys().eq(&model.prescribed) {
            let problem =
                format!("all cases must prescribe temperatures for the same names as `{first_name}`");
            return Err(invalid(format!("{at}.temperature"), problem));
        }
        let open = model.enclosures.iter().filter(|(_, enclosure)| enclosure.is_open).map(|(name, _)| name);
        let exchanging: [(_, _, BTreeSet<&String>, _); 2] = [
            (
                "ambient",
                &case.ambient,
                model.film_coefficients.keys().collect(),
                "there is no film coefficient in `convection`",
            ),
            (
                "surroundings",
                &case.surroundings,
                model.emissivities.keys().chain(open).collect(),
                "there is neither an emissivity in `radiation` nor an open enclosure of this name",
            ),
        ];
        for (key, temperatures, names, problem) in exchanging {
            if let Some(name) = temperatures.keys().find(|name| !names.contains(name)) {
                return Err(invalid(format!("{at}.{key}.{name}"), problem));
            }
            if let Some(name) = names.into_iter().find(|name| !temperatures.contains_key(*name)) {
                let problem = format!("there is no temperature for `{name}`");
                return Err(invalid(format!("{at}.{key}"), problem));
            }
        }
        if let Some(region) = case.source.keys().find(|r| !file.regions.contains_key(*r)) {
            return Err(invalid(format!("{at}.source.{region}"), "there is no such region in `regions`"));
        }
        let is_steady = file.transient.is_none();
        let case = LoadCase {
            temperatures: courses(&format!("{at}.temperature"), &case.temperature, is_steady)?,
            ambient: courses(&format!("{at}.ambient"), &case.ambient, is_steady)?,
            surroundings: courses(&format!("{at}.surroundings"), &case.surroundings, is_steady)?,
            fluxes: courses(&format!("{at}.flux"), &case.flux, is_steady)?,
            sources: courses(&format!("{at}.source"), &case.source, is_steady)?,
            mechanical: mechanical_loads(&at, case, &file, elastic.as_ref())?,
        };
        cases.push((name.clone(), case));
    }
    let transient = file.transient.as_ref().map(|entry| transient(entry, &file)).transpose()?;

    let meshes = match file.mesh {
        None => Vec::new(),
        Some(MeshFiles::One(path)) => vec![path],
        Some(MeshFiles::Parts(paths)) if paths.is_empty() => {
            return Err(invalid("mesh", "the list is empty"));
        }
        Some(MeshFiles::Parts(paths)) => paths,
    };
    let tie = |(name, TieEntry { dependent, independent, max_gap }): (String, TieEntry)| {
        let surfaces = TiedSurfaces::new(name, dependent, independent);
        match max_gap {
            Some(max_gap) => surfaces.with_max_gap(max_gap),
            None => surfaces,
        }
    };
    let ties = file.ties.into_iter().map(tie).collect();
    let inertia_relief = file.inertia_relief;
    let problem =
        Problem { meshes, ties, unused: file.unused, model, elastic, inertia_relief, cases, transient };
    if let Some(used) = problem.uses().iter().find(|used| problem.unused.iter().any(|name| name == used.name))
    {
        return Err(invalid("unused", format!("`{}` is used in {}", used.name, used.at)));
    }
    Ok(problem)
}

/// Role of a surface or node set.
struct Use<'a> {
    name: &'a str,
    /// Keys in the file that give the role.
    at: String,
    kind: Kind,
}

/// Groups that can have a role.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Surface,
    NodeSet,
    Any,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Surface => "surface",
            Self::NodeSet => "node set",
            Self::Any => "surface or node set",
        }
    }
}

impl Problem {
    /// Reads a problem from data of another format or program, such as JSON, with the same entries as a [problem file](read_problem).
    ///
    /// Entries that are not used must be left out instead of being null. Only `mesh` is optional here. Without it, [`build_mesh`](Self::build_mesh) takes a mesh from memory. Paths are kept as written.
    ///
    /// ```
    /// # use thermo_fem_io::Problem;
    /// let text = r#"{
    ///     "format": 1,
    ///     "materials": { "steel": { "conductivity": 15.0 } },
    ///     "regions": { "plate": { "material": "steel" } },
    ///     "cases": { "cooled": { "temperature": { "base": "20 °C" }, "flux": { "top": 100.0 } } }
    /// }"#;
    /// let problem = Problem::from_description(&mut serde_json::Deserializer::from_str(text))?;
    /// assert!(problem.has_temperature());
    /// # Ok::<(), thermo_fem_io::ProblemError>(())
    /// ```
    ///
    /// # Errors
    /// If the description is not valid. The message names the entry.
    pub fn from_description<'de, D: Deserializer<'de>>(description: D) -> Result<Self, ProblemError> {
        // Errors of this form name the entry, those of most others only a position in the text.
        let entries =
            Entry::deserialize(description).map_err(|error| ProblemError::Syntax(error.to_string()))?;
        let entries = entries.into_value("")?;
        let syntax = |error: toml::de::Error| ProblemError::Syntax(error.to_string().trim_end().into());
        let version: Version = entries.clone().try_into().map_err(syntax)?;
        if version.format != 1 {
            return Err(ProblemError::Format(version.format));
        }
        problem(entries.try_into().map_err(syntax)?)
    }

    /// Whether heat conduction is part of the problem. If not, it is purely mechanical.
    pub fn has_temperature(&self) -> bool {
        !self.model.conductivities.is_empty()
    }

    /// Prepares the calculation of the deformation, with supports or [without](Self::inertia_relief). `None` for a purely thermal problem.
    ///
    /// # Errors
    /// Those of [`Elastostatics::new`] and [`Elastostatics::unsupported`].
    pub fn elastostatics<'a>(
        &self,
        mesh: &'a Mesh,
        solver: &dyn LinearSolver,
    ) -> Result<Option<Elastostatics<'a>>, ElasticError> {
        let prepare = if self.inertia_relief { Elastostatics::unsupported } else { Elastostatics::new };
        self.elastic.as_ref().map(|model| prepare(mesh, model, solver)).transpose()
    }

    /// Reads the mesh files, connects the parts by the [`ties`](Self::ties), and [prepares](Self::prepare_mesh) the mesh.
    ///
    /// # Errors
    /// If a file cannot be used, the parts cannot be tied, or for the reasons of [`prepare_mesh`](Self::prepare_mesh).
    pub fn read_mesh(&self) -> Result<Mesh, ProblemError> {
        let read = |path: &PathBuf| {
            read_msh_data(path).map_err(|source| ProblemError::MeshFile { path: path.clone(), source })
        };
        if self.meshes.is_empty() {
            return Err(invalid("mesh", "missing, so there is no file to read"));
        }
        let parts = self.meshes.iter().map(read).collect::<Result<Vec<_>, _>>()?;
        let data = MeshData::join(parts).map_err(|error| self.locate(error, read))?;
        self.connect(data, |error| self.locate(error, read))
    }

    /// Builds the mesh from data in memory instead of files: connects the parts by the [`ties`](Self::ties), and [prepares](Self::prepare_mesh) the mesh. [`MeshData::join`] puts several parts together.
    ///
    /// # Errors
    /// If the data are not valid, the parts cannot be tied, or for the reasons of [`prepare_mesh`](Self::prepare_mesh).
    pub fn build_mesh(&self, data: MeshData) -> Result<Mesh, ProblemError> {
        self.connect(data, ProblemError::Mesh)
    }

    fn connect(
        &self,
        data: MeshData,
        describe: impl FnOnce(MeshError) -> ProblemError,
    ) -> Result<Mesh, ProblemError> {
        for tie in &self.ties {
            for (side, name) in [("dependent", &tie.dependent), ("independent", &tie.independent)] {
                if !data.surfaces.iter().any(|(surface, _)| surface == name) {
                    let (at, name) = (format!("ties.{}.{side}", tie.name), name.clone());
                    return Err(ProblemError::UnknownName { at, kind: "surface", name });
                }
            }
        }
        match Mesh::with_ties(data, &self.ties) {
            Ok(mesh) => self.prepare_mesh(mesh),
            Err(error) => Err(describe(error)),
        }
    }

    /// The file that causes an error of the whole mesh, because only its own numbers and not those of all parts help there. An error of another kind in a part alone can come from the missing parts.
    fn locate(
        &self,
        error: MeshError,
        read: impl Fn(&PathBuf) -> Result<MeshData, ProblemError>,
    ) -> ProblemError {
        for path in &self.meshes {
            let Ok(data) = read(path) else { continue };
            let is_here = |name: &String| data.surfaces.iter().any(|(surface, _)| surface == name);
            let (mut ties, mut is_tied_to_others) = (Vec::new(), false);
            for tie in &self.ties {
                match (is_here(&tie.dependent), is_here(&tie.independent)) {
                    (true, true) => ties.push(tie.clone()),
                    (false, false) => {}
                    _ => is_tied_to_others = true,
                }
            }
            // Without the ties to other parts, nodes that they allow to coincide look like a mistake.
            if is_tied_to_others && matches!(error, MeshError::CoincidentNodes { .. }) {
                continue;
            }
            if let Err(own) = Mesh::with_ties(data, &ties)
                && discriminant(&own) == discriminant(&error)
            {
                return ProblemError::MeshFile { path: path.clone(), source: MshError::Mesh(own) };
            }
        }
        ProblemError::Mesh(error)
    }

    /// Checks that the mesh belongs to the problem, and [splits](Mesh::split) it at the joints with a conductance or a stiffness. Solve with the mesh returned. It must already have the [`ties`](Self::ties), as after [`read_mesh`](Self::read_mesh) or [`Mesh::with_ties`].
    ///
    /// # Errors
    /// If a name occurs only in the problem or only in the mesh, except for those in [`unused`](Self::unused), or if a joint does not lie between two regions.
    pub fn prepare_mesh(&self, mesh: Mesh) -> Result<Mesh, ProblemError> {
        self.check_names(&mesh)?;
        let joints: BTreeSet<_> = self.joints().map(|(_, name)| name.as_str()).collect();
        let joints: Vec<_> = joints.into_iter().collect();
        if joints.is_empty() {
            return Ok(mesh);
        }
        mesh.split(&joints).map_err(ProblemError::Split)
    }

    /// Surfaces at which the mesh is split, with the section that names them. They can have a conductance, a stiffness or both. Other conductances are those of ties.
    fn joints(&self) -> impl Iterator<Item = (&'static str, &String)> {
        let is_tie = |name: &String| self.ties.iter().any(|tie| tie.name == *name);
        let conductances = self.model.conductances.keys().filter(move |name| !is_tie(name));
        let stiffnesses = self.elastic.iter().flat_map(|model| model.joints.keys());
        conductances.map(|name| ("conductance", name)).chain(stiffnesses.map(|name| ("stiffness", name)))
    }

    fn check_names(&self, mesh: &Mesh) -> Result<(), ProblemError> {
        for tie in &self.ties {
            if !mesh.tie(&tie.name).is_some_and(|found| {
                (found.dependent(), found.independent()) == (&tie.dependent[..], &tie.independent[..])
            }) {
                return Err(invalid(format!("ties.{}", tie.name), "the mesh was built without this tie"));
            }
        }
        if let Some(tie) = mesh.ties().iter().find(|tie| !self.ties.iter().any(|t| t.name == tie.name())) {
            return Err(invalid("ties", format!("the tie `{}` of the mesh is missing", tie.name())));
        }
        let elastic = self.elastic.iter().flat_map(|model| model.elasticities.keys());
        let regions: BTreeSet<&String> = self.model.conductivities.keys().chain(elastic).collect();
        if let Some(name) = regions.iter().find(|name| mesh.region(name).is_none()) {
            let name = (*name).clone();
            return Err(ProblemError::UnknownName { at: "regions".into(), kind: "region", name });
        }
        if let Some(region) = mesh.regions().iter().find(|r| !regions.iter().any(|name| *name == r.name())) {
            let problem = format!("the region `{}` of the mesh has no material", region.name());
            return Err(invalid("regions", problem));
        }
        let uses = self.uses();
        let unused = |name| Use { name, at: "unused".into(), kind: Kind::Any };
        for Use { name, at, kind } in
            uses.iter().chain(&self.unused.iter().map(|n| unused(n)).collect::<Vec<_>>())
        {
            let (is_surface, is_node_set) = (mesh.surface(name).is_some(), mesh.node_set(name).is_some());
            let is_known = match kind {
                Kind::Surface => is_surface,
                Kind::NodeSet => is_node_set,
                Kind::Any => is_surface || is_node_set,
            };
            if !is_known {
                let (at, name) = (at.clone(), (*name).to_owned());
                return Err(ProblemError::UnknownName { at, kind: kind.name(), name });
            }
            if at != "unused" && is_surface && is_node_set {
                return Err(ProblemError::AmbiguousName { at: at.clone(), name: (*name).to_owned() });
            }
        }
        let regions = mesh.element_regions();
        for (section, name) in self.joints() {
            // Otherwise neither the results nor the direction of the heat or force would tell the two sides apart.
            let is_between = |facet: &Facet| {
                facet.opposite.is_some_and(|other| regions[other.element] != regions[facet.face.element])
            };
            if mesh.surface(name).is_some_and(|surface| !surface.facets().iter().all(is_between)) {
                let problem = "the surface does not lie between two regions everywhere";
                return Err(invalid(format!("{section}.{name}"), problem));
            }
        }
        let is_free = |name: &str| {
            !uses.iter().any(|used| used.name == name) && !self.unused.iter().any(|unused| unused == name)
        };
        let surfaces = mesh.surfaces().iter().map(|surface| ("surface", surface.name()));
        let node_sets = mesh.node_sets().iter().map(|set| ("node set", set.name()));
        match surfaces.chain(node_sets).find(|(_, name)| is_free(name)) {
            Some((kind, name)) => Err(ProblemError::UnusedName { kind, name: name.into() }),
            None => Ok(()),
        }
    }

    /// All roles of surfaces and node sets, those that all cases share first.
    fn uses(&self) -> Vec<Use<'_>> {
        fn add<'a, T>(uses: &mut Vec<Use<'a>>, at: &str, kind: Kind, names: &'a BTreeMap<String, T>) {
            uses.extend(names.keys().map(|name| Use { name, at: at.into(), kind }));
        }
        let mut uses = Vec::new();
        for TiedSurfaces { name: tie, dependent, independent, .. } in &self.ties {
            for (side, name) in [("dependent", dependent), ("independent", independent)] {
                uses.push(Use { name, at: format!("ties.{tie}.{side}"), kind: Kind::Surface });
            }
        }
        uses.extend(self.joints().map(|(section, name)| Use {
            name,
            at: section.into(),
            kind: Kind::Surface,
        }));
        add(&mut uses, "radiation", Kind::Surface, &self.model.emissivities);
        for (name, enclosure) in &self.model.enclosures {
            let at = format!("enclosures.{name}.emissivities");
            add(&mut uses, &at, Kind::Surface, &enclosure.emissivities);
        }
        add(&mut uses, "convection", Kind::Surface, &self.model.film_coefficients);
        for (case, loads) in &self.cases {
            let at = |key: &str| format!("cases.{case}.{key}");
            add(&mut uses, &at("flux"), Kind::Surface, &loads.fluxes);
            add(&mut uses, &at("pressure"), Kind::Surface, &loads.mechanical.pressures);
            add(&mut uses, &at("traction"), Kind::Surface, &loads.mechanical.tractions);
            add(&mut uses, &at("force"), Kind::NodeSet, &loads.mechanical.forces);
            add(&mut uses, &at("temperature"), Kind::Any, &loads.temperatures);
        }
        if let Some(model) = &self.elastic {
            add(&mut uses, "supports", Kind::Any, &model.supports);
        }
        uses
    }
}

pub(crate) fn invalid(at: impl Into<String>, problem: impl Into<String>) -> ProblemError {
    ProblemError::Invalid { at: at.into(), problem: problem.into() }
}

fn check_emissivities(at: &str, emissivities: &BTreeMap<String, f64>) -> Result<(), ProblemError> {
    match emissivities.iter().find(|(_, value)| !(**value > 0.0 && **value <= 1.0)) {
        Some((name, value)) => {
            let problem = format!("an emissivity must be above 0 and at most 1, not {value}");
            Err(invalid(format!("{at}.{name}"), problem))
        }
        None => Ok(()),
    }
}

/// Whether the materials conduct heat. Then all must, and if not, nothing else may describe heat.
fn has_temperature(file: &File) -> Result<bool, ProblemError> {
    let is_given = file.materials.values().any(|material| material.conductivity.is_some());
    if is_given || !file.has_deformation() {
        return match file.materials.iter().find(|(_, material)| material.conductivity.is_none()) {
            Some((name, _)) => Err(invalid(format!("materials.{name}.conductivity"), "missing")),
            None => Ok(true),
        };
    }
    let mut given = vec![
        ("convection".to_owned(), !file.convection.is_empty()),
        ("radiation".to_owned(), !file.radiation.is_empty()),
        ("enclosures".to_owned(), !file.enclosures.is_empty()),
        ("conductance".to_owned(), !file.conductance.is_empty()),
        ("transient".to_owned(), file.transient.is_some()),
        ("stress_free".to_owned(), file.stress_free.is_some()),
    ];
    for (name, region) in &file.regions {
        given.push((format!("regions.{name}.stress_free"), region.stress_free.is_some()));
    }
    for (name, case) in &file.cases {
        for (key, is_given) in [
            ("temperature", !case.temperature.is_empty()),
            ("ambient", !case.ambient.is_empty()),
            ("surroundings", !case.surroundings.is_empty()),
            ("flux", !case.flux.is_empty()),
            ("source", !case.source.is_empty()),
        ] {
            given.push((format!("cases.{name}.{key}"), is_given));
        }
    }
    match given.into_iter().find(|(_, is_given)| *is_given) {
        Some((at, _)) => {
            Err(invalid(at, "only used for temperatures, which need the conductivity of the materials"))
        }
        None => Ok(false),
    }
}

/// Material axes of a region.
pub(crate) fn orientation(name: &str, region: &RegionEntry) -> Result<Orientation, ProblemError> {
    let Some(axes) = &region.axes else { return Ok(Orientation::GLOBAL) };
    let error = |problem| invalid(format!("regions.{name}.axes"), problem);
    let axes: Vec<[f64; 3]> = axes.iter().filter_map(|axis| axis.as_slice().try_into().ok()).collect();
    let axes: [[f64; 3]; 3] =
        axes.try_into().map_err(|_| error("expected three axes with three components each"))?;
    // The file lists the axes one after another; they are the columns of the matrix.
    Orientation::from_matrix([0, 1, 2].map(|i| axes.map(|axis| axis[i])))
        .map_err(|_| error("the axes must be perpendicular unit vectors, right-handed"))
}

fn conductivity(
    name: &str,
    region: &RegionEntry,
    material: &Material,
) -> Result<Option<Conductivity>, ProblemError> {
    let orientation = orientation(name, region)?;
    let constant = |value: &PrincipalValues| match value {
        PrincipalValues::Isotropic(value) => Conductivity::isotropic(*value),
        PrincipalValues::Orthotropic(values) => Conductivity::orthotropic(*values, &orientation),
    };
    match &material.conductivity {
        None => return Ok(None),
        Some(Property::Constant(value)) => constant(value),
        Some(Property::Table(table)) => table.map(constant).and_then(Conductivity::table),
    }
    .map(Some)
    .map_err(|error| invalid(format!("materials.{}.conductivity", region.material), error.to_string()))
}

fn transient(entry: &TransientEntry, file: &File) -> Result<Transient, ProblemError> {
    let error = |key: &str, problem: String| invalid(format!("transient.{key}"), problem);
    let initial = entry.initial.kelvin().map_err(|problem| error("initial", problem))?;
    let times = &entry.output_times;
    let is_ascending = times.windows(2).all(|pair| pair[0] < pair[1]);
    let is_valid = times.first().is_some_and(|&first| first >= 0.0)
        && times.last().is_some_and(|&last| last > 0.0 && last.is_finite());
    if !(is_ascending && is_valid) {
        return Err(error("output_times", "expected ascending times from 0 on, the last one after 0".into()));
    }
    if !(entry.tolerance > 0.0 && entry.tolerance.is_finite()) {
        return Err(error("tolerance", format!("must be positive and finite, not {}", entry.tolerance)));
    }
    let mut capacities = BTreeMap::new();
    for (name, region) in &file.regions {
        let material = file.materials.get(&region.material);
        if let Some((density, heat)) = material.and_then(|m| m.density.zip(m.specific_heat.as_ref())) {
            let capacity = match heat {
                Property::Constant(heat) => HeatCapacity::constant(density * heat),
                Property::Table(table) => table.map(|heat| Ok(density * heat)).and_then(HeatCapacity::table),
            };
            // Each is valid on its own, but the product can overflow.
            let capacity = capacity.map_err(|error| {
                invalid(format!("materials.{}.specific_heat", region.material), error.to_string())
            })?;
            capacities.insert(name.clone(), capacity);
        }
    }
    Ok(Transient { capacities, initial, output_times: times.clone(), tolerance: entry.tolerance })
}

impl Temperature {
    /// Absolute temperature in K, or what is wrong.
    pub fn kelvin(&self) -> Result<f64, String> {
        let kelvin = match self {
            Temperature::Kelvin(value) => Some(*value),
            Temperature::WithUnit(text) => parse_temperature(text),
        };
        match kelvin {
            None => Err("expected a number followed by `°C`, `degC` or `K`".into()),
            Some(value) if value > 0.0 && value.is_finite() => Ok(value),
            Some(value) => Err(format!("{value} K is not an absolute temperature")),
        }
    }
}

/// Entry of a load in the file, as a constant or as pairs of time and value.
trait CourseEntry {
    fn read(&self) -> Result<Course, String>;
}

impl CourseEntry for TemperatureCourse {
    fn read(&self) -> Result<Course, String> {
        let pairs = match self {
            Self::Constant(value) => return value.kelvin().map(Course::Constant),
            Self::Table(pairs) => pairs,
        };
        let pair = |pair: &Vec<Temperature>| match &pair[..] {
            [Temperature::Kelvin(time), value] => Ok((*time, value.kelvin()?)),
            _ => Err("expected pairs of a time in s and a temperature".into()),
        };
        table(pairs.iter().map(pair).collect::<Result<_, String>>()?)
    }
}

impl CourseEntry for NumberCourse {
    fn read(&self) -> Result<Course, String> {
        let finite = |value: f64| {
            if value.is_finite() { Ok(value) } else { Err(format!("{value} is not a finite number")) }
        };
        let pairs = match self {
            Self::Constant(value) => return finite(*value).map(Course::Constant),
            Self::Table(pairs) => pairs,
        };
        let pair = |pair: &Vec<f64>| match pair[..] {
            [time, value] => Ok((time, finite(value)?)),
            _ => Err("expected pairs of a time in s and a value".into()),
        };
        table(pairs.iter().map(pair).collect::<Result<_, String>>()?)
    }
}

/// Checks the times here and not only in the solver, which would find an error in the last load case after solving the others.
fn table(pairs: Vec<(f64, f64)>) -> Result<Course, String> {
    if pairs.is_empty() {
        return Err("the list is empty".into());
    }
    if let Some((time, _)) = pairs.iter().find(|(time, _)| !time.is_finite()) {
        return Err(format!("the time {time} is not a finite number"));
    }
    if let Some(pair) = pairs.windows(2).find(|pair| pair[0].0 > pair[1].0) {
        return Err(format!("the time {} comes after {}", pair[1].0, pair[0].0));
    }
    match pairs.windows(3).find(|three| three[0].0 == three[2].0) {
        Some(three) => Err(format!("the time {} occurs more than twice", three[0].0)),
        None => Ok(Course::Table(pairs)),
    }
}

fn courses(
    at: &str,
    entries: &BTreeMap<String, impl CourseEntry>,
    is_steady: bool,
) -> Result<BTreeMap<String, Course>, ProblemError> {
    let read = |(name, entry): (&String, _)| {
        let course = CourseEntry::read(entry).and_then(|course| match course {
            Course::Table(_) if is_steady => Err("a list of times needs the section `[transient]`".into()),
            course => Ok(course),
        });
        match course {
            Ok(course) => Ok((name.clone(), course)),
            Err(problem) => Err(invalid(format!("{at}.{name}"), problem)),
        }
    };
    entries.iter().map(read).collect()
}

/// Temperature in K from a number with its unit.
fn parse_temperature(text: &str) -> Option<f64> {
    let units = [("°C", ZERO_CELSIUS), ("degC", ZERO_CELSIUS), ("K", 0.0)];
    let (number, zero) =
        units.iter().find_map(|(unit, zero)| Some((text.trim().strip_suffix(unit)?, zero)))?;
    Some(number.trim().parse::<f64>().ok()? + zero)
}

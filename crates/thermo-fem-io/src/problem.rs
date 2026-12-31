//! Problem files: which mesh, materials, boundary conditions and load cases to solve.
//!
//! ```toml
//! format = 1
//! mesh = "block.msh"              # relative to this file
//! unused = ["edge"]               # names in the mesh that have no role here
//!
//! [materials.aluminium]
//! conductivity = 167.0            # W/(m K)
//!
//! [materials.board]
//! conductivity = [20.0, 5.0, 0.4] # along the three material axes
//!
//! [regions]
//! housing = { material = "aluminium" }
//! # The material axes 1, 2 and 3 as vectors in global coordinates.
//! board = { material = "board", axes = [[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]] }
//!
//! [convection]                    # film coefficients in W/(m² K), the same for all cases
//! sink = 2500.0
//!
//! [radiation]                     # emissivities, the same for all cases
//! cover = 0.9
//!
//! [conductance]                   # of joints between parts in W/(m² K), the same for all cases
//! joint = 5000.0
//!
//! [cases.operation]
//! ambient = { sink = "15 °C" }    # a plain number is in K
//! surroundings = { cover = "20 °C" } # what the surface radiates to
//! temperature = { base = 293.15 }
//! flux = { cover = 100.0 }        # W/m² into the body
//! source = { board = 6e5 }        # W/m³
//! ```
//!
//! A transient problem has a section for the time axis and heat capacities, and its loads may be lists of pairs of time
//! and value, linear in between. Two pairs with the same time make a jump:
//!
//! ```toml
//! [transient]
//! initial = "20 °C"
//! output_times = [60.0, 600.0]    # s; the calculation ends at the last one
//! tolerance = 0.01                # K, for the error of one time step
//!
//! [materials.aluminium]
//! conductivity = 167.0
//! density = 2700.0                # kg/m³
//! specific_heat = 900.0           # J/(kg K)
//!
//! [cases.warmup]
//! source = { board = [[0.0, 0.0], [30.0, 6e5], [300.0, 6e5], [300.0, 0.0]] }
//! ```
//!
//! Every case prescribes temperatures for the same names, because all cases share one matrix. Every region,
//! surface and node set of the mesh is used or listed in `unused`, so that a misspelt name or a forgotten condition
//! cannot go unnoticed; surfaces without a condition are insulated.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use thermo_fem::material::{Conductivity, Orientation};
use thermo_fem::mesh::{Facet, Mesh};
use thermo_fem::thermal::{ConductionModel, ThermalLoads, Value};

/// Content of a problem file.
#[derive(Debug, Clone)]
pub struct Problem {
    /// Mesh file. [`read_problem`] resolves it relative to the problem file.
    pub mesh: PathBuf,
    /// Names in the mesh that are deliberately not used.
    pub unused: Vec<String>,
    /// Conductivities, film coefficients, emissivities, conductances and prescribed names.
    pub model: ConductionModel,
    /// Load cases by name, in alphabetical order. There is at least one.
    pub cases: Vec<(String, LoadCase)>,
    /// Time axis and heat capacities of a transient problem, None for a steady one.
    pub transient: Option<Transient>,
}

/// Loads and prescribed values of one case. Keys are names in the mesh.
#[derive(Debug, Clone, Default)]
pub struct LoadCase {
    /// Prescribed temperatures in K.
    pub temperatures: BTreeMap<String, Course>,
    /// Ambient temperatures in K.
    pub ambient: BTreeMap<String, Course>,
    /// Temperature in K of what surfaces radiate to.
    pub surroundings: BTreeMap<String, Course>,
    /// Heat fluxes in W/m² into the body.
    pub fluxes: BTreeMap<String, Course>,
    /// Heat sources in W/m³.
    pub sources: BTreeMap<String, Course>,
}

/// Course of a load in time.
#[derive(Debug, Clone, PartialEq)]
pub enum Course {
    /// The same at all times.
    Constant(f64),
    /// Pairs of time in s and value, as in [`Value::Table`]. Only in transient problems.
    Table(Vec<(f64, f64)>),
}

/// What a transient problem has in addition to a steady one.
#[derive(Debug, Clone)]
pub struct Transient {
    /// Heat capacity per volume in J/(m³ K) of every region.
    pub capacities: BTreeMap<String, f64>,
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

/// Kelvin at 0 °C.
const ZERO_CELSIUS: f64 = 273.15;

/// Read before everything else, because another version may have other keys.
#[derive(Deserialize)]
struct Version {
    format: i64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    #[serde(rename = "format")]
    _format: i64,
    mesh: PathBuf,
    #[serde(default)]
    unused: Vec<String>,
    materials: BTreeMap<String, Material>,
    regions: BTreeMap<String, RegionEntry>,
    #[serde(default)]
    convection: BTreeMap<String, f64>,
    #[serde(default)]
    radiation: BTreeMap<String, f64>,
    #[serde(default)]
    conductance: BTreeMap<String, f64>,
    transient: Option<TransientEntry>,
    cases: BTreeMap<String, Case>,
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
struct Material {
    conductivity: PrincipalValues,
    density: Option<f64>,
    specific_heat: Option<f64>,
}

#[derive(Deserialize)]
#[serde(untagged, expecting = "expected a number or a list of three numbers")]
enum PrincipalValues {
    Isotropic(f64),
    Orthotropic([f64; 3]),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RegionEntry {
    material: String,
    /// Not an array, because the TOML reader would drop surplus entries without an error.
    axes: Option<Vec<Vec<f64>>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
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
}

#[derive(Deserialize)]
#[serde(untagged, expecting = "expected a number in K or a text such as \"20 °C\"")]
enum Temperature {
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

/// Reads a problem file.
pub fn read_problem(path: impl AsRef<Path>) -> Result<Problem, ProblemError> {
    let path = path.as_ref();
    let text =
        std::fs::read_to_string(path).map_err(|source| ProblemError::Io { path: path.into(), source })?;
    let mut problem = parse_problem(&text)?;
    if let Some(directory) = path.parent() {
        problem.mesh = directory.join(problem.mesh);
    }
    Ok(problem)
}

/// Parses the text of a problem file. The path of the mesh is returned as written.
pub fn parse_problem(text: &str) -> Result<Problem, ProblemError> {
    let syntax = |error: toml::de::Error| ProblemError::Syntax(error.to_string().trim_end().into());
    let version: Version = toml::from_str(text).map_err(syntax)?;
    if version.format != 1 {
        return Err(ProblemError::Format(version.format));
    }
    let file: File = toml::from_str(text).map_err(syntax)?;

    let mut model = ConductionModel::default();
    for (name, region) in &file.regions {
        let Some(material) = file.materials.get(&region.material) else {
            let problem = format!("there is no material `{}`", region.material);
            return Err(invalid(format!("regions.{name}.material"), problem));
        };
        model.conductivities.insert(name.clone(), conductivity(name, region, material)?);
    }
    if let Some(name) = file.materials.keys().find(|name| file.regions.values().all(|r| r.material != **name))
    {
        return Err(invalid(format!("materials.{name}"), "no region has this material"));
    }
    for (name, material) in &file.materials {
        for (key, value) in [("density", material.density), ("specific_heat", material.specific_heat)] {
            let at = || format!("materials.{name}.{key}");
            match value {
                Some(value) if !(value > 0.0 && value.is_finite()) => {
                    return Err(invalid(at(), format!("must be positive and finite, not {value}")));
                }
                None if file.transient.is_some() => {
                    return Err(invalid(at(), "missing, but needed for a transient problem"));
                }
                _ => {}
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
    for (name, &value) in &file.radiation {
        if !(value > 0.0 && value <= 1.0) {
            let problem = format!("an emissivity must be above 0 and at most 1, not {value}");
            return Err(invalid(format!("radiation.{name}"), problem));
        }
    }
    if file.transient.is_some() && !file.radiation.is_empty() {
        return Err(invalid("radiation", "only steady problems can have radiation"));
    }
    model.emissivities = file.radiation.clone();
    for (name, &value) in &file.conductance {
        if !(value >= 0.0 && value.is_finite()) {
            let problem = format!("a conductance must be zero or positive and finite, not {value}");
            return Err(invalid(format!("conductance.{name}"), problem));
        }
    }
    model.conductances = file.conductance.clone();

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
        let exchanging = [
            (
                "ambient",
                &case.ambient,
                &model.film_coefficients,
                "there is no film coefficient in `convection`",
            ),
            (
                "surroundings",
                &case.surroundings,
                &model.emissivities,
                "there is no emissivity in `radiation`",
            ),
        ];
        for (key, temperatures, surfaces, problem) in exchanging {
            if let Some(surface) = temperatures.keys().find(|s| !surfaces.contains_key(*s)) {
                return Err(invalid(format!("{at}.{key}.{surface}"), problem));
            }
            if let Some(surface) = surfaces.keys().find(|s| !temperatures.contains_key(*s)) {
                let problem = format!("there is no temperature for `{surface}`");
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
        };
        cases.push((name.clone(), case));
    }
    let transient = file.transient.as_ref().map(|entry| transient(entry, &file)).transpose()?;

    let problem = Problem { mesh: file.mesh, unused: file.unused, model, cases, transient };
    let used = problem.used_groups();
    if let Some(name) = problem.unused.iter().find(|name| used.contains_key(name.as_str())) {
        return Err(invalid("unused", format!("`{name}` is used in {}", used[name.as_str()])));
    }
    Ok(problem)
}

impl Problem {
    /// Checks that the names in the problem and in the mesh are the same, except for those in
    /// [`unused`](Self::unused).
    pub fn check_names(&self, mesh: &Mesh) -> Result<(), ProblemError> {
        let unknown =
            |at: &str, kind, name: &str| ProblemError::UnknownName { at: at.into(), kind, name: name.into() };
        if let Some(name) = self.model.conductivities.keys().find(|name| mesh.region(name).is_none()) {
            return Err(unknown("regions", "region", name));
        }
        if let Some(region) =
            mesh.regions().iter().find(|r| !self.model.conductivities.contains_key(r.name()))
        {
            let problem = format!("the region `{}` of the mesh has no material", region.name());
            return Err(invalid("regions", problem));
        }
        let used = self.used_groups();
        let unused = self.unused.iter().map(|name| (name.as_str(), "unused".to_owned()));
        for (name, at) in used.clone().into_iter().chain(unused) {
            // Only temperatures can be prescribed on a node set.
            let surface_only = !(at == "unused" || at.ends_with(".temperature"));
            if mesh.surface(name).is_none() && (surface_only || mesh.node_set(name).is_none()) {
                let kind = if surface_only { "surface" } else { "surface or node set" };
                return Err(unknown(&at, kind, name));
            }
            if at != "unused" && mesh.surface(name).is_some() && mesh.node_set(name).is_some() {
                return Err(ProblemError::AmbiguousName { at, name: name.into() });
            }
        }
        let regions = mesh.element_regions();
        for name in self.model.conductances.keys() {
            // Otherwise neither the results nor the direction of the heat would tell the two sides apart.
            let is_between = |facet: &Facet| {
                facet.opposite.is_some_and(|other| regions[other.element] != regions[facet.face.element])
            };
            if mesh.surface(name).is_some_and(|surface| !surface.facets().iter().all(is_between)) {
                let problem = "the surface does not lie between two regions everywhere";
                return Err(invalid(format!("conductance.{name}"), problem));
            }
        }
        let is_free =
            |name: &str| !used.contains_key(name) && !self.unused.iter().any(|unused| unused == name);
        let surfaces = mesh.surfaces().iter().map(|surface| ("surface", surface.name()));
        let node_sets = mesh.node_sets().iter().map(|set| ("node set", set.name()));
        match surfaces.chain(node_sets).find(|(_, name)| is_free(name)) {
            Some((kind, name)) => Err(ProblemError::UnusedName { kind, name: name.into() }),
            None => Ok(()),
        }
    }

    /// Names of surfaces and node sets with a role, and one place in the file that uses them. If there are several,
    /// it is the one that allows the fewest kinds of groups.
    fn used_groups(&self) -> BTreeMap<&str, String> {
        let mut used = BTreeMap::new();
        for (case, loads) in &self.cases {
            for name in loads.temperatures.keys() {
                used.insert(name.as_str(), format!("cases.{case}.temperature"));
            }
        }
        for (case, loads) in &self.cases {
            for name in loads.fluxes.keys() {
                used.insert(name.as_str(), format!("cases.{case}.flux"));
            }
        }
        for name in self.model.film_coefficients.keys() {
            used.insert(name.as_str(), "convection".into());
        }
        for name in self.model.emissivities.keys() {
            used.insert(name.as_str(), "radiation".into());
        }
        for name in self.model.conductances.keys() {
            used.insert(name.as_str(), "conductance".into());
        }
        used
    }
}

fn invalid(at: impl Into<String>, problem: impl Into<String>) -> ProblemError {
    ProblemError::Invalid { at: at.into(), problem: problem.into() }
}

fn conductivity(name: &str, region: &RegionEntry, material: &Material) -> Result<Conductivity, ProblemError> {
    let orientation = match &region.axes {
        None => Orientation::GLOBAL,
        Some(axes) => {
            let error = |problem| invalid(format!("regions.{name}.axes"), problem);
            let axes: Vec<[f64; 3]> =
                axes.iter().filter_map(|axis| axis.as_slice().try_into().ok()).collect();
            let axes: [[f64; 3]; 3] =
                axes.try_into().map_err(|_| error("expected three axes with three components each"))?;
            // The file lists the axes one after another; they are the columns of the matrix.
            Orientation::from_matrix([0, 1, 2].map(|i| axes.map(|axis| axis[i])))
                .map_err(|_| error("the axes must be perpendicular unit vectors, right-handed"))?
        }
    };
    match material.conductivity {
        PrincipalValues::Isotropic(value) => Conductivity::isotropic(value),
        PrincipalValues::Orthotropic(values) => Conductivity::orthotropic(values, &orientation),
    }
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
    let capacity = |region: &RegionEntry| {
        let material = file.materials.get(&region.material)?;
        Some(material.density? * material.specific_heat?)
    };
    let capacities = file.regions.iter().filter_map(|(name, region)| Some((name.clone(), capacity(region)?)));
    Ok(Transient {
        capacities: capacities.collect(),
        initial,
        output_times: times.clone(),
        tolerance: entry.tolerance,
    })
}

impl Temperature {
    /// Absolute temperature in K, or what is wrong.
    fn kelvin(&self) -> Result<f64, String> {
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

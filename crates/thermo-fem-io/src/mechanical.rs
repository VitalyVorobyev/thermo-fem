//! The mechanical part of problem files: elasticity, expansion, supports and loads.

use std::collections::BTreeMap;

use serde::Deserialize;
use thermo_fem::elastic::{ElasticJoint, ElasticLoads, ElasticModel, Formulation, Support, VectorValue};
use thermo_fem::material::{Elasticity, EngineeringConstants, Expansion, MaterialError, Orientation};
use thermo_fem::thermal::Value;

use crate::problem::{Case, File, JointEntry, Material, PrincipalValues, ProblemError, invalid, orientation};
use crate::property::{ExpansionEntry, Form, Property};

/// Mechanical loads and prescribed displacements of one case. They do not depend on time. Keys are names in the mesh.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MechanicalLoads {
    /// Displacements in m of supports. Those of others are zero.
    pub displacements: BTreeMap<String, [f64; 3]>,
    /// Pressures in Pa on surfaces, positive if they push on the body.
    pub pressures: BTreeMap<String, f64>,
    /// Forces per area in Pa on surfaces.
    pub tractions: BTreeMap<String, [f64; 3]>,
    /// Forces in N on every single node of node sets.
    pub forces: BTreeMap<String, [f64; 3]>,
    /// Forces per volume in N/m³ in regions.
    pub body_forces: BTreeMap<String, [f64; 3]>,
    /// Acceleration of gravity in m/s².
    pub gravity: Option<[f64; 3]>,
}

impl MechanicalLoads {
    /// The loads in the form of the solver, with the absolute temperature in K at every node of the mesh.
    pub fn loads<'a>(&self, temperature: Option<&'a [f64]>) -> ElasticLoads<'a> {
        let vectors = |values: &BTreeMap<String, [f64; 3]>| {
            values.iter().map(|(name, value)| (name.clone(), VectorValue::Uniform(*value))).collect()
        };
        ElasticLoads {
            displacements: vectors(&self.displacements),
            pressures: self.pressures.iter().map(|(name, p)| (name.clone(), Value::Uniform(*p))).collect(),
            tractions: vectors(&self.tractions),
            forces: vectors(&self.forces),
            body_forces: vectors(&self.body_forces),
            gravity: self.gravity,
            temperature,
        }
    }
}

#[derive(Clone, Deserialize)]
#[serde(
    untagged,
    expecting = "expected a number or a table with the values for 12, 13 and 23, such as { 12 = 0.1, 13 = 0.3, 23 = 0.3 }"
)]
pub(crate) enum PoissonRatios {
    Isotropic(f64),
    Orthotropic(Pairs),
}

/// Values for the pairs of material axes 23, 13 and 12, in the order of [`EngineeringConstants`].
///
/// Read from a map and not as a struct with these keys, which the reader would also fill from a list. Its order would be a guess.
#[derive(Clone, Deserialize)]
#[serde(try_from = "PairsEntry")]
pub(crate) struct Pairs(pub [f64; 3]);

#[derive(Deserialize)]
#[serde(
    untagged,
    expecting = "expected a table with the values for 12, 13 and 23, such as { 12 = 4e9, 13 = 2e9, 23 = 2e9 }"
)]
enum PairsEntry {
    Table(BTreeMap<String, f64>),
}

impl TryFrom<PairsEntry> for Pairs {
    type Error = &'static str;

    fn try_from(PairsEntry::Table(table): PairsEntry) -> Result<Self, Self::Error> {
        let values = ["23", "13", "12"].map(|key| table.get(key).copied());
        match values {
            [Some(a), Some(b), Some(c)] if table.len() == 3 => Ok(Self([a, b, c])),
            _ => Err("expected a table with exactly the keys 12, 13 and 23"),
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged, expecting = "expected \"fixed\" or a list of directions, such as [[1.0, 0.0, 0.0]]")]
pub(crate) enum SupportEntry {
    Word(String),
    Directions(Vec<Vec<f64>>),
}

const ONLY_DEFORMATION: &str =
    "only used for deformation, which needs the section `[supports]` or `inertia_relief = true`";

/// Reads everything that the cases share, or `None` if the problem has neither supports nor inertia relief and so is purely thermal.
pub(crate) fn elastic_model(
    file: &File,
    has_temperature: bool,
) -> Result<Option<ElasticModel>, ProblemError> {
    if !file.has_deformation() {
        let own = file.regions.iter().find_map(|(name, region)| {
            let key = match (&region.stress_free, &region.formulation) {
                (Some(_), _) => "stress_free",
                (None, Some(_)) => "formulation",
                (None, None) => return None,
            };
            Some(format!("regions.{name}.{key}"))
        });
        let joints = file.joints.keys().next().map(|name| format!("joints.{name}"));
        let at = own.or(joints).or_else(|| file.stress_free.as_ref().map(|_| "stress_free".to_owned()));
        return match at {
            Some(at) => Err(invalid(at, ONLY_DEFORMATION)),
            None => Ok(None),
        };
    }
    if file.inertia_relief && file.supports.is_some() {
        return Err(invalid(
            "supports",
            "not possible with `inertia_relief`, for which inertia alone balances the loads",
        ));
    }
    let mut model = ElasticModel::default();
    for (name, entry) in file.supports.iter().flatten() {
        model.supports.insert(name.clone(), support(&format!("supports.{name}"), entry)?);
    }
    joints(file, has_temperature, &mut model)?;
    let common = file.stress_free.as_ref().map(|entry| entry.kelvin().map_err(|e| invalid("stress_free", e)));
    let common = common.transpose()?;
    for (name, region) in &file.regions {
        // `parse_problem` has checked the names of materials.
        let Some(material) = file.materials.get(&region.material) else { continue };
        let at = format!("materials.{}", region.material);
        let orientation = orientation(name, region)?;
        let (elasticity, poisson) = elasticity(&at, material, &orientation, has_temperature)?;
        model.elasticities.insert(name.clone(), elasticity);
        if let Some(formulation) = formulation(name, region.formulation.as_deref(), poisson)? {
            model.formulations.insert(name.clone(), formulation);
        }
        if let Some(density) = material.density {
            model.densities.insert(name.clone(), density);
        } else if file.inertia_relief {
            return Err(invalid(format!("{at}.density"), "missing, but needed for `inertia_relief`"));
        }
        if let Some(expansion) = &material.expansion {
            let constant = |value: &PrincipalValues| match value {
                PrincipalValues::Isotropic(value) => Expansion::isotropic(*value),
                PrincipalValues::Orthotropic(values) => Expansion::orthotropic(*values, &orientation),
            };
            let expansion = match expansion {
                ExpansionEntry::Constant(value) => constant(value),
                ExpansionEntry::Table { reference, table } => {
                    table.map(constant).and_then(|points| Expansion::table(*reference, points))
                }
            };
            let expansion = expansion.map_err(|e| invalid(format!("{at}.expansion"), e.to_string()))?;
            model.expansions.insert(name.clone(), expansion);
        } else if has_temperature {
            let problem = "missing, but needed for the deformation by temperature; it may be zero";
            return Err(invalid(format!("{at}.expansion"), problem));
        }
        let own = region.stress_free.as_ref().map(|entry| {
            entry.kelvin().map_err(|problem| invalid(format!("regions.{name}.stress_free"), problem))
        });
        match own.transpose()?.or(common) {
            Some(temperature) => {
                // The input is enough to know this, so it must not take a calculation of the temperature.
                let expansion = model.expansions.get(name);
                if expansion.is_some_and(|expansion| expansion.tensor(temperature).is_none()) {
                    let key = if region.stress_free.is_some() {
                        format!("regions.{name}.stress_free")
                    } else {
                        "stress_free".to_owned()
                    };
                    let problem = format!("{temperature} K is outside the table `{at}.expansion`");
                    return Err(invalid(key, problem));
                }
                model.stress_free_temperatures.insert(name.clone(), temperature);
            }
            None if has_temperature => {
                let problem = format!("missing, and region `{name}` has none of its own");
                return Err(invalid("stress_free", problem));
            }
            None => {}
        }
    }
    Ok(Some(model))
}

/// Reads the joints that give way.
fn joints(file: &File, has_temperature: bool, model: &mut ElasticModel) -> Result<(), ProblemError> {
    for (name, &JointEntry { normal, tangential }) in &file.joints {
        let at = format!("joints.{name}");
        if file.ties.contains_key(name) {
            return Err(invalid(at, "not possible for a tie, whose sides always move together"));
        }
        for (key, value, is_valid, range) in [
            ("normal", normal, normal > 0.0, "positive"),
            ("tangential", tangential, tangential >= 0.0, "zero or positive"),
        ] {
            if !(is_valid && value.is_finite()) {
                let problem = format!("a stiffness in N/m³ must be {range} and finite, not {value}");
                return Err(invalid(format!("{at}.{key}"), problem));
            }
        }
        if has_temperature && !file.conductance.contains_key(name) {
            let problem = "missing: the sides of a joint that gives way have their own temperatures";
            return Err(invalid(format!("conductance.{name}"), problem));
        }
        model.joints.insert(name.clone(), ElasticJoint { normal, tangential });
    }
    Ok(())
}

/// Formulation of a region, or `None` if it is not given and not needed.
fn formulation(
    region: &str,
    entry: Option<&str>,
    poisson: Option<f64>,
) -> Result<Option<Formulation>, ProblemError> {
    /// A bond with one layer of standard elements is about 20 % too stiff here, and 3.4 times at 0.499.
    const NEEDS_CHOICE: f64 = 0.49;
    let error = |problem: String| Err(invalid(format!("regions.{region}.formulation"), problem));
    match entry {
        Some("standard") => Ok(Some(Formulation::Standard)),
        Some("nearly_incompressible") => Ok(Some(Formulation::NearlyIncompressible)),
        Some(other) => error(format!("expected \"standard\" or \"nearly_incompressible\", not \"{other}\"")),
        None => match poisson {
            Some(poisson) if poisson >= NEEDS_CHOICE => error(format!(
                "missing, but needed for a Poisson's ratio of {NEEDS_CHOICE} or more. Standard elements can be far too stiff for \
                 such a material: use \"nearly_incompressible\" with quadratic elements, or \"standard\" with a very fine mesh"
            )),
            _ => Ok(None),
        },
    }
}

/// Constants of a material at one temperature.
struct Constants {
    young: Option<PrincipalValues>,
    poisson: Option<PoissonRatios>,
    shear: Option<Pairs>,
    bulk: Option<f64>,
    /// In K, if the constants depend on it.
    temperature: Option<f64>,
}

impl Constants {
    fn impossible(&self, at: &str, error: &MaterialError) -> ProblemError {
        let problem = match self.temperature {
            Some(temperature) => format!("at {temperature} K: {error}"),
            None => error.to_string(),
        };
        invalid(at, problem)
    }
}

/// Elasticity of a material, and its largest Poisson's ratio if it is isotropic.
fn elasticity(
    at: &str,
    material: &Material,
    orientation: &Orientation,
    has_temperature: bool,
) -> Result<(Elasticity, Option<f64>), ProblemError> {
    fn temperatures<V: Form>(entry: &Option<Property<V>>) -> Option<Vec<f64>> {
        Some(entry.as_ref()?.table()?.temperatures().collect())
    }
    let constants = |temperature: f64, is_table: bool| Constants {
        young: material.young.as_ref().and_then(|entry| entry.at(temperature)),
        poisson: material.poisson.as_ref().and_then(|entry| entry.at(temperature)),
        shear: material.shear.as_ref().and_then(|entry| entry.at(temperature)),
        bulk: material.bulk.as_ref().and_then(|entry| entry.at(temperature)),
        temperature: is_table.then_some(temperature),
    };
    let tables: Vec<(&str, Vec<f64>)> = [
        ("young", temperatures(&material.young)),
        ("poisson", temperatures(&material.poisson)),
        ("shear", temperatures(&material.shear)),
        ("bulk", temperatures(&material.bulk)),
    ]
    .into_iter()
    .filter_map(|(key, temperatures)| Some((key, temperatures?)))
    .collect();
    let Some((key, _)) = tables.first() else {
        return elasticity_at(at, &constants(0.0, false), orientation);
    };
    if !has_temperature {
        let problem = "a list of temperatures needs the conductivity of the materials";
        return Err(invalid(format!("{at}.{key}"), problem));
    }
    check_entries(at, material)?;
    // The elasticity is known where all tables are. Every temperature of any of them counts, so that each property has all its bends.
    let low = tables.iter().filter_map(|(_, t)| t.first()).fold(0.0, |low: f64, &t| low.max(t));
    let high = tables.iter().filter_map(|(_, t)| t.last()).fold(f64::INFINITY, |high, &t| high.min(t));
    if low >= high {
        return Err(invalid(at, "the tables of the elastic constants have no temperatures in common"));
    }
    let mut common: Vec<f64> = tables.iter().flat_map(|(_, t)| t).copied().collect();
    common.retain(|t| (low..=high).contains(t));
    common.sort_by(f64::total_cmp);
    common.dedup();
    let (mut points, mut largest) = (Vec::new(), None);
    for temperature in common {
        let (elasticity, poisson) = elasticity_at(at, &constants(temperature, true), orientation)?;
        points.push((temperature, elasticity));
        largest = poisson.map(|poisson| largest.map_or(poisson, |largest: f64| largest.max(poisson)));
    }
    let table = Elasticity::table(points).map_err(|error| invalid(at, error.to_string()))?;
    Ok((table, largest))
}

/// Checks every value in the tables of the elastic constants on its own. An entry outside the temperatures that all tables have in common would otherwise only show in the
/// values interpolated from it.
fn check_entries(at: &str, material: &Material) -> Result<(), ProblemError> {
    fn check<V>(
        at: &str,
        key: &str,
        entry: &Option<Property<V>>,
        expected: &str,
        is_possible: impl Fn(&V) -> bool,
    ) -> Result<(), ProblemError> {
        let Some(table) = entry.as_ref().and_then(Property::table) else { return Ok(()) };
        match table.pairs().iter().find(|(_, value)| !is_possible(value)) {
            Some((temperature, _)) => Err(invalid(
                format!("{at}.{key}"),
                format!("the value at {temperature} K must be {expected}"),
            )),
            None => Ok(()),
        }
    }
    let is_positive = |value: &f64| *value > 0.0 && value.is_finite();
    check(at, "young", &material.young, "positive", |young| match young {
        PrincipalValues::Isotropic(value) => is_positive(value),
        PrincipalValues::Orthotropic(values) => values.iter().all(is_positive),
    })?;
    check(at, "poisson", &material.poisson, "between -1 and 0.5", |poisson| match poisson {
        PoissonRatios::Isotropic(ratio) => *ratio > -1.0 && *ratio < 0.5,
        // Their limits depend on the other constants.
        PoissonRatios::Orthotropic(_) => true,
    })?;
    check(at, "shear", &material.shear, "positive", |shear| shear.0.iter().all(is_positive))?;
    check(at, "bulk", &material.bulk, "positive", is_positive)
}

fn elasticity_at(
    at: &str,
    material: &Constants,
    orientation: &Orientation,
) -> Result<(Elasticity, Option<f64>), ProblemError> {
    let missing = |key| invalid(format!("{at}.{key}"), "missing, but needed for the deformation");
    let young = material.young.as_ref().ok_or_else(|| missing("young"))?;
    if let Some(bulk) = material.bulk {
        let young = match (young, &material.poisson, &material.shear) {
            (PrincipalValues::Isotropic(young), None, None) => *young,
            (PrincipalValues::Isotropic(_), None, Some(_)) => {
                let problem = "an isotropic material has no shear moduli of its own: they follow from `young` and `bulk`";
                return Err(invalid(format!("{at}.shear"), problem));
            }
            (PrincipalValues::Isotropic(_), Some(_), _) => {
                return Err(invalid(format!("{at}.bulk"), "give either `bulk` or `poisson`, not both"));
            }
            (PrincipalValues::Orthotropic(_), ..) => {
                let problem = "only for isotropic materials, with one number for `young`";
                return Err(invalid(format!("{at}.bulk"), problem));
            }
        };
        let elasticity =
            Elasticity::from_bulk_modulus(young, bulk).map_err(|error| material.impossible(at, &error))?;
        return Ok((elasticity, Some(0.5 - young / (6.0 * bulk))));
    }
    let poisson = material.poisson.as_ref().ok_or_else(|| missing("poisson"))?;
    let elasticity: Result<_, MaterialError> = match (young, poisson, &material.shear) {
        (PrincipalValues::Isotropic(young), PoissonRatios::Isotropic(poisson), None) => {
            Elasticity::isotropic(*young, *poisson)
        }
        (PrincipalValues::Isotropic(_), PoissonRatios::Isotropic(_), Some(_)) => {
            let problem = "an isotropic material has no shear moduli of its own: they follow from `young` and `poisson`";
            return Err(invalid(format!("{at}.shear"), problem));
        }
        (PrincipalValues::Orthotropic(young), PoissonRatios::Orthotropic(poisson), Some(shear)) => {
            let (poisson, shear) = (poisson.0, shear.0);
            Elasticity::orthotropic(&EngineeringConstants { young: *young, poisson, shear }, orientation)
        }
        (PrincipalValues::Orthotropic(_), PoissonRatios::Orthotropic(_), None) => {
            return Err(missing("shear"));
        }
        _ => {
            let problem = "`young` and `poisson` must both be one number, or both have three values";
            return Err(invalid(at, problem));
        }
    };
    let ratio = match poisson {
        PoissonRatios::Isotropic(ratio) => Some(*ratio),
        PoissonRatios::Orthotropic(_) => None,
    };
    elasticity.map(|elasticity| (elasticity, ratio)).map_err(|error| material.impossible(at, &error))
}

fn support(at: &str, entry: &SupportEntry) -> Result<Support, ProblemError> {
    match entry {
        SupportEntry::Word(word) if word == "fixed" => Ok(Support::fixed()),
        SupportEntry::Word(word) => {
            Err(invalid(at, format!("expected \"fixed\" or a list of directions, not \"{word}\"")))
        }
        SupportEntry::Directions(directions) => {
            let directions = directions.iter().map(|d| vector(at, d)).collect::<Result<Vec<_>, _>>()?;
            Support::along(&directions).map_err(|error| invalid(at, error.to_string()))
        }
    }
}

fn vector(at: &str, components: &[f64]) -> Result<[f64; 3], ProblemError> {
    let vector: [f64; 3] = components.try_into().map_err(|_| invalid(at, "expected three components"))?;
    match vector.iter().find(|v| !v.is_finite()) {
        Some(value) => Err(invalid(at, format!("{value} is not a finite number"))),
        None => Ok(vector),
    }
}

/// Whether a vector is a combination of independent unit vectors, apart from the rounding of numbers typed by hand. The limit is the angle
/// from which the solver tells directions apart.
fn lies_along(vector: [f64; 3], directions: &[[f64; 3]]) -> bool {
    const ANGLE: f64 = 1e-3;
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let without = |v: [f64; 3], axis: [f64; 3]| {
        let along = dot(v, axis);
        [0, 1, 2].map(|i| v[i] - along * axis[i])
    };
    let largest = vector.iter().fold(0.0, |max: f64, v| max.max(v.abs()));
    if largest == 0.0 {
        return true;
    }
    // Scaled, because the square of the length can leave the range of the numbers.
    let vector = vector.map(|v| v / largest);
    let mut rest = vector;
    let mut axes: Vec<[f64; 3]> = Vec::new();
    for &direction in directions {
        let axis = axes.iter().chain(&axes).fold(direction, |v, axis| without(v, *axis));
        let length = dot(axis, axis).sqrt();
        axes.push(axis.map(|v| v / length));
    }
    for axis in axes {
        rest = without(rest, axis);
    }
    dot(rest, rest).sqrt() <= ANGLE * dot(vector, vector).sqrt()
}

/// Reads the mechanical loads of the case at `at`.
pub(crate) fn mechanical_loads(
    at: &str,
    case: &Case,
    file: &File,
    model: Option<&ElasticModel>,
) -> Result<MechanicalLoads, ProblemError> {
    let vectors = |key: &str, entries: &BTreeMap<String, Vec<f64>>| {
        let read = |(name, value): (&String, &Vec<f64>)| {
            Ok((name.clone(), vector(&format!("{at}.{key}.{name}"), value)?))
        };
        entries.iter().map(read).collect::<Result<BTreeMap<_, _>, ProblemError>>()
    };
    let loads = MechanicalLoads {
        displacements: vectors("displacement", &case.displacement)?,
        pressures: case.pressure.clone(),
        tractions: vectors("traction", &case.traction)?,
        forces: vectors("force", &case.force)?,
        body_forces: vectors("body_force", &case.body_force)?,
        gravity: case.gravity.as_ref().map(|g| vector(&format!("{at}.gravity"), g)).transpose()?,
    };
    if let Some((name, value)) = loads.pressures.iter().find(|(_, value)| !value.is_finite()) {
        return Err(invalid(format!("{at}.pressure.{name}"), format!("{value} is not a finite number")));
    }
    let Some(model) = model else {
        let given = [
            ("displacement", !loads.displacements.is_empty()),
            ("pressure", !loads.pressures.is_empty()),
            ("traction", !loads.tractions.is_empty()),
            ("force", !loads.forces.is_empty()),
            ("body_force", !loads.body_forces.is_empty()),
            ("gravity", loads.gravity.is_some()),
        ];
        return match given.iter().find(|(_, is_given)| *is_given) {
            Some((key, _)) => Err(invalid(format!("{at}.{key}"), ONLY_DEFORMATION)),
            None => Ok(loads),
        };
    };
    for (name, displacement) in &loads.displacements {
        let error = |problem| invalid(format!("{at}.displacement.{name}"), problem);
        let support =
            model.supports.get(name).ok_or_else(|| error("there is no such support in `supports`"))?;
        if !lies_along(*displacement, support.directions()) {
            return Err(error(
                "the support does not hold this direction. Give the vector in global coordinates, without a part at right \
                 angles to the directions of the support",
            ));
        }
    }
    if let Some(region) = loads.body_forces.keys().find(|name| !file.regions.contains_key(*name)) {
        return Err(invalid(format!("{at}.body_force.{region}"), "there is no such region in `regions`"));
    }
    if loads.gravity.is_some()
        && let Some(region) = file.regions.iter().find(|(name, _)| !model.densities.contains_key(*name))
    {
        return Err(invalid(
            format!("materials.{}.density", region.1.material),
            "missing, but needed for gravity",
        ));
    }
    Ok(loads)
}

//! Material properties in problem files: constants, or tables over temperature.

use serde::Deserialize;
use serde::de::DeserializeOwned;
use toml::Value;

use crate::mechanical::{Pairs, PoissonRatios};
use crate::problem::{PrincipalValues, Temperature};

/// Form in which a property is given at one temperature.
pub(crate) trait Form: DeserializeOwned + Clone {
    /// What the reader expects instead of something else.
    const EXPECTED: &'static str;

    /// Value between two others, `part` of the way from `self`, or nothing if their forms differ.
    fn between(&self, other: &Self, part: f64) -> Option<Self>;
}

/// Property of a material.
#[derive(Deserialize)]
#[serde(try_from = "Value", bound = "V: Form")]
pub(crate) enum Property<V> {
    Constant(V),
    Table(Table<V>),
}

/// Values at two or more ascending absolute temperatures in K, all of the same form.
pub(crate) struct Table<V>(Vec<(f64, V)>);

/// Thermal expansion, whose tables need the temperature in K from which the coefficients count.
#[derive(Deserialize)]
#[serde(try_from = "Value")]
pub(crate) enum ExpansionEntry {
    Constant(PrincipalValues),
    Table { reference: f64, table: Table<PrincipalValues> },
}

impl<V> Property<V> {
    pub(crate) fn table(&self) -> Option<&Table<V>> {
        match self {
            Self::Constant(_) => None,
            Self::Table(table) => Some(table),
        }
    }
}

impl<V: Form> Property<V> {
    /// The value at a temperature that the table covers.
    pub(crate) fn at(&self, temperature: f64) -> Option<V> {
        match self {
            Self::Constant(value) => Some(value.clone()),
            Self::Table(Table(pairs)) => pairs.windows(2).find_map(|pair| {
                let [(t0, a), (t1, b)] = pair else { return None };
                let is_inside = temperature >= *t0 && temperature <= *t1;
                is_inside.then(|| a.between(b, (temperature - t0) / (t1 - t0))).flatten()
            }),
        }
    }

    /// All values, without their temperatures.
    pub(crate) fn values(&self) -> Vec<&V> {
        match self {
            Self::Constant(value) => vec![value],
            Self::Table(Table(pairs)) => pairs.iter().map(|(_, value)| value).collect(),
        }
    }
}

impl<V> Table<V> {
    pub(crate) fn pairs(&self) -> &[(f64, V)] {
        &self.0
    }

    pub(crate) fn temperatures(&self) -> impl Iterator<Item = f64> + '_ {
        self.0.iter().map(|&(temperature, _)| temperature)
    }

    /// The pairs with every value turned into something else.
    pub(crate) fn map<T, E>(&self, each: impl Fn(&V) -> Result<T, E>) -> Result<Vec<(f64, T)>, E> {
        self.0.iter().map(|(temperature, value)| Ok((*temperature, each(value)?))).collect()
    }
}

impl<V: Form> TryFrom<Value> for Property<V> {
    type Error = String;

    fn try_from(entry: Value) -> Result<Self, String> {
        if is_list_of_lists(&entry) {
            return Table::try_from(entry).map(Self::Table);
        }
        let error = |_| format!("{}, or a list of pairs [temperature, value]", V::EXPECTED);
        V::deserialize(entry).map(Self::Constant).map_err(error)
    }
}

impl<V: Form> TryFrom<Value> for Table<V> {
    type Error = String;

    fn try_from(entry: Value) -> Result<Self, String> {
        const PAIRS: &str = "expected a list of pairs [temperature, value]";
        let Value::Array(entries) = entry else { return Err(PAIRS.into()) };
        let pair = |entry: Value| -> Result<(f64, V), String> {
            let pair: Result<[Value; 2], _> = entry.try_into().map_err(|_| PAIRS);
            let [temperature, value] = pair?;
            let temperature = Temperature::deserialize(temperature)
                .map_err(|_| "expected a temperature in K or a text such as \"20 °C\" first in each pair")?
                .kelvin()?;
            let value = V::deserialize(value).map_err(|_| format!("{} at {temperature} K", V::EXPECTED))?;
            Ok((temperature, value))
        };
        let pairs: Vec<_> = entries.into_iter().map(pair).collect::<Result<_, String>>()?;
        if pairs.len() < 2 {
            return Err("a table needs at least two temperatures".into());
        }
        for neighbours in pairs.windows(2) {
            let [(t0, a), (t1, b)] = neighbours else { continue };
            if t0 >= t1 {
                return Err(format!("the temperatures must ascend, but {t1} K comes after {t0} K"));
            }
            if a.between(b, 0.5).is_none() {
                return Err("all values of a table must have the same form".into());
            }
        }
        Ok(Self(pairs))
    }
}

impl TryFrom<Value> for ExpansionEntry {
    type Error = String;

    fn try_from(entry: Value) -> Result<Self, String> {
        const TABLE: &str = "a table over temperature, such as { reference = \"20 °C\", table = [[200.0, 20e-6], [400.0, 24e-6]] }";
        match entry {
            Value::Table(mut fields) => {
                let (Some(reference), Some(table)) = (fields.remove("reference"), fields.remove("table"))
                else {
                    return Err(format!("`reference` or `table` is missing; expected {TABLE}"));
                };
                if let Some((key, _)) = fields.iter().next() {
                    return Err(format!("unknown key `{key}`; expected {TABLE}"));
                }
                let error = |problem: String| format!("`reference`: {problem}");
                let reference = Temperature::deserialize(reference)
                    .map_err(|_| error("expected a number in K or a text such as \"20 °C\"".into()))?
                    .kelvin()
                    .map_err(error)?;
                Ok(Self::Table { reference, table: Table::try_from(table)? })
            }
            entry if is_list_of_lists(&entry) => {
                Err(format!("the temperature from which the coefficients count is missing; expected {TABLE}"))
            }
            entry => PrincipalValues::deserialize(entry)
                .map(Self::Constant)
                .map_err(|_| format!("{}, or {TABLE}", PrincipalValues::EXPECTED)),
        }
    }
}

fn is_list_of_lists(entry: &Value) -> bool {
    entry.as_array().is_some_and(|entries| entries.iter().any(Value::is_array))
}

fn mix(a: f64, b: f64, part: f64) -> f64 {
    // Exact at both ends.
    (1.0 - part) * a + part * b
}

fn mix_all(a: [f64; 3], b: [f64; 3], part: f64) -> [f64; 3] {
    std::array::from_fn(|i| mix(a[i], b[i], part))
}

impl Form for f64 {
    const EXPECTED: &'static str = "expected a number";

    fn between(&self, other: &Self, part: f64) -> Option<Self> {
        Some(mix(*self, *other, part))
    }
}

impl Form for PrincipalValues {
    const EXPECTED: &'static str = "expected a number or a list of three numbers";

    fn between(&self, other: &Self, part: f64) -> Option<Self> {
        match (self, other) {
            (Self::Isotropic(a), Self::Isotropic(b)) => Some(Self::Isotropic(mix(*a, *b, part))),
            (Self::Orthotropic(a), Self::Orthotropic(b)) => Some(Self::Orthotropic(mix_all(*a, *b, part))),
            _ => None,
        }
    }
}

impl Form for Pairs {
    const EXPECTED: &'static str =
        "expected a table with the values for 12, 13 and 23, such as { 12 = 4e9, 13 = 2e9, 23 = 2e9 }";

    fn between(&self, other: &Self, part: f64) -> Option<Self> {
        Some(Self(mix_all(self.0, other.0, part)))
    }
}

impl Form for PoissonRatios {
    const EXPECTED: &'static str = "expected a number or a table with the values for 12, 13 and 23, such as { 12 = 0.1, 13 = 0.3, 23 = 0.3 }";

    fn between(&self, other: &Self, part: f64) -> Option<Self> {
        match (self, other) {
            (Self::Isotropic(a), Self::Isotropic(b)) => Some(Self::Isotropic(mix(*a, *b, part))),
            (Self::Orthotropic(a), Self::Orthotropic(b)) => a.between(b, part).map(Self::Orthotropic),
            _ => None,
        }
    }
}

//! Entries of a problem from any format, as the values of a problem file.

use std::fmt::Formatter;

use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use toml::Value;

use crate::problem::{ProblemError, invalid};

/// Value of any format. Unlike [`Value`], it can be empty, so that the message about it can name the entry.
pub(crate) enum Entry {
    Null,
    Scalar(Value),
    List(Vec<Entry>),
    Map(Vec<(String, Entry)>),
}

impl Entry {
    /// The same as a value of a problem file. `at` has the keys that lead to it.
    pub fn into_value(self, at: &str) -> Result<Value, ProblemError> {
        let inside = |key: &str| if at.is_empty() { key.to_owned() } else { format!("{at}.{key}") };
        match self {
            Self::Null if at.is_empty() => Err(ProblemError::Syntax("the description has no value".into())),
            Self::Null => Err(invalid(at, "has no value; leave out entries that are not used")),
            Self::Scalar(value) => Ok(value),
            Self::List(entries) => entries
                .into_iter()
                .map(|entry| entry.into_value(at))
                .collect::<Result<_, _>>()
                .map(Value::Array),
            Self::Map(entries) => {
                let value = |(key, entry): (String, Self)| {
                    let value = entry.into_value(&inside(&key))?;
                    Ok((key, value))
                };
                entries.into_iter().map(value).collect::<Result<_, _>>().map(Value::Table)
            }
        }
    }
}

impl<'de> Deserialize<'de> for Entry {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(Any)
    }
}

struct Any;

impl<'de> Visitor<'de> for Any {
    type Value = Entry;

    fn expecting(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str("a number, text, boolean, list or map")
    }

    fn visit_unit<E: Error>(self) -> Result<Entry, E> {
        Ok(Entry::Null)
    }

    fn visit_none<E: Error>(self) -> Result<Entry, E> {
        Ok(Entry::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Entry, D::Error> {
        Entry::deserialize(deserializer)
    }

    fn visit_bool<E: Error>(self, value: bool) -> Result<Entry, E> {
        Ok(Entry::Scalar(Value::Boolean(value)))
    }

    fn visit_i64<E: Error>(self, value: i64) -> Result<Entry, E> {
        Ok(Entry::Scalar(Value::Integer(value)))
    }

    fn visit_u64<E: Error>(self, value: u64) -> Result<Entry, E> {
        // Larger ones can only stand for physical values, which are not integers.
        Ok(Entry::Scalar(i64::try_from(value).map_or(Value::Float(value as f64), Value::Integer)))
    }

    fn visit_f64<E: Error>(self, value: f64) -> Result<Entry, E> {
        Ok(Entry::Scalar(Value::Float(value)))
    }

    fn visit_str<E: Error>(self, value: &str) -> Result<Entry, E> {
        Ok(Entry::Scalar(Value::String(value.to_owned())))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut entries: A) -> Result<Entry, A::Error> {
        let mut list = Vec::new();
        while let Some(entry) = entries.next_element()? {
            list.push(entry);
        }
        Ok(Entry::List(list))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Entry, A::Error> {
        let mut map = Vec::new();
        while let Some(entry) = entries.next_entry()? {
            map.push(entry);
        }
        Ok(Entry::Map(map))
    }
}

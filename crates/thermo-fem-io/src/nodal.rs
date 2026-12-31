//! Nodal results as CSV, the format in which results of different programs are compared.
//!
//! Columns: `time,node,x,y,z,T,ux,uy,uz,case,region`. Fields that were not computed stay empty. Files
//! without the last two columns can be read too.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::path::Path;

const COLUMNS: &str = "time,node,x,y,z,T,ux,uy,uz";
const NAME_COLUMNS: &str = ",case,region";

/// Result at one mesh node and output time.
#[derive(Debug, Clone, PartialEq)]
pub struct NodalRecord {
    /// Output time in seconds.
    pub time: f64,
    /// Node tag in the mesh file.
    pub node: u64,
    /// Coordinates in metres.
    pub position: [f64; 3],
    /// Absolute temperature in kelvin, if computed.
    pub temperature: Option<f64>,
    /// Displacement in metres, if computed.
    pub displacement: Option<[f64; 3]>,
    /// Name of the load case, if there are several.
    pub case: Option<String>,
    /// Region the value belongs to, if the node has different values on the two sides of an interface.
    pub region: Option<String>,
}

/// A nodal result file cannot be read or written.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum NodalError {
    /// The file cannot be accessed.
    #[error("cannot access {path}: {source}")]
    Io {
        /// Path as given.
        path: String,
        /// Cause.
        source: std::io::Error,
    },
    /// The file does not have the expected form.
    #[error("line {line}: {problem}")]
    Malformed {
        /// One-based line.
        line: usize,
        /// What is wrong.
        problem: String,
    },
    /// A coordinate, time or result is infinite or not a number.
    #[error("node {node}: a value is not finite")]
    NotFinite {
        /// Node tag.
        node: u64,
    },
    /// The name of a load case or region is empty or contains a line break.
    #[error("the name {0:?} cannot be written to a nodal result file")]
    Name(String),
}

/// Writes nodal results.
pub fn write_nodal(path: impl AsRef<Path>, records: &[NodalRecord]) -> Result<(), NodalError> {
    let text = format_nodal(records)?;
    let path = path.as_ref();
    std::fs::write(path, text).map_err(|source| NodalError::Io { path: path.display().to_string(), source })
}

/// Reads nodal results.
pub fn read_nodal(path: impl AsRef<Path>) -> Result<Vec<NodalRecord>, NodalError> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path)
        .map_err(|source| NodalError::Io { path: path.display().to_string(), source })?;
    parse_nodal(&text)
}

/// Text of a nodal result file. Numbers keep their full precision.
pub fn format_nodal(records: &[NodalRecord]) -> Result<String, NodalError> {
    let mut text = format!("{COLUMNS}{NAME_COLUMNS}\n");
    for r in records {
        let results = r.temperature.into_iter().chain(r.displacement.into_iter().flatten());
        if !results.chain(r.position).chain([r.time]).all(f64::is_finite) {
            return Err(NodalError::NotFinite { node: r.node });
        }
        let [x, y, z] = r.position;
        let number = |v: Option<f64>| v.map(|v| format!("{v:?}")).unwrap_or_default();
        let [ux, uy, uz] = [0, 1, 2].map(|d| number(r.displacement.map(|u| u[d])));
        // Writing to a string cannot fail.
        let _ = writeln!(
            text,
            "{:?},{},{x:?},{y:?},{z:?},{},{ux},{uy},{uz},{},{}",
            r.time,
            r.node,
            number(r.temperature),
            format_name(r.case.as_deref())?,
            format_name(r.region.as_deref())?
        );
    }
    Ok(text)
}

/// Quotes a name that contains a comma or a quotation mark, which is doubled.
fn format_name(name: Option<&str>) -> Result<String, NodalError> {
    match name {
        None => Ok(String::new()),
        Some(name) if name.is_empty() || name.contains(['\n', '\r']) => Err(NodalError::Name(name.into())),
        Some(name) if name.contains([',', '"']) => Ok(format!("\"{}\"", name.replace('"', "\"\""))),
        Some(name) => Ok(name.into()),
    }
}

/// Parses the text of a nodal result file.
pub fn parse_nodal(text: &str) -> Result<Vec<NodalRecord>, NodalError> {
    let mut lines = text.lines().enumerate();
    let header = lines.next().map_or("", |(_, line)| line);
    let named = header == format!("{COLUMNS}{NAME_COLUMNS}");
    if !named && header != COLUMNS {
        let problem =
            format!("expected the columns {COLUMNS}, optionally with {NAME_COLUMNS}, found `{header}`");
        return Err(NodalError::Malformed { line: 1, problem });
    }
    let parse = |(i, line)| {
        parse_record(line, named).map_err(|problem| NodalError::Malformed { line: i + 1, problem })
    };
    lines.map(parse).collect()
}

fn parse_record(line: &str, named: bool) -> Result<NodalRecord, String> {
    let mut rest = Some(line);
    let time = number(&next(&mut rest)?, "time")?;
    let node = next(&mut rest)?;
    let node = node.parse().map_err(|_| format!("`{node}` is not a node tag"))?;
    let mut required = |name| number(&next(&mut rest)?, name);
    let position = [required("x")?, required("y")?, required("z")?];
    let mut optional = |name| match next(&mut rest)? {
        text if text.is_empty() => Ok(None),
        text => number(&text, name).map(Some),
    };
    let temperature = optional("T")?;
    let displacement = match (optional("ux")?, optional("uy")?, optional("uz")?) {
        (Some(ux), Some(uy), Some(uz)) => Some([ux, uy, uz]),
        (None, None, None) => None,
        _ => return Err("the displacement is incomplete".into()),
    };
    let mut name = || -> Result<_, String> {
        let text = if named { next(&mut rest)? } else { "".into() };
        Ok((!text.is_empty()).then(|| text.into_owned()))
    };
    let (case, region) = (name()?, name()?);
    match rest {
        None => Ok(NodalRecord { time, node, position, temperature, displacement, case, region }),
        Some(_) => Err("too many columns".into()),
    }
}

/// Next column, without the quotation marks around it.
fn next<'a>(rest: &mut Option<&'a str>) -> Result<Cow<'a, str>, String> {
    let line = rest.take().ok_or("too few columns")?;
    let (column, tail) = match line.strip_prefix('"') {
        None => {
            let (column, tail) = line.split_at(line.find(',').unwrap_or(line.len()));
            (Cow::from(column), tail)
        }
        Some(mut quoted) => {
            let mut column = String::new();
            loop {
                let (part, tail) = quoted.split_once('"').ok_or("a quotation mark is not closed")?;
                column += part;
                // A doubled mark stands for one inside the text.
                match tail.strip_prefix('"') {
                    Some(more) => {
                        column.push('"');
                        quoted = more;
                    }
                    None => break (column.into(), tail),
                }
            }
        }
    };
    *rest = match tail.strip_prefix(',') {
        None if !tail.is_empty() => return Err("expected a comma after a quotation mark".into()),
        tail => tail,
    };
    Ok(column)
}

fn number(text: &str, column: &str) -> Result<f64, String> {
    let value = text.parse().ok().filter(|v: &f64| v.is_finite());
    value.ok_or_else(|| format!("column {column}: `{text}` is not a finite number"))
}

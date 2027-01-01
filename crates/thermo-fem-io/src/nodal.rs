//! Nodal results as CSV, see [`NodalRecord`].

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use thermo_fem::mesh::Mesh;

const COLUMNS: &str = "time,node,x,y,z,T,ux,uy,uz";
const NAME_COLUMNS: &str = ",case,region";

/// Result at one mesh node and output time, a row of a nodal result file. In this format, results of different programs can be compared.
///
/// The file is a CSV file with the columns `time,node,x,y,z,T,ux,uy,uz,case,region`. Fields that were not computed stay empty. Files without the last two columns
/// can be read too.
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
    /// Region the value belongs to, if the node lies at an interface and can have several values.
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
        path: PathBuf,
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
    /// Two copies of a node at an interface belong to the same region, so that their results could not be told apart.
    #[error("node {node} has several temperatures in the region `{region}`; divide the region")]
    Ambiguous {
        /// Node tag.
        node: u64,
        /// Name of the region.
        region: String,
    },
    /// The name of a load case or region is empty or contains a line break.
    #[error("the name {0:?} cannot be written to a nodal result file")]
    Name(String),
}

/// Writes a nodal result file piece by piece, so that not all results need to be in memory.
#[derive(Debug)]
pub struct NodalWriter {
    file: BufWriter<File>,
    path: PathBuf,
}

impl NodalWriter {
    /// Creates the file, or replaces it.
    ///
    /// # Errors
    /// If the file cannot be created.
    pub fn create(path: impl AsRef<Path>) -> Result<Self, NodalError> {
        let name = path.as_ref().to_path_buf();
        let start = |mut file: BufWriter<File>| writeln!(file, "{COLUMNS}{NAME_COLUMNS}").map(|()| file);
        match File::create(path).map(BufWriter::new).and_then(start) {
            Ok(file) => Ok(Self { file, path: name }),
            Err(source) => Err(NodalError::Io { path: name, source }),
        }
    }

    /// Appends records. After an error, those before the failing one may be in the file.
    ///
    /// # Errors
    /// If a value is not finite, a name cannot be written, or the file cannot be.
    pub fn write(&mut self, records: impl IntoIterator<Item = NodalRecord>) -> Result<(), NodalError> {
        for record in records {
            let row = format_record(&record)?;
            writeln!(self.file, "{row}").map_err(|source| self.failed(source))?;
        }
        // An error of the storage appears now, and not when the writer is dropped, which would hide it.
        self.file.flush().map_err(|source| self.failed(source))
    }

    fn failed(&self, source: std::io::Error) -> NodalError {
        NodalError::Io { path: self.path.clone(), source }
    }
}

/// Rows of a nodal result file for one output: the index of a node and, where the mesh is [split](Mesh::split), the region that its
/// values belong to. A node at an interface has one row for each region that uses it.
///
/// # Errors
/// If a region uses several copies of a node, so that their values could not be told apart.
pub fn nodal_rows(mesh: &Mesh) -> Result<Vec<(usize, Option<&str>)>, NodalError> {
    let tags = mesh.node_tags();
    let mut copies = HashMap::new();
    tags.iter().for_each(|tag| *copies.entry(tag).or_insert(0) += 1);
    let mut regions = vec![BTreeSet::new(); tags.len()];
    for (element, &region) in mesh.element_regions().iter().enumerate() {
        for &node in mesh.elements().nodes(element) {
            if copies[&tags[node]] > 1 {
                regions[node].insert(region);
            }
        }
    }
    let mut rows = Vec::with_capacity(tags.len());
    let mut known = HashSet::new();
    for (node, regions) in regions.iter().enumerate() {
        if regions.is_empty() {
            rows.push((node, None));
        }
        for &region in regions {
            let name = mesh.regions()[region].name();
            if !known.insert((tags[node], region)) {
                return Err(NodalError::Ambiguous { node: tags[node], region: name.into() });
            }
            rows.push((node, Some(name)));
        }
    }
    Ok(rows)
}

/// Reads nodal results.
///
/// # Errors
/// If the file cannot be read, or those of [`parse_nodal`].
pub fn read_nodal(path: impl AsRef<Path>) -> Result<Vec<NodalRecord>, NodalError> {
    let path = path.as_ref();
    let text =
        std::fs::read_to_string(path).map_err(|source| NodalError::Io { path: path.into(), source })?;
    parse_nodal(&text)
}

/// Text of a nodal result file. Numbers keep their full precision.
///
/// # Errors
/// If a value is not finite, or a name is empty or contains a line break.
pub fn format_nodal(records: &[NodalRecord]) -> Result<String, NodalError> {
    let mut text = format!("{COLUMNS}{NAME_COLUMNS}\n");
    for record in records {
        text.push_str(&format_record(record)?);
        text.push('\n');
    }
    Ok(text)
}

fn format_record(r: &NodalRecord) -> Result<String, NodalError> {
    let results = r.temperature.into_iter().chain(r.displacement.into_iter().flatten());
    if !results.chain(r.position).chain([r.time]).all(f64::is_finite) {
        return Err(NodalError::NotFinite { node: r.node });
    }
    let [x, y, z] = r.position;
    let number = |v: Option<f64>| v.map(|v| format!("{v:?}")).unwrap_or_default();
    let [ux, uy, uz] = [0, 1, 2].map(|d| number(r.displacement.map(|u| u[d])));
    Ok(format!(
        "{:?},{},{x:?},{y:?},{z:?},{},{ux},{uy},{uz},{},{}",
        r.time,
        r.node,
        number(r.temperature),
        format_name(r.case.as_deref())?,
        format_name(r.region.as_deref())?
    ))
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
///
/// # Errors
/// If a line does not have the expected form or a value is not finite.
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

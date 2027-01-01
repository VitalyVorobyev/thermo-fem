//! VTU (VTK XML unstructured grid) writer for ParaView and other VTK readers.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use thermo_fem::mesh::{Elements, Mesh};
use thermo_fem::recover::{RegionStress, von_mises};

/// Values of a field, one per node or element in mesh order.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum FieldValues<'a> {
    /// One number each.
    Scalar(&'a [f64]),
    /// Three Cartesian components each.
    Vector(&'a [[f64; 3]]),
    /// Symmetric tensor each, with the components xx, yy, zz, yz, xz, xy. The file has them in the order xx, yy, zz, xy, yz, xz, which ParaView expects.
    Tensor(&'a [[f64; 6]]),
    /// Stress at the nodes of each region, as [`nodal_stress`](thermo_fem::recover::nodal_stress) gives it, written like a [tensor](Self::Tensor).
    /// Only for nodes.
    Stress(&'a [RegionStress]),
    /// The equivalent stress of von Mises of such a stress.
    VonMises(&'a [RegionStress]),
}

/// A named result field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Field<'a> {
    /// Name shown in ParaView.
    pub name: &'a str,
    /// Values in SI units.
    pub values: FieldValues<'a>,
}

/// A VTU file cannot be written.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum VtuError {
    /// The file cannot be written.
    #[error("cannot write {path}: {source}")]
    Io {
        /// Path as given.
        path: PathBuf,
        /// Cause.
        source: std::io::Error,
    },
    /// A field does not fit the mesh.
    #[error("field `{name}` has {found} values for {expected} {place}")]
    FieldLength {
        /// Field name.
        name: String,
        /// "nodes" or "elements".
        place: &'static str,
        /// Number of nodes or elements.
        expected: usize,
        /// Number of values.
        found: usize,
    },
    /// A stress is not that of the nodes of every region.
    #[error("field `{0}` must have the stress at all nodes of every region")]
    Stress(String),
    /// The name of a field cannot be stored in XML.
    #[error("the field name {0:?} is empty or contains control characters")]
    FieldName(String),
    /// Two fields on the nodes, or two on the elements, share a name. `node`, `element` and `region` are
    /// written for every mesh.
    #[error("there are two fields called `{name}` on the {place}")]
    DuplicateField {
        /// Field name.
        name: String,
        /// "nodes" or "elements".
        place: &'static str,
    },
}

/// Writes a mesh with result fields.
///
/// Stress jumps between regions. With a field of stress, the file therefore repeats the nodes that several regions share: first come all nodes of the
/// mesh, which belong to the first of their regions, then the copies for the others, region by region. Their `node` is the same.
///
/// Besides the given fields, the file holds the mesh file tags as `node` and `element`, and for each
/// element the index of its region in [`Mesh::regions`] as `region`. Values are stored in double
/// precision and binary form.
///
/// # Errors
/// If a field does not fit the mesh, its name cannot be stored or occurs twice, or the file cannot be written.
pub fn write_vtu(
    path: impl AsRef<Path>,
    mesh: &Mesh,
    node_fields: &[Field],
    element_fields: &[Field],
) -> Result<(), VtuError> {
    check(mesh, node_fields, "nodes", mesh.nodes().len(), &["node"])?;
    check(mesh, element_fields, "elements", mesh.elements().len(), &["element", "region"])?;
    let path = path.as_ref();
    let write = || {
        let mut out = BufWriter::new(std::fs::File::create(path)?);
        write_grid(&mut out, mesh, node_fields, element_fields)?;
        out.flush()
    };
    write().map_err(|source| VtuError::Io { path: path.into(), source })
}

/// Writes a ParaView collection (PVD): the times in s of several result files, which then open as one animation.
/// The paths are relative to the collection.
///
/// # Errors
/// If the file cannot be written.
pub fn write_collection(path: impl AsRef<Path>, files: &[(f64, String)]) -> Result<(), VtuError> {
    let mut xml = String::from(
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"Collection\" version=\"0.1\">\n<Collection>\n",
    );
    for (time, file) in files {
        xml += &format!("<DataSet timestep=\"{time:?}\" file=\"{}\"/>\n", escape(file));
    }
    xml += "</Collection>\n</VTKFile>\n";
    let path = path.as_ref();
    std::fs::write(path, xml).map_err(|source| VtuError::Io { path: path.into(), source })
}

fn check(
    mesh: &Mesh,
    fields: &[Field],
    place: &'static str,
    expected: usize,
    reserved: &[&str],
) -> Result<(), VtuError> {
    let mut names: HashSet<&str> = reserved.iter().copied().collect();
    for field in fields {
        let found = match field.values {
            FieldValues::Scalar(v) => v.len(),
            FieldValues::Vector(v) => v.len(),
            FieldValues::Tensor(v) => v.len(),
            FieldValues::Stress(regions) | FieldValues::VonMises(regions) => {
                if regions.len() != mesh.regions().len() || place != "nodes" {
                    return Err(VtuError::Stress(field.name.into()));
                }
                let elements = mesh.element_regions().iter().enumerate();
                let mut nodes = elements
                    .flat_map(|(e, &region)| mesh.elements().nodes(e).iter().map(move |&n| (region, n)));
                let is_known = |stress: &RegionStress, node| {
                    stress.nodes.binary_search(&node).is_ok_and(|i| i < stress.values.len())
                };
                if !nodes.all(|(region, node)| is_known(&regions[region], node)) {
                    return Err(VtuError::Stress(field.name.into()));
                }
                expected
            }
        };
        let name = || field.name.to_owned();
        if field.name.is_empty() || field.name.contains(char::is_control) {
            return Err(VtuError::FieldName(name()));
        }
        if found != expected {
            return Err(VtuError::FieldLength { name: name(), place, expected, found });
        }
        if !names.insert(field.name) {
            return Err(VtuError::DuplicateField { name: name(), place });
        }
    }
    Ok(())
}

/// The part of the file inside `<Piece>`.
#[derive(Default)]
struct Document {
    xml: String,
}

impl Document {
    /// Adds an array of `components` numbers per entry, given as little-endian bytes. The numbers are stored
    /// as base64 text, preceded by their length in bytes. The more compact raw form is not valid XML, and
    /// fewer programs can read it.
    fn array<const N: usize>(
        &mut self,
        name: &str,
        kind: &str,
        components: usize,
        bytes: impl Iterator<Item = [u8; N]>,
    ) {
        let mut data = vec![0; 8];
        data.extend(bytes.flatten());
        let length = (data.len() - 8) as u64;
        data[..8].copy_from_slice(&length.to_le_bytes());
        self.xml += &format!("<DataArray type=\"{kind}\" Name=\"{}\" format=\"binary\"", escape(name));
        if components > 1 {
            self.xml += &format!(" NumberOfComponents=\"{components}\"");
        }
        self.xml += ">\n";
        append_base64(&mut self.xml, &data);
        self.xml += "\n</DataArray>\n";
    }

    fn tensors(&mut self, name: &str, values: impl Iterator<Item = [f64; 6]>) {
        let values = values.flat_map(|[xx, yy, zz, yz, xz, xy]| [xx, yy, zz, xy, yz, xz]);
        self.array(name, "Float64", 6, values.map(f64::to_le_bytes));
    }

    fn on_nodes(&mut self, fields: &[Field], points: &Points) {
        let nodes = || points.list.iter().map(|&(node, _)| node);
        let stresses = |regions: &[RegionStress]| -> Vec<[f64; 6]> {
            // `check` has found a value for every node.
            points.list.iter().filter_map(|&(node, region)| regions[region].at(node)).collect()
        };
        for field in fields {
            match field.values {
                FieldValues::Scalar(v) => {
                    self.array(field.name, "Float64", 1, nodes().map(|node| v[node].to_le_bytes()));
                }
                FieldValues::Vector(v) => {
                    self.array(
                        field.name,
                        "Float64",
                        3,
                        nodes().flat_map(|node| v[node]).map(f64::to_le_bytes),
                    );
                }
                FieldValues::Tensor(v) => self.tensors(field.name, nodes().map(|node| v[node])),
                FieldValues::Stress(regions) => self.tensors(field.name, stresses(regions).into_iter()),
                FieldValues::VonMises(regions) => {
                    let values = stresses(regions).into_iter().map(|stress| von_mises(&stress));
                    self.array(field.name, "Float64", 1, values.map(f64::to_le_bytes));
                }
            }
        }
    }

    fn on_elements(&mut self, fields: &[Field]) {
        for field in fields {
            match field.values {
                FieldValues::Scalar(v) => {
                    self.array(field.name, "Float64", 1, v.iter().map(|v| v.to_le_bytes()));
                }
                FieldValues::Vector(v) => {
                    self.array(field.name, "Float64", 3, v.iter().flatten().map(|v| v.to_le_bytes()));
                }
                FieldValues::Tensor(v) => self.tensors(field.name, v.iter().copied()),
                // `check` does not accept them here.
                FieldValues::Stress(_) | FieldValues::VonMises(_) => {}
            }
        }
    }
}

/// Points of the file.
struct Points {
    /// Node and region of each.
    list: Vec<(usize, usize)>,
    /// Points of copies by region and node.
    copies: HashMap<(usize, usize), usize>,
}

impl Points {
    /// Repeats the nodes between regions only if a field needs it.
    fn new(mesh: &Mesh, fields: &[Field]) -> Self {
        let mut first = vec![usize::MAX; mesh.nodes().len()];
        let elements = || mesh.element_regions().iter().enumerate();
        for (element, &region) in elements() {
            for &node in mesh.elements().nodes(element) {
                first[node] = first[node].min(region);
            }
        }
        let mut copies = BTreeSet::new();
        let is_stress =
            |field: &Field| matches!(field.values, FieldValues::Stress(_) | FieldValues::VonMises(_));
        if fields.iter().any(is_stress) {
            for (element, &region) in elements() {
                let nodes = mesh.elements().nodes(element).iter();
                copies.extend(nodes.filter(|&&node| first[node] != region).map(|&node| (region, node)));
            }
        }
        let mut list: Vec<_> = first.into_iter().enumerate().collect();
        let start = list.len();
        list.extend(copies.iter().map(|&(region, node)| (node, region)));
        let copies = copies.into_iter().enumerate().map(|(i, copy)| (copy, start + i)).collect();
        Self { list, copies }
    }

    fn of(&self, region: usize, node: usize) -> usize {
        self.copies.get(&(region, node)).copied().unwrap_or(node)
    }
}

fn write_grid(
    out: &mut impl Write,
    mesh: &Mesh,
    node_fields: &[Field],
    element_fields: &[Field],
) -> std::io::Result<()> {
    let count = mesh.elements().len();
    // VTK cell types 10 (linear) and 24 (quadratic tetrahedron); the node order is VTK's already.
    let (cell_type, nodes) = match mesh.elements() {
        Elements::Tet4(_) => (10_u8, 4),
        Elements::Tet10(_) => (24_u8, 10),
    };
    let int = |i: usize| (i as i64).to_le_bytes();

    let mut d = Document::default();
    d.xml += "<PointData>\n";
    let points = Points::new(mesh, node_fields);
    let nodes_of_points = || points.list.iter().map(|&(node, _)| node);
    d.array("node", "UInt64", 1, nodes_of_points().map(|node| mesh.node_tags()[node].to_le_bytes()));
    d.on_nodes(node_fields, &points);
    d.xml += "</PointData>\n<CellData>\n";
    d.array("element", "UInt64", 1, mesh.element_tags().iter().map(|t| t.to_le_bytes()));
    d.array("region", "Int64", 1, mesh.element_regions().iter().map(|&r| int(r)));
    d.on_elements(element_fields);
    d.xml += "</CellData>\n<Points>\n";
    d.array(
        "Points",
        "Float64",
        3,
        nodes_of_points().flat_map(|node| mesh.nodes()[node]).map(f64::to_le_bytes),
    );
    d.xml += "</Points>\n<Cells>\n";
    let connectivity = mesh.element_regions().iter().enumerate().flat_map(|(element, &region)| {
        mesh.elements().nodes(element).iter().map(move |&node| (region, node))
    });
    d.array("connectivity", "Int64", 1, connectivity.map(|(region, node)| int(points.of(region, node))));
    d.array("offsets", "Int64", 1, (1..=count).map(|e| int(e * nodes)));
    d.array("types", "UInt8", 1, std::iter::repeat_n([cell_type], count));
    d.xml += "</Cells>\n";

    write!(
        out,
        "<?xml version=\"1.0\"?>\n\
         <VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n\
         <UnstructuredGrid>\n<Piece NumberOfPoints=\"{}\" NumberOfCells=\"{count}\">\n{}</Piece>\n\
         </UnstructuredGrid>\n</VTKFile>\n",
        points.list.len(),
        d.xml
    )
}

/// Three bytes become four characters of six bits; `=` fills up the last group.
fn append_base64(text: &mut String, data: &[u8]) {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    text.reserve(data.len().div_ceil(3) * 4);
    for group in data.chunks(3) {
        let byte = |i: usize| u32::from(group.get(i).copied().unwrap_or(0));
        let bits = byte(0) << 16 | byte(1) << 8 | byte(2);
        for i in 0..4 {
            let index = (bits >> (18 - 6 * i) & 0x3f) as usize;
            text.push(if i <= group.len() { char::from(ALPHABET[index]) } else { '=' });
        }
    }
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

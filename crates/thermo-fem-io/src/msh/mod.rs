//! Gmsh `.msh` 4.1 reader, see [`read_msh`].

mod cursor;
mod sections;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use cursor::Cursor;
use sections::{Contents, ElementBlock, Shape};
use thermo_fem::mesh::{Elements, Mesh, MeshData, MeshError, Triangles};

/// Position in a mesh file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Location {
    /// One-based line of an ASCII file.
    Line(usize),
    /// Zero-based byte offset in a binary file.
    Byte(usize),
}

impl std::fmt::Display for Location {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Line(n) => write!(f, "line {n}"),
            Self::Byte(n) => write!(f, "byte {n}"),
        }
    }
}

/// A `.msh` file cannot be used.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MshError {
    /// The file cannot be read.
    #[error("cannot read {path}: {source}")]
    Io {
        /// Path as given.
        path: PathBuf,
        /// Cause.
        source: std::io::Error,
    },
    /// The file does not follow the format.
    #[error("{location}, section ${section}: {problem}")]
    Malformed {
        /// Where reading stopped.
        location: Location,
        /// Section name without the dollar sign.
        section: String,
        /// What is wrong.
        problem: String,
    },
    /// The file follows a format this reader does not support.
    #[error("{0}")]
    Unsupported(String),
    /// A section is missing.
    #[error("section ${0} is missing")]
    MissingSection(&'static str),
    /// A physical group has no name to refer to it by.
    #[error("the physical {kind} with tag {tag} has no name")]
    UnnamedGroup {
        /// "point", "curve", "surface" or "volume".
        kind: &'static str,
        /// Physical tag.
        tag: i32,
    },
    /// A volume has no physical group, so its material is unknown. Gmsh may have left its elements out of
    /// the file.
    #[error("volume {volume} belongs to no physical volume; add it to one or delete it from the geometry")]
    NoRegion {
        /// Tag of the geometric volume.
        volume: i32,
    },
    /// A volume or surface with a physical group has no elements, so part of the group is missing.
    #[error(
        "{kind} {tag} belongs to a physical group but has no elements: meshing it failed, or a compound merged \
         it with a neighbour, in which case it can be removed from the group"
    )]
    NoElements {
        /// "surface" or "volume".
        kind: &'static str,
        /// Tag of the geometric entity.
        tag: i32,
    },
    /// There are elements on a geometric entity that `$Entities` does not list, so their groups are unknown.
    #[error("the file has elements on {kind} {tag}, but does not list it")]
    UnknownEntity {
        /// "point", "curve", "surface" or "volume".
        kind: &'static str,
        /// Tag of the geometric entity.
        tag: i32,
    },
    /// An element uses a node that is not in the file.
    #[error("element {element} uses node {node}, which is not defined")]
    UnknownNode {
        /// Element tag.
        element: u64,
        /// Node tag.
        node: u64,
    },
    /// A named group lies outside the volume mesh.
    #[error("physical {kind} `{name}` contains node {node}, which belongs to no volume element")]
    OutsideVolume {
        /// "point", "curve" or "surface".
        kind: &'static str,
        /// Group name.
        name: String,
        /// Node tag.
        node: u64,
    },
    /// Linear and quadratic tetrahedra occur together.
    #[error("the mesh mixes linear and quadratic tetrahedra")]
    MixedDegree,
    /// The file is well-formed, but its mesh is not usable.
    #[error(transparent)]
    Mesh(#[from] MeshError),
}

/// Names of entity dimensions 0 to 3.
const KINDS: [&str; 4] = ["point", "curve", "surface", "volume"];

/// Reads a mesh file of Gmsh, format 4.1, ASCII or binary, with coordinates in m.
///
/// Physical groups become the named parts of the mesh: volumes are regions, surfaces are surfaces, curves and points are node sets. Every volume element
/// belongs to exactly one region. Nodes that no volume element uses are dropped, for example the centre of an arc.
///
/// # Errors
/// If the file cannot be read or is damaged, contains other volume elements than linear or quadratic tetrahedra, or if the mesh is [not valid](Mesh::new).
pub fn read_msh(path: impl AsRef<Path>) -> Result<Mesh, MshError> {
    Ok(Mesh::new(read_msh_data(path)?)?)
}

/// Reads a `.msh` 4.1 file from memory. Coordinates are taken as metres.
///
/// # Errors
/// Those of [`read_msh`], except for the access to a file.
pub fn parse_msh(bytes: &[u8]) -> Result<Mesh, MshError> {
    Ok(Mesh::new(parse_msh_data(bytes)?)?)
}

/// Like [`read_msh`], but leaves out the checks of the mesh itself. Use it for parts that were meshed one by one, which [`MeshData::join`] and [`Mesh::with_ties`] connect.
///
/// # Errors
/// If the file cannot be read or is damaged, or contains other volume elements than linear or quadratic tetrahedra.
pub fn read_msh_data(path: impl AsRef<Path>) -> Result<MeshData, MshError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|source| MshError::Io { path: path.into(), source })?;
    parse_msh_data(&bytes)
}

/// Like [`read_msh_data`], from memory.
///
/// # Errors
/// Those of [`read_msh_data`], except for the access to a file.
pub fn parse_msh_data(bytes: &[u8]) -> Result<MeshData, MshError> {
    assemble(Contents::parse(&mut Cursor::new(bytes))?)
}

fn assemble(contents: Contents) -> Result<MeshData, MshError> {
    let names = contents.names.unwrap_or_default();
    let entities = contents.entities.ok_or(MshError::MissingSection("Entities"))?;
    let (tags, coordinates) = contents.nodes.ok_or(MshError::MissingSection("Nodes"))?;
    let blocks = contents.elements.ok_or(MshError::MissingSection("Elements"))?;

    let volumes: Vec<_> = blocks.iter().filter(|b| b.dim == 3 && !b.tags.is_empty()).collect();
    if volumes.is_empty() {
        return Err(MeshError::NoElements.into());
    }
    if let Some(block) = blocks.iter().find(|b| !entities.contains_key(&(b.dim, b.entity))) {
        return Err(MshError::UnknownEntity { kind: KINDS[block.dim], tag: block.entity });
    }
    let meshed: HashSet<_> =
        blocks.iter().filter(|b| !b.tags.is_empty()).map(|b| (b.dim, b.entity)).collect();
    for ((dim, entity), groups) in &entities {
        if let Some(&tag) = groups.iter().find(|&&tag| !names.iter().any(|n| (n.dim, n.tag) == (*dim, tag))) {
            return Err(MshError::UnnamedGroup { kind: KINDS[*dim], tag });
        }
        if *dim == 3 && groups.is_empty() {
            return Err(MshError::NoRegion { volume: *entity });
        }
        // Curves can have no elements for a good reason: those at the poles of a sphere have no length.
        if *dim >= 2 && !groups.is_empty() && !meshed.contains(&(*dim, *entity)) {
            return Err(MshError::NoElements { kind: KINDS[*dim], tag: *entity });
        }
    }
    let in_group = |block: &ElementBlock, dim: usize, tag: i32| {
        block.dim == dim && entities.get(&(dim, block.entity)).is_some_and(|groups| groups.contains(&tag))
    };

    // Keep the nodes of the volume elements, in file order.
    let used: HashSet<u64> = volumes.iter().flat_map(|b| &b.nodes).copied().collect();
    let kept = || tags.iter().zip(&coordinates).filter(|(tag, _)| used.contains(tag));
    let node_tags: Vec<u64> = kept().map(|(&tag, _)| tag).collect();
    let index_of: HashMap<u64, usize> = node_tags.iter().enumerate().map(|(i, &tag)| (tag, i)).collect();

    let mut element_tags = Vec::new();
    let mut nodes = Vec::new();
    let mut regions: Vec<(String, Vec<usize>)> =
        names.iter().filter(|n| n.dim == 3).map(|n| (n.name.clone(), Vec::new())).collect();
    for block in &volumes {
        let elements = element_tags.len()..element_tags.len() + block.tags.len();
        for (group, region) in names.iter().filter(|n| n.dim == 3).zip(&mut regions) {
            if in_group(block, 3, group.tag) {
                region.1.extend(elements.clone());
            }
        }
        element_tags.extend(&block.tags);
        for (&element, tags) in block.tags.iter().zip(block.nodes.chunks_exact(block.shape.node_count())) {
            for &node in tags {
                nodes.push(*index_of.get(&node).ok_or(MshError::UnknownNode { element, node })?);
            }
        }
    }
    let quadratic = volumes.iter().any(|b| b.shape == Shape::Tet10);
    if quadratic && volumes.iter().any(|b| b.shape == Shape::Tet4) {
        return Err(MshError::MixedDegree);
    }
    let elements = if quadratic {
        // Gmsh numbers the last two mid-edge nodes the other way round.
        let to_internal = |mut nodes: [usize; 10]| {
            nodes.swap(8, 9);
            nodes
        };
        Elements::Tet10(nodes.as_chunks::<10>().0.iter().copied().map(to_internal).collect())
    } else {
        Elements::Tet4(nodes.as_chunks::<4>().0.to_vec())
    };

    let mut surfaces = Vec::new();
    let mut node_sets = Vec::new();
    for group in names.iter().filter(|n| n.dim < 3) {
        let mut members = Vec::new();
        for block in blocks.iter().filter(|b| in_group(b, group.dim, group.tag)) {
            for &node in &block.nodes {
                members.push(*index_of.get(&node).ok_or_else(|| MshError::OutsideVolume {
                    kind: KINDS[group.dim],
                    name: group.name.clone(),
                    node,
                })?);
            }
        }
        let name = group.name.clone();
        if group.dim == 2 {
            let mut shapes = blocks.iter().filter(|b| in_group(b, 2, group.tag)).map(|b| b.shape);
            let triangles = if shapes.clone().all(|s| s == Shape::Tri6) && quadratic {
                Triangles::Tri6(members.as_chunks::<6>().0.to_vec())
            } else if shapes.all(|s| s == Shape::Tri3) {
                Triangles::Tri3(members.as_chunks::<3>().0.to_vec())
            } else {
                return Err(MeshError::MixedDegree { surface: name }.into());
            };
            surfaces.push((name, triangles));
        } else {
            // Neighbouring line elements share nodes.
            let mut seen = HashSet::new();
            members.retain(|&n| seen.insert(n));
            node_sets.push((name, members));
        }
    }

    Ok(MeshData {
        nodes: kept().map(|(_, &x)| x).collect(),
        node_tags,
        elements,
        element_tags,
        regions,
        surfaces,
        node_sets,
    })
}

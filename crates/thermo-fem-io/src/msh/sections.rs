//! Sections of a `.msh` 4.1 file, as described in the Gmsh reference manual.

use std::collections::BTreeMap;

use super::cursor::{Cursor, Encoding};
use super::{KINDS, MshError};

/// A named physical group.
pub(super) struct GroupName {
    pub dim: usize,
    pub tag: i32,
    pub name: String,
}

/// Supported element types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    Point,
    Line2,
    Line3,
    Tri3,
    Tri6,
    Tet4,
    Tet10,
}

impl Shape {
    fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            15 => Self::Point,
            1 => Self::Line2,
            8 => Self::Line3,
            2 => Self::Tri3,
            9 => Self::Tri6,
            4 => Self::Tet4,
            11 => Self::Tet10,
            _ => return None,
        })
    }

    fn dim(self) -> usize {
        match self {
            Self::Point => 0,
            Self::Line2 | Self::Line3 => 1,
            Self::Tri3 | Self::Tri6 => 2,
            Self::Tet4 | Self::Tet10 => 3,
        }
    }

    pub fn node_count(self) -> usize {
        match self {
            Self::Point => 1,
            Self::Line2 => 2,
            Self::Line3 | Self::Tri3 => 3,
            Self::Tri6 => 6,
            Self::Tet4 => 4,
            Self::Tet10 => 10,
        }
    }
}

/// Elements of one type on one geometric entity.
pub(super) struct ElementBlock {
    pub dim: usize,
    pub entity: i32,
    pub shape: Shape,
    pub tags: Vec<u64>,
    /// Node tags of all elements in Gmsh order.
    pub nodes: Vec<u64>,
}

/// Physical tags of each entity, by dimension and entity tag.
type Entities = BTreeMap<(usize, i32), Vec<i32>>;
/// Node tags and coordinates.
type Nodes = (Vec<u64>, Vec<[f64; 3]>);

/// The sections that matter here, if present.
#[derive(Default)]
pub(super) struct Contents {
    pub names: Option<Vec<GroupName>>,
    pub entities: Option<Entities>,
    pub nodes: Option<Nodes>,
    pub elements: Option<Vec<ElementBlock>>,
}

impl Contents {
    pub fn parse(c: &mut Cursor) -> Result<Self, MshError> {
        c.skip_whitespace();
        if c.line()? != "$MeshFormat" {
            return Err(MshError::Unsupported(
                "not a Gmsh .msh file: it does not start with $MeshFormat".into(),
            ));
        }
        format(c)?;
        c.end_section()?;
        let mut contents = Self::default();
        loop {
            c.skip_whitespace();
            if c.at_end() {
                return Ok(contents);
            }
            let line = c.line()?;
            let Some(name) = line.strip_prefix('$').filter(|n| !n.is_empty() && !n.starts_with("End")) else {
                return Err(c.line_error(format!("expected the start of a section, found `{line}`")));
            };
            c.section = name.into();
            match name {
                "PhysicalNames" => once(c, &mut contents.names, physical_names)?,
                "Entities" => once(c, &mut contents.entities, entities)?,
                "Nodes" => once(c, &mut contents.nodes, nodes)?,
                "Elements" => once(c, &mut contents.elements, elements)?,
                "PartitionedEntities" => {
                    return Err(MshError::Unsupported("partitioned meshes are not supported".into()));
                }
                // Periodicity, comments, post-processing data and others do not affect the mesh.
                _ => c.skip_section()?,
            }
        }
    }
}

fn once<T>(
    c: &mut Cursor,
    target: &mut Option<T>,
    read: fn(&mut Cursor) -> Result<T, MshError>,
) -> Result<(), MshError> {
    if target.is_some() {
        return Err(c.line_error("the section occurs twice"));
    }
    *target = Some(read(c)?);
    c.end_section()
}

/// `version file-type data-size`, in binary files followed by the integer 1 to reveal the byte order.
fn format(c: &mut Cursor) -> Result<(), MshError> {
    let line = c.line()?;
    let fields: Vec<_> = line.split_whitespace().collect();
    let &[version, file_type, data_size] = fields.as_slice() else {
        return Err(c.line_error("expected version, file type and data size"));
    };
    if version != "4.1" {
        return Err(MshError::Unsupported(format!(
            "format version {version} is not supported; save the mesh as version 4.1 (gmsh -format msh41)"
        )));
    }
    if file_type == "0" {
        return Ok(());
    }
    if file_type != "1" || data_size != "8" {
        return Err(MshError::Unsupported(format!(
            "file type {file_type} with data size {data_size} is not supported"
        )));
    }
    c.encoding = Encoding::LittleEndian;
    match c.int("the byte order mark")?.to_le_bytes() {
        [1, 0, 0, 0] => {}
        [0, 0, 0, 1] => c.encoding = Encoding::BigEndian,
        _ => return Err(c.value_error("the byte order mark is not 1")),
    }
    Ok(())
}

/// Always text, even in binary files.
fn physical_names(c: &mut Cursor) -> Result<Vec<GroupName>, MshError> {
    let count: usize = match c.line()?.parse() {
        Ok(count) => count,
        Err(_) => return Err(c.line_error("expected the number of names")),
    };
    let mut names: Vec<GroupName> = Vec::new();
    for _ in 0..count {
        let line = c.line()?;
        // A name may contain spaces.
        let entry = (|| {
            let (numbers, rest) = line.split_once('"')?;
            let mut numbers = numbers.split_whitespace();
            let dim = numbers.next()?.parse().ok().filter(|&dim| dim < KINDS.len())?;
            // Gmsh writes a negative tag for a reversed orientation, here and in the entities.
            let tag = numbers.next()?.parse::<i32>().ok()?.saturating_abs();
            let name = rest.strip_suffix('"')?.to_owned();
            numbers.next().is_none().then_some(GroupName { dim, tag, name })
        })();
        let Some(entry) = entry else {
            return Err(c.line_error(format!("expected `dimension tag \"name\"`, found `{line}`")));
        };
        if let Some(other) = names.iter().find(|n| (n.dim, n.tag) == (entry.dim, entry.tag)) {
            return Err(c.line_error(format!(
                "the physical {} `{}` has the same tag as `{}`, apart from its sign",
                KINDS[entry.dim], entry.name, other.name
            )));
        }
        names.push(entry);
    }
    Ok(names)
}

fn entities(c: &mut Cursor) -> Result<Entities, MshError> {
    c.begin_record();
    let mut counts = [0; 4];
    for (count, kind) in counts.iter_mut().zip(KINDS) {
        *count = c.count(&format!("the number of {kind}s"))?;
    }
    c.end_record()?;
    let mut entities = Entities::new();
    for (dim, count) in counts.into_iter().enumerate() {
        for _ in 0..count {
            c.begin_record();
            let position = c.position();
            let tag = c.int("an entity tag")?;
            // A point has its coordinates, everything else a bounding box.
            for _ in 0..if dim == 0 { 3 } else { 6 } {
                c.double("a coordinate")?;
            }
            let mut groups = Vec::new();
            for _ in 0..c.count("the number of physical tags")? {
                groups.push(c.int("a physical tag")?.saturating_abs());
            }
            if dim > 0 {
                for _ in 0..c.count("the number of bounding entities")? {
                    c.int("a bounding entity")?;
                }
            }
            c.end_record()?;
            if entities.insert((dim, tag), groups).is_some() {
                return Err(c.error_at(position, format!("{} {tag} is listed twice", KINDS[dim])));
            }
        }
    }
    Ok(entities)
}

/// Entity dimension and tag at the start of a block.
fn block_entity(c: &mut Cursor) -> Result<(usize, i32), MshError> {
    c.begin_record();
    let dim = c.int("an entity dimension")?;
    let dim = usize::try_from(dim).ok().filter(|&d| d < KINDS.len());
    let dim = dim.ok_or_else(|| c.value_error("the entity dimension is not 0 to 3"))?;
    Ok((dim, c.int("an entity tag")?))
}

/// First record of the node and element sections.
struct Header {
    blocks: usize,
    /// Number of nodes or elements in all blocks.
    total: usize,
    position: usize,
}

impl Header {
    fn read(c: &mut Cursor) -> Result<Self, MshError> {
        c.begin_record();
        let position = c.position();
        let (blocks, total) = (c.count("the number of blocks")?, c.count("the total number")?);
        // Not needed.
        c.size("the smallest tag")?;
        c.size("the largest tag")?;
        c.end_record()?;
        Ok(Self { blocks, total, position })
    }

    fn check_total(&self, c: &Cursor, found: usize) -> Result<(), MshError> {
        if found == self.total {
            return Ok(());
        }
        let problem = format!("the header announces {} entries, but the blocks contain {found}", self.total);
        Err(c.error_at(self.position, problem))
    }
}

fn nodes(c: &mut Cursor) -> Result<Nodes, MshError> {
    let header = Header::read(c)?;
    let (mut tags, mut coordinates) = (Vec::new(), Vec::new());
    for _ in 0..header.blocks {
        let (dim, _) = block_entity(c)?;
        let parametric = c.int("the parametric flag")? != 0;
        let count = c.count("the number of nodes")?;
        c.end_record()?;
        for _ in 0..count {
            c.begin_record();
            tags.push(c.size("a node tag")?);
            c.end_record()?;
        }
        for _ in 0..count {
            c.begin_record();
            coordinates.push([c.double("x")?, c.double("y")?, c.double("z")?]);
            for _ in 0..if parametric { dim } else { 0 } {
                c.double("a parametric coordinate")?;
            }
            c.end_record()?;
        }
    }
    header.check_total(c, tags.len())?;
    Ok((tags, coordinates))
}

fn elements(c: &mut Cursor) -> Result<Vec<ElementBlock>, MshError> {
    let header = Header::read(c)?;
    let mut blocks = Vec::new();
    for _ in 0..header.blocks {
        let (dim, entity) = block_entity(c)?;
        let code = c.int("an element type")?;
        let Some(shape) = Shape::from_code(code) else {
            return Err(MshError::Unsupported(format!(
                "{} {entity} has elements of Gmsh type {code}; supported are linear and quadratic tetrahedra \
                 with their triangles, lines and points",
                KINDS[dim]
            )));
        };
        if shape.dim() != dim {
            return Err(c.value_error(format!("{} {entity} cannot have elements of type {code}", KINDS[dim])));
        }
        let elements = c.count("the number of elements")?;
        c.end_record()?;
        let mut block = ElementBlock { dim, entity, shape, tags: Vec::new(), nodes: Vec::new() };
        for _ in 0..elements {
            c.begin_record();
            block.tags.push(c.size("an element tag")?);
            for _ in 0..shape.node_count() {
                block.nodes.push(c.size("a node tag")?);
            }
            c.end_record()?;
        }
        blocks.push(block);
    }
    header.check_total(c, blocks.iter().map(|b| b.tags.len()).sum())?;
    Ok(blocks)
}

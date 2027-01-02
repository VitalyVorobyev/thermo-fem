//! Tetrahedral mesh with named regions, surfaces and node sets.
//!
//! A [`Mesh`] is checked when it is built, so later stages can rely on it: elements are not inverted,
//! neighbours share all nodes of their common face, every element has exactly one region, and every
//! surface triangle is a face of an element. Indices are zero-based; the tags of the mesh file are
//! kept for output.
//!
//! Parts are connected by the nodes of common faces. Coincident nodes that are not shared are an error; parts
//! that are meant to be separate need a real gap. Parts that touch or overlap without any coincident
//! nodes are not recognized and stay unconnected, unless their surfaces are [tied](Mesh::with_ties).

mod error;
mod split;
mod tie;
mod validate;

use std::collections::{BTreeSet, HashSet};

pub use error::{GroupKind, MeshError};
pub(crate) use tie::{Edge, Multiplier, Pair, SlowChanges, TiePoint, Weights, corners_and_middles};
pub use tie::{Tie, TiedSurfaces};

use crate::element::{
    ReferenceElement, TET4_FACES, TET10_FACES, Tet4, Tet10, Tri3, Tri6, map_surface, map_volume, quadrature,
};

/// A name does not lead to a group of the mesh. The errors of each kind of problem contain these cases.
#[derive(Debug)]
pub(crate) enum LookupError {
    Unknown {
        kind: &'static str,
        name: String,
    },
    /// It belongs to a surface and to a node set.
    Ambiguous(String),
}

/// Node indices of all volume elements. One mesh has one element type, because a linear and a
/// quadratic element cannot share an edge conformingly.
///
/// Another element type would be a breaking change on purpose: code that handles elements has to know it.
#[derive(Debug, Clone, PartialEq)]
pub enum Elements {
    /// Linear tetrahedra.
    Tet4(Vec<[usize; 4]>),
    /// Quadratic tetrahedra in VTK node order.
    Tet10(Vec<[usize; 10]>),
}

impl Elements {
    /// Number of elements.
    pub fn len(&self) -> usize {
        match self {
            Self::Tet4(e) => e.len(),
            Self::Tet10(e) => e.len(),
        }
    }

    /// Whether there are no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Nodes of element `index`: corners first.
    ///
    /// # Panics
    /// If `index` is out of range.
    pub fn nodes(&self, index: usize) -> &[usize] {
        match self {
            Self::Tet4(e) => &e[index],
            Self::Tet10(e) => &e[index],
        }
    }
}

/// Node indices of surface triangles; their orientation has no meaning.
#[derive(Debug, Clone, PartialEq)]
pub enum Triangles {
    /// Linear triangles, faces of [`Elements::Tet4`].
    Tri3(Vec<[usize; 3]>),
    /// Quadratic triangles, faces of [`Elements::Tet10`].
    Tri6(Vec<[usize; 6]>),
}

/// Unchecked input of [`Mesh::new`].
#[derive(Debug, Clone, PartialEq)]
pub struct MeshData {
    /// Coordinates in metres.
    pub nodes: Vec<[f64; 3]>,
    /// Tag of each node in the mesh file.
    pub node_tags: Vec<u64>,
    /// Volume elements.
    pub elements: Elements,
    /// Tag of each element in the mesh file.
    pub element_tags: Vec<u64>,
    /// Region names with their element indices. Together they cover each element once.
    pub regions: Vec<(String, Vec<usize>)>,
    /// Surface names with their triangles. Surfaces may overlap.
    pub surfaces: Vec<(String, Triangles)>,
    /// Node set names with their node indices. Node sets may overlap.
    pub node_sets: Vec<(String, Vec<usize>)>,
}

impl MeshData {
    /// Puts parts that were meshed one by one into one mesh, which [ties](Mesh::with_ties) can connect.
    ///
    /// Nodes, elements and groups follow each other in the order of the parts. The tags of every further part continue after the largest one so far, because meshers number each file anew.
    ///
    /// # Errors
    /// If linear and quadratic elements occur together, or a tag or an index of a part is not valid there. [`Mesh::new`] and [`Mesh::with_ties`] report names that occur in several parts.
    pub fn join(parts: impl IntoIterator<Item = Self>) -> Result<Self, MeshError> {
        let mut parts = parts.into_iter();
        let Some(mut all) = parts.next() else { return Err(MeshError::NoElements) };
        validate::check_part(&all)?;
        for part in parts {
            validate::check_part(&part)?;
            let (nodes, elements) = (all.nodes.len(), all.element_tags.len());
            append_tags(&mut all.node_tags, part.node_tags);
            append_tags(&mut all.element_tags, part.element_tags);
            all.nodes.extend(part.nodes);
            match (&mut all.elements, part.elements) {
                (Elements::Tet4(all), Elements::Tet4(part)) => all.extend(shifted(part, nodes)),
                (Elements::Tet10(all), Elements::Tet10(part)) => all.extend(shifted(part, nodes)),
                _ => return Err(MeshError::MixedParts),
            }
            let members = |group: Vec<usize>, by| group.into_iter().map(|i| i + by).collect();
            all.regions
                .extend(part.regions.into_iter().map(|(name, group)| (name, members(group, elements))));
            all.node_sets
                .extend(part.node_sets.into_iter().map(|(name, group)| (name, members(group, nodes))));
            all.surfaces.extend(part.surfaces.into_iter().map(|(name, triangles)| {
                let triangles = match triangles {
                    Triangles::Tri3(all) => Triangles::Tri3(shifted(all, nodes).collect()),
                    Triangles::Tri6(all) => Triangles::Tri6(shifted(all, nodes).collect()),
                };
                (name, triangles)
            }));
        }
        Ok(all)
    }
}

/// Tags that do not fit stay at the largest number, where [`Mesh::new`] finds them as duplicates.
fn append_tags(all: &mut Vec<u64>, part: Vec<u64>) {
    let last = all.iter().copied().max().unwrap_or(0);
    // Tags may start at zero.
    let shift = last.saturating_add(u64::from(part.contains(&0)));
    all.extend(part.into_iter().map(|tag| tag.saturating_add(shift)));
}

fn shifted<const N: usize>(all: Vec<[usize; N]>, by: usize) -> impl Iterator<Item = [usize; N]> {
    all.into_iter().map(move |nodes| nodes.map(|node| node + by))
}

/// Elements sharing a material.
#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    name: String,
    elements: Vec<usize>,
}

impl Region {
    /// Name from the mesh file.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Element indices.
    pub fn elements(&self) -> &[usize] {
        &self.elements
    }
}

/// One face of an element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Face {
    /// Element index.
    pub element: usize,
    /// Local face, an index into [`TET4_FACES`] and [`TET10_FACES`].
    pub local: usize,
}

/// A surface triangle, given by the element faces it lies on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Facet {
    /// The face whose outward normal is the normal of the facet. On an internal surface this is
    /// the side of the region listed first in the mesh. Within one region the choice is arbitrary
    /// and may change from facet to facet.
    pub face: Face,
    /// The face on the other side, if the surface lies inside the body.
    pub opposite: Option<Face>,
}

/// Triangles carrying boundary conditions.
#[derive(Debug, Clone, PartialEq)]
pub struct Surface {
    name: String,
    facets: Vec<Facet>,
}

impl Surface {
    /// Name from the mesh file.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Facets, each listed once.
    pub fn facets(&self) -> &[Facet] {
        &self.facets
    }
}

/// Individually named nodes, for example support points.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeSet {
    name: String,
    nodes: Vec<usize>,
}

impl NodeSet {
    /// Name from the mesh file.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Node indices, each listed once.
    pub fn nodes(&self) -> &[usize] {
        &self.nodes
    }
}

/// A checked, conforming tetrahedral mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    nodes: Vec<[f64; 3]>,
    node_tags: Vec<u64>,
    elements: Elements,
    element_tags: Vec<u64>,
    element_regions: Vec<usize>,
    regions: Vec<Region>,
    surfaces: Vec<Surface>,
    node_sets: Vec<NodeSet>,
    /// Names of the surfaces at which the mesh is split.
    split: Vec<String>,
    ties: Vec<Tie>,
}

impl Mesh {
    /// Checks the data and builds the mesh. The checks are listed in [`MeshError`].
    ///
    /// # Errors
    /// The first check that fails.
    pub fn new(data: MeshData) -> Result<Self, MeshError> {
        validate::build(data, &[])
    }

    /// Like [`new`](Self::new), and ties pairs of surfaces whose triangles do not match, for parts that were meshed one by one. Each part of the dependent surface follows the face of the other
    /// one that lies opposite, so a surface can be larger than the other. Faces belong to the tie if they are close, see [`TiedSurfaces::max_gap`], and their normals point at each other. Others are left out without an error, so check [`Tie::covered_area`].
    ///
    /// Nodes of both surfaces may coincide, but must not be shared. If the surfaces do not fit exactly, as with curved ones, the nodes of the dependent
    /// surface move so that gaps and overlaps vanish on average, as they have to for a rotation of the whole body to fit. Then rigid motions cause no stress.
    ///
    /// Choose the surface that lies entirely on the other one as the dependent one, and then the one with the smaller elements. A dependent surface with much larger elements makes the equations dense, which takes a lot of memory.
    ///
    /// # Errors
    /// The first check that fails. A surface of a tie must lie on the boundary and may belong to one tie only.
    pub fn with_ties(data: MeshData, ties: &[TiedSurfaces]) -> Result<Self, MeshError> {
        let mut mesh = validate::build(data, ties)?;
        if !ties.is_empty() {
            tie::tie(&mut mesh, ties)?;
            validate::check_moved(&mesh)?;
        }
        Ok(mesh)
    }

    /// Ties between surfaces, in the given order.
    pub fn ties(&self) -> &[Tie] {
        &self.ties
    }

    /// The tie called `name`.
    pub fn tie(&self, name: &str) -> Option<&Tie> {
        self.ties.iter().find(|tie| tie.name() == name)
    }

    /// The first tie that contains a face of the surface.
    pub(crate) fn tie_at(&self, surface: &Surface) -> Option<&Tie> {
        let key = |face: Face| (face.element, face.local);
        let faces: HashSet<_> = surface.facets().iter().map(|facet| key(facet.face)).collect();
        self.ties.iter().find(|tie| {
            let sides = [tie.dependent(), tie.independent()].map(|name| self.surface(name));
            sides.into_iter().flatten().flat_map(Surface::facets).any(|f| faces.contains(&key(f.face)))
        })
    }

    /// Splits the mesh at internal surfaces, so that each side has its own nodes there. This makes room for a jump of the
    /// temperature between parts that only touch, and of the displacement at [joints that give way](crate::elastic::ElasticModel::joints).
    ///
    /// The new nodes follow the existing ones, with the same coordinates and the same [tag](Self::node_tags). Elements,
    /// surfaces, node sets and regions keep their numbers and names; a node set contains all copies of its nodes. At an edge
    /// where a surface ends inside the body, the nodes stay shared, and neither can jump. Where several split surfaces meet, each part has its own
    /// copy.
    ///
    /// Give surfaces that adjoin each other in one call. One after the other gives the same mesh, but a surface that is too small to
    /// open without its neighbour is refused.
    ///
    /// # Errors
    /// If a surface is unknown or not inside the body, or its sides stay connected everywhere. Also if it cuts a tied surface so that a part of it is too small for the tie.
    pub fn split(&self, surfaces: &[&str]) -> Result<Self, MeshError> {
        let mut mesh = split::split(self, surfaces)?;
        tie::update(&mut mesh)?;
        Ok(mesh)
    }

    /// Whether the mesh is [split](Self::split) at a surface.
    pub fn is_split(&self, surface: &Surface) -> bool {
        self.split.contains(&surface.name)
    }

    /// Node coordinates in metres.
    pub fn nodes(&self) -> &[[f64; 3]] {
        &self.nodes
    }

    /// Tag of each node in the mesh file.
    pub fn node_tags(&self) -> &[u64] {
        &self.node_tags
    }

    /// Volume elements.
    pub fn elements(&self) -> &Elements {
        &self.elements
    }

    /// Tag of each element in the mesh file.
    pub fn element_tags(&self) -> &[u64] {
        &self.element_tags
    }

    /// Index into [`regions`](Self::regions) for each element.
    pub fn element_regions(&self) -> &[usize] {
        &self.element_regions
    }

    /// All regions.
    pub fn regions(&self) -> &[Region] {
        &self.regions
    }

    /// All surfaces.
    pub fn surfaces(&self) -> &[Surface] {
        &self.surfaces
    }

    /// All node sets.
    pub fn node_sets(&self) -> &[NodeSet] {
        &self.node_sets
    }

    /// The region called `name`.
    pub fn region(&self, name: &str) -> Option<&Region> {
        self.regions.iter().find(|r| r.name == name)
    }

    /// The surface called `name`.
    pub fn surface(&self, name: &str) -> Option<&Surface> {
        self.surfaces.iter().find(|s| s.name == name)
    }

    /// The node set called `name`.
    pub fn node_set(&self, name: &str) -> Option<&NodeSet> {
        self.node_sets.iter().find(|s| s.name == name)
    }

    /// The region called `name`, or an error.
    pub(crate) fn find_region(&self, name: &str) -> Result<&Region, LookupError> {
        self.region(name).ok_or_else(|| LookupError::Unknown { kind: "region", name: name.into() })
    }

    /// The surface called `name`, or an error.
    pub(crate) fn find_surface(&self, name: &str) -> Result<&Surface, LookupError> {
        self.surface(name).ok_or_else(|| LookupError::Unknown { kind: "surface", name: name.into() })
    }

    /// Nodes of a surface or node set, each once.
    pub(crate) fn named_nodes(&self, name: &str) -> Result<Vec<usize>, LookupError> {
        match (self.surface(name), self.node_set(name)) {
            (Some(_), Some(_)) => Err(LookupError::Ambiguous(name.into())),
            (Some(surface), None) => {
                // The sides of a split surface have different nodes.
                let faces = surface.facets().iter().flat_map(|facet| [Some(facet.face), facet.opposite]);
                let nodes: BTreeSet<_> = faces.flatten().flat_map(|face| self.face_nodes(face)).collect();
                Ok(nodes.into_iter().collect())
            }
            (None, Some(set)) => Ok(set.nodes().to_vec()),
            (None, None) => Err(LookupError::Unknown { kind: "surface or node set", name: name.into() }),
        }
    }

    /// Nodes of an element face in triangle order, corners first, seen from outside the element.
    ///
    /// # Panics
    /// If `face` does not belong to this mesh.
    pub fn face_nodes(&self, face: Face) -> impl ExactSizeIterator<Item = usize> + '_ {
        face_nodes(&self.elements, face)
    }

    /// Nodes on the other side of an internal facet, in the order in which [`face_nodes`](Self::face_nodes) gives those of its
    /// first side. They differ only where the mesh is split.
    pub(crate) fn opposite_nodes(&self, facet: Facet) -> Option<Vec<usize>> {
        let opposite: Vec<_> = self.face_nodes(facet.opposite?).collect();
        let tag = |node: usize| self.node_tags[node];
        let partner = |node| opposite.iter().copied().find(|&other| tag(other) == tag(node));
        self.face_nodes(facet.face).map(partner).collect()
    }

    /// Whether the two sides of a facet have different nodes, at least in part.
    pub(crate) fn is_open(&self, facet: Facet) -> bool {
        self.opposite_nodes(facet).is_some_and(|nodes| self.face_nodes(facet.face).ne(nodes))
    }

    /// For every node the first of those that move together if only the faces that `is_joint` accepts give way, see [`split::joined_nodes`].
    pub(crate) fn joined_nodes(&self, is_joint: impl Fn(Face) -> bool) -> Vec<usize> {
        split::joined_nodes(self, is_joint)
    }

    /// Whether the sides of a split surface can move apart in every patch of it, if the nodes with the same `owner` move together.
    pub(crate) fn opens(&self, surface: &Surface, owner: impl Fn(usize) -> usize) -> bool {
        split::every_patch_opens(self, surface, |facet| {
            let opposite = self.opposite_nodes(facet).unwrap_or_default();
            self.face_nodes(facet.face).zip(opposite).any(|(a, b)| owner(a) != owner(b))
        })
    }

    /// Volume of a region in m³. The rule is exact for curved elements, whose Jacobian determinant is
    /// a cubic polynomial.
    ///
    /// # Panics
    /// If `region` belongs to a larger mesh.
    pub fn volume(&self, region: &Region) -> f64 {
        fn sum<E: ReferenceElement<3, N>, const N: usize>(
            mesh: &Mesh,
            all: &[[usize; N]],
            of: &[usize],
        ) -> f64 {
            of.iter()
                .map(|&e| {
                    let x = all[e].map(|n| mesh.nodes[n]);
                    let points = quadrature::TET_14.points.iter();
                    points
                        .map(|p| match map_volume::<E, N>(&x, p.xi) {
                            Ok(map) => map.determinant * p.weight,
                            // Excluded when the mesh was built.
                            Err(_) => f64::NAN,
                        })
                        .sum::<f64>()
                })
                .sum()
        }
        match &self.elements {
            Elements::Tet4(all) => sum::<Tet4, 4>(self, all, &region.elements),
            Elements::Tet10(all) => sum::<Tet10, 10>(self, all, &region.elements),
        }
    }

    /// Area of a surface in m², by the 7-point rule: exact for flat triangles, an approximation that
    /// improves with refinement for curved ones.
    ///
    /// # Panics
    /// If `surface` belongs to a larger mesh.
    pub fn area(&self, surface: &Surface) -> f64 {
        self.sum_area(surface, |a| [(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()])[0]
    }

    /// Integral of the unit normal over a surface in m²: zero if it encloses a volume, area times normal if
    /// it is flat and lies on the boundary or between two regions. The normal points out of the body, or
    /// out of the region listed first. `None` if one region lies on both sides, because the normals then
    /// have no common meaning.
    ///
    /// # Panics
    /// If `surface` belongs to a larger mesh.
    pub fn area_vector(&self, surface: &Surface) -> Option<[f64; 3]> {
        let region = |face: Face| self.element_regions[face.element];
        let front: HashSet<usize> = surface.facets.iter().map(|f| region(f.face)).collect();
        let mut back = surface.facets.iter().filter_map(|f| f.opposite).map(region);
        (!back.any(|r| front.contains(&r))).then(|| self.sum_area(surface, |a| a))
    }

    fn sum_area<const M: usize>(&self, surface: &Surface, value: impl Fn([f64; 3]) -> [f64; M]) -> [f64; M] {
        let mut sum = [0.0; M];
        for facet in &surface.facets {
            for p in quadrature::TRI_7.points {
                let area_vector = match self.elements {
                    Elements::Tet4(_) => map_surface::<Tri3, 3>(&self.face_coordinates(facet.face), p.xi),
                    Elements::Tet10(_) => map_surface::<Tri6, 6>(&self.face_coordinates(facet.face), p.xi),
                }
                .area_vector;
                for (s, v) in sum.iter_mut().zip(value(area_vector)) {
                    *s += v * p.weight;
                }
            }
        }
        sum
    }

    fn face_coordinates<const N: usize>(&self, face: Face) -> [[f64; 3]; N] {
        let mut x = [[0.0; 3]; N];
        for (x, n) in x.iter_mut().zip(self.face_nodes(face)) {
            *x = self.nodes[n];
        }
        x
    }
}

fn face_nodes(elements: &Elements, face: Face) -> impl ExactSizeIterator<Item = usize> + '_ {
    let local: &[usize] = match elements {
        Elements::Tet4(_) => &TET4_FACES[face.local],
        Elements::Tet10(_) => &TET10_FACES[face.local],
    };
    let nodes = elements.nodes(face.element);
    local.iter().map(|&n| nodes[n])
}

//! Checks behind [`Mesh::new`].

use std::collections::{HashMap, HashSet};

use super::{
    Elements, Face, Facet, GroupKind, Mesh, MeshData, MeshError, NodeSet, Region, Surface, TiedSurfaces,
    Triangles,
};
use crate::element::{GeometryError, TET_EDGES, TET4_FACES, Tet4, check_everywhere, map_volume};

pub(super) fn build(data: MeshData, ties: &[TiedSurfaces]) -> Result<Mesh, MeshError> {
    let MeshData { nodes, node_tags, elements, element_tags, regions, surfaces, node_sets } = data;
    if elements.is_empty() {
        return Err(MeshError::NoElements);
    }
    check_tags("node", nodes.len(), &node_tags)?;
    check_tags("element", elements.len(), &element_tags)?;
    if let Some(n) = nodes.iter().position(|x| x.iter().any(|v| !v.is_finite())) {
        return Err(MeshError::CoordinateNotFinite { node: node_tags[n] });
    }
    check_usage(&elements, &node_tags, &element_tags)?;

    let element_regions = assign_regions(&regions, &element_tags)?;
    check_shapes(&nodes, &elements).map_err(|(e, source)| MeshError::BadElement {
        element: element_tags[e],
        region: regions[element_regions[e]].0.clone(),
        source,
    })?;

    let mid_nodes = match &elements {
        Elements::Tet4(_) => HashMap::new(),
        Elements::Tet10(all) => match_edges(all, &node_tags, &element_tags)?,
    };
    let faces = match_faces(&elements, &element_regions, &element_tags)?;
    check_coincidence(&nodes, &elements, &node_tags, &faces, &TiedSides::new(&surfaces, ties)?)?;

    check_names(GroupKind::Surface, surfaces.iter().map(|s| s.0.as_str()))?;
    let surfaces = surfaces
        .into_iter()
        .map(|(name, triangles)| locate(name, &triangles, &elements, &faces, &mid_nodes, &node_tags))
        .collect::<Result<_, _>>()?;

    check_names(GroupKind::NodeSet, node_sets.iter().map(|s| s.0.as_str()))?;
    for (name, members) in &node_sets {
        check_members(GroupKind::NodeSet, name, "node", members, &node_tags)?;
    }

    Ok(Mesh {
        nodes,
        node_tags,
        elements,
        element_tags,
        element_regions,
        regions: regions.into_iter().map(|(name, elements)| Region { name, elements }).collect(),
        surfaces,
        node_sets: node_sets.into_iter().map(|(name, nodes)| NodeSet { name, nodes }).collect(),
        split: Vec::new(),
        ties: Vec::new(),
    })
}

/// Checks the tags and indices of a part before others are appended. Afterwards, a wrong index could belong to a node of another part.
pub(super) fn check_part(part: &MeshData) -> Result<(), MeshError> {
    check_tags("node", part.nodes.len(), &part.node_tags)?;
    check_tags("element", part.elements.len(), &part.element_tags)?;
    check_usage(&part.elements, &part.node_tags, &part.element_tags)?;
    for (name, members) in &part.regions {
        check_members(GroupKind::Region, name, "element", members, &part.element_tags)?;
    }
    for (name, members) in &part.node_sets {
        check_members(GroupKind::NodeSet, name, "node", members, &part.node_tags)?;
    }
    for (name, triangles) in &part.surfaces {
        match triangles {
            Triangles::Tri3(all) => check_corners(name, all.as_flattened(), part.nodes.len())?,
            Triangles::Tri6(all) => check_corners(name, all.as_flattened(), part.nodes.len())?,
        }
    }
    Ok(())
}

/// Every node of the triangles of a surface is one of `count`.
fn check_corners(surface: &str, nodes: &[usize], count: usize) -> Result<(), MeshError> {
    match nodes.iter().find(|&&node| node >= count) {
        Some(&index) => {
            let context = format!("surface `{surface}`");
            Err(MeshError::IndexOutOfRange { context, what: "node", index, count })
        }
        None => Ok(()),
    }
}

/// Checks the elements again after nodes have moved.
pub(super) fn check_moved(mesh: &Mesh) -> Result<(), MeshError> {
    check_shapes(&mesh.nodes, &mesh.elements)
        .map_err(|(e, _)| MeshError::TieFoldsElement { element: mesh.element_tags[e] })
}

/// Faces by the sorted nodes at their corners, with the position of their tie and whether they are on its dependent side, and all nodes of them.
#[derive(Default)]
struct TiedSides {
    faces: HashMap<[usize; 3], (usize, bool)>,
    nodes: HashSet<usize>,
}

impl TiedSides {
    fn new(surfaces: &[(String, Triangles)], ties: &[TiedSurfaces]) -> Result<Self, MeshError> {
        let mut sides = Self::default();
        for (i, tie) in ties.iter().enumerate() {
            if tie.dependent == tie.independent {
                let (tie, surface) = (tie.name.clone(), tie.dependent.clone());
                return Err(MeshError::TiedToItself { tie, surface });
            }
            for (name, is_dependent) in [(&tie.dependent, true), (&tie.independent, false)] {
                let Some((_, triangles)) = surfaces.iter().find(|(other, _)| other == name) else {
                    return Err(MeshError::TieSurface { tie: tie.name.clone(), surface: name.clone() });
                };
                let all: Vec<&[usize]> = match triangles {
                    Triangles::Tri3(all) => all.iter().map(|nodes| &nodes[..]).collect(),
                    Triangles::Tri6(all) => all.iter().map(|nodes| &nodes[..]).collect(),
                };
                for nodes in all {
                    sides.faces.insert(sorted([nodes[0], nodes[1], nodes[2]]), (i, is_dependent));
                    sides.nodes.extend(nodes);
                }
            }
        }
        Ok(sides)
    }

    /// Whether two faces are on opposite sides of one tie.
    fn are_tied(&self, a: &[usize; 3], b: &[usize; 3]) -> bool {
        match (self.faces.get(a), self.faces.get(b)) {
            (Some(a), Some(b)) => a.0 == b.0 && a.1 != b.1,
            _ => false,
        }
    }
}

fn check_tags(what: &'static str, count: usize, tags: &[u64]) -> Result<(), MeshError> {
    if tags.len() != count {
        let what = if what == "node" { "node tags" } else { "element tags" };
        return Err(MeshError::LengthMismatch { what, expected: count, found: tags.len() });
    }
    let mut seen = HashSet::with_capacity(count);
    match tags.iter().find(|&&t| !seen.insert(t)) {
        Some(&tag) => Err(MeshError::DuplicateTag { what, tag }),
        None => Ok(()),
    }
}

/// Every index is valid and every node belongs to an element.
fn check_usage(elements: &Elements, node_tags: &[u64], element_tags: &[u64]) -> Result<(), MeshError> {
    let mut used = vec![false; node_tags.len()];
    for (e, tag) in element_tags.iter().enumerate() {
        for &index in elements.nodes(e) {
            *used.get_mut(index).ok_or_else(|| MeshError::IndexOutOfRange {
                context: format!("element {tag}"),
                what: "node",
                index,
                count: node_tags.len(),
            })? = true;
        }
    }
    match used.iter().position(|&u| !u) {
        Some(n) => Err(MeshError::UnusedNode { node: node_tags[n] }),
        None => Ok(()),
    }
}

fn check_names<'a>(kind: GroupKind, names: impl Iterator<Item = &'a str>) -> Result<(), MeshError> {
    let mut seen = HashSet::new();
    for name in names {
        if name.is_empty() {
            return Err(MeshError::EmptyName { kind });
        }
        if !seen.insert(name) {
            return Err(MeshError::DuplicateName { kind, name: name.into() });
        }
    }
    Ok(())
}

fn check_members(
    kind: GroupKind,
    name: &str,
    what: &'static str,
    members: &[usize],
    tags: &[u64],
) -> Result<(), MeshError> {
    if members.is_empty() {
        return Err(MeshError::EmptyGroup { kind, name: name.into() });
    }
    let mut seen = HashSet::with_capacity(members.len());
    for &index in members {
        let tag = tags.get(index).ok_or_else(|| MeshError::IndexOutOfRange {
            context: format!("{kind} `{name}`"),
            what,
            index,
            count: tags.len(),
        })?;
        if !seen.insert(index) {
            return Err(MeshError::DuplicateMember {
                kind,
                name: name.into(),
                member: format!("{what} {tag}"),
            });
        }
    }
    Ok(())
}

fn assign_regions(regions: &[(String, Vec<usize>)], element_tags: &[u64]) -> Result<Vec<usize>, MeshError> {
    check_names(GroupKind::Region, regions.iter().map(|r| r.0.as_str()))?;
    let mut assigned = vec![None; element_tags.len()];
    for (r, (name, members)) in regions.iter().enumerate() {
        check_members(GroupKind::Region, name, "element", members, element_tags)?;
        for &e in members {
            if let Some(first) = assigned[e].replace(r) {
                let first: &(String, _) = &regions[first];
                return Err(MeshError::TwoRegions {
                    element: element_tags[e],
                    first: first.0.clone(),
                    second: name.clone(),
                });
            }
        }
    }
    let regions = assigned.into_iter().zip(element_tags);
    regions.map(|(r, &element)| r.ok_or(MeshError::NoRegion { element })).collect()
}

/// Positive Jacobian everywhere; returns the first bad element.
fn check_shapes(nodes: &[[f64; 3]], elements: &Elements) -> Result<(), (usize, GeometryError)> {
    fn check<const N: usize>(
        nodes: &[[f64; 3]],
        elements: &[[usize; N]],
        is_valid: impl Fn(&[[f64; 3]; N]) -> Result<(), GeometryError>,
    ) -> Result<(), (usize, GeometryError)> {
        let check = |(e, element): (usize, &[usize; N])| {
            is_valid(&element.map(|n| nodes[n])).map_err(|error| (e, error))
        };
        elements.iter().enumerate().try_for_each(check)
    }
    match elements {
        // The Jacobian is constant.
        Elements::Tet4(all) => check(nodes, all, |x| map_volume::<Tet4, 4>(x, [0.25; 3]).map(|_| ())),
        Elements::Tet10(all) => check(nodes, all, check_everywhere),
    }
}

fn sorted<const N: usize>(mut key: [usize; N]) -> [usize; N] {
    key.sort_unstable();
    key
}

/// Maps each edge, given by its sorted corners, to its mid-edge node. Fails if elements disagree about
/// that node, if two edges share one, or if it is a corner of another element.
fn match_edges(
    elements: &[[usize; 10]],
    node_tags: &[u64],
    element_tags: &[u64],
) -> Result<HashMap<[usize; 2], usize>, MeshError> {
    let error = |e: usize, n: usize, reason| MeshError::NotConforming {
        element: element_tags[e],
        node: node_tags[n],
        reason,
    };
    let mut is_corner = vec![false; node_tags.len()];
    for &n in elements.iter().flat_map(|element| &element[..4]) {
        is_corner[n] = true;
    }
    let mut mid_nodes = HashMap::new();
    let mut edge_of = vec![None; node_tags.len()];
    for (e, element) in elements.iter().enumerate() {
        for (corners, &mid) in TET_EDGES.iter().zip(&element[4..]) {
            if is_corner[mid] {
                return Err(error(e, mid, "a mid-edge node is the corner of another element"));
            }
            let edge = sorted(corners.map(|c| element[c]));
            if *mid_nodes.entry(edge).or_insert(mid) != mid {
                return Err(error(e, mid, "a neighbour has another mid-edge node on the same edge"));
            }
            if *edge_of[mid].get_or_insert(edge) != edge {
                return Err(error(e, mid, "the mid-edge node is used on two different edges"));
            }
        }
    }
    Ok(mid_nodes)
}

/// Maps each face, given by its sorted corners, to the element faces on it. Fails if two elements lie on
/// the same side.
fn match_faces(
    elements: &Elements,
    element_regions: &[usize],
    element_tags: &[u64],
) -> Result<HashMap<[usize; 3], Facet>, MeshError> {
    // Seen from outside, the corners of a face run clockwise for one neighbour and counterclockwise for the
    // other. Relative to the sorted order this is the parity of the permutation.
    let is_odd = |[a, b, c]: [usize; 3]| (a > b) ^ (b > c) ^ (a > c);
    let corners = |face: Face| TET4_FACES[face.local].map(|c| elements.nodes(face.element)[c]);
    let mut faces: HashMap<_, Facet> = HashMap::with_capacity(2 * elements.len());
    // Going through the regions in order puts the first region's side first.
    let mut order: Vec<_> = (0..elements.len()).collect();
    order.sort_by_key(|&e| element_regions[e]);
    for element in order {
        for local in 0..TET4_FACES.len() {
            let face = Face { element, local };
            let Some(facet) = faces.get_mut(&sorted(corners(face))) else {
                faces.insert(sorted(corners(face)), Facet { face, opposite: None });
                continue;
            };
            let same_side = is_odd(corners(facet.face)) == is_odd(corners(face));
            let other = if same_side { Some(facet.face) } else { facet.opposite.replace(face) };
            if let Some(other) = other {
                let elements = [other.element, element].map(|e| element_tags[e]);
                return Err(MeshError::OverlappingElements { elements });
            }
        }
    }
    Ok(faces)
}

/// Finds nodes at the same place: parts that touch without being connected, or a part that was not cut out
/// of the one around it.
/// Nodes of `tied` surfaces may coincide: with those of the other side, and where two parts meet at the edge of a third one. But no two faces may, unless a tie connects them.
fn check_coincidence(
    nodes: &[[f64; 3]],
    elements: &Elements,
    node_tags: &[u64],
    faces: &HashMap<[usize; 3], Facet>,
    tied: &TiedSides,
) -> Result<(), MeshError> {
    let is_tied = |a: usize, b: usize| tied.nodes.contains(&a) && tied.nodes.contains(&b);
    let distance = |a: usize, b: usize| {
        let squares = nodes[a].iter().zip(nodes[b]).map(|(a, b)| (a - b).powi(2));
        squares.sum::<f64>().sqrt()
    };
    let edges = (0..elements.len()).flat_map(|e| TET_EDGES.map(|edge| edge.map(|c| elements.nodes(e)[c])));
    let shortest = edges.map(|[a, b]| distance(a, b)).fold(f64::INFINITY, f64::min);
    // Far above round-off in the file, far below any intended gap.
    let tolerance = 1e-6 * shortest;

    // Nodes closer than the tolerance are in the same or in neighbouring cells of this grid.
    let cell = |n: usize| nodes[n].map(|x| (x / tolerance).floor() as i64);
    let mut cells: HashMap<[i64; 3], usize> = HashMap::with_capacity(nodes.len());
    // Further nodes of a cell, which only ties allow.
    let mut more: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    // Nodes at the place of each node.
    let mut partners: HashMap<usize, Vec<usize>> = HashMap::new();
    for n in 0..nodes.len() {
        let [x, y, z] = cell(n);
        for i in 0..27 {
            let shift = |c: i64, step: i64| c.saturating_add(i / step % 3 - 1);
            let cell = [shift(x, 1), shift(y, 3), shift(z, 9)];
            let near = cells.get(&cell).into_iter().chain(more.get(&cell).into_iter().flatten()).copied();
            for other in near.filter(|&other| distance(other, n) <= tolerance) {
                if !is_tied(other, n) {
                    return Err(MeshError::CoincidentNodes { nodes: [other, n].map(|n| node_tags[n]) });
                }
                partners.entry(n).or_default().push(other);
                partners.entry(other).or_default().push(n);
            }
        }
        if let Some(other) = cells.insert([x, y, z], n) {
            more.entry([x, y, z]).or_default().push(other);
        }
    }

    let none = Vec::new();
    let of_node = |n: usize| partners.get(&n).unwrap_or(&none);
    let coincident = faces.keys().flat_map(|face| {
        let [a, b, c] = face.map(of_node);
        let others =
            a.iter().flat_map(move |&a| b.iter().flat_map(move |&b| c.iter().map(move |&c| [a, b, c])));
        others.map(move |other| (face, other))
    });
    let untied = coincident.filter(|(face, other)| {
        let other = sorted(*other);
        faces.contains_key(&other) && !tied.are_tied(face, &other)
    });
    // The order of the faces is arbitrary.
    match untied.map(|(face, other)| [face[0], other[0]]).min() {
        Some(nodes) => Err(MeshError::CoincidentNodes { nodes: nodes.map(|n| node_tags[n]) }),
        None => Ok(()),
    }
}

/// Finds the element faces of all triangles of a surface.
fn locate(
    name: String,
    triangles: &Triangles,
    elements: &Elements,
    faces: &HashMap<[usize; 3], Facet>,
    mid_nodes: &HashMap<[usize; 2], usize>,
    node_tags: &[u64],
) -> Result<Surface, MeshError> {
    let kind = GroupKind::Surface;
    let triangles: Vec<&[usize]> = match (triangles, elements) {
        (Triangles::Tri3(t), Elements::Tet4(_)) => t.iter().map(|t| &t[..]).collect(),
        (Triangles::Tri6(t), Elements::Tet10(_)) => t.iter().map(|t| &t[..]).collect(),
        _ => return Err(MeshError::MixedDegree { surface: name }),
    };
    if triangles.is_empty() {
        return Err(MeshError::EmptyGroup { kind, name });
    }
    let mut seen = HashSet::with_capacity(triangles.len());
    let mut facets = Vec::with_capacity(triangles.len());
    for nodes in triangles {
        check_corners(&name, nodes, node_tags.len())?;
        let key = sorted([nodes[0], nodes[1], nodes[2]]);
        // Zip stops at once for linear triangles, which have no mid-edge nodes.
        let mids_match = nodes[3..]
            .iter()
            .zip([[0, 1], [1, 2], [0, 2]])
            .all(|(mid, edge)| mid_nodes.get(&sorted(edge.map(|c| nodes[c]))) == Some(mid));
        let tags = || nodes.iter().map(|&n| node_tags[n]).collect::<Vec<_>>();
        let Some(&facet) = faces.get(&key).filter(|_| mids_match) else {
            return Err(MeshError::FacetNotOnElement { nodes: tags(), surface: name });
        };
        if !seen.insert(key) {
            let member = format!("the triangle with nodes {:?}", tags());
            return Err(MeshError::DuplicateMember { kind, name, member });
        }
        facets.push(facet);
    }
    Ok(Surface { name, facets })
}

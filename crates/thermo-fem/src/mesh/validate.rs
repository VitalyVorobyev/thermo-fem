//! Checks behind [`Mesh::new`].

use std::collections::{HashMap, HashSet};

use super::{
    Elements, Face, Facet, GroupKind, Mesh, MeshData, MeshError, NodeSet, Region, Surface, Triangles,
};
use crate::element::{
    ReferenceElement, TET4_FACES, Tet4, Tet10, map_volume,
    quadrature::{TET_4, TET_14},
};

/// Corners joined by the mid-edge nodes 4 to 9.
const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];

pub(super) fn build(data: MeshData) -> Result<Mesh, MeshError> {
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
    })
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

/// Positive Jacobian at all quadrature points and nodes; returns the first bad element.
fn check_shapes(
    nodes: &[[f64; 3]],
    elements: &Elements,
) -> Result<(), (usize, crate::element::GeometryError)> {
    fn check<E: ReferenceElement<3, N>, const N: usize>(
        nodes: &[[f64; 3]],
        elements: &[[usize; N]],
    ) -> Result<(), (usize, crate::element::GeometryError)> {
        let rules = TET_4.points.iter().chain(TET_14.points).map(|p| p.xi);
        let points: Vec<_> = E::NODES.into_iter().chain(rules).collect();
        for (e, element) in elements.iter().enumerate() {
            let x = element.map(|n| nodes[n]);
            for &xi in &points {
                map_volume::<E, N>(&x, xi).map_err(|source| (e, source))?;
            }
        }
        Ok(())
    }
    match elements {
        // Constant Jacobian, but checking every point is cheap enough to share the code.
        Elements::Tet4(all) => check::<Tet4, 4>(nodes, all),
        Elements::Tet10(all) => check::<Tet10, 10>(nodes, all),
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
        for (corners, &mid) in EDGES.iter().zip(&element[4..]) {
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

/// Maps each face, given by its sorted corners, to the element faces on it.
fn match_faces(
    elements: &Elements,
    element_regions: &[usize],
    element_tags: &[u64],
) -> Result<HashMap<[usize; 3], Facet>, MeshError> {
    let mut faces: HashMap<_, Facet> = HashMap::with_capacity(2 * elements.len());
    // Going through the regions in order puts the first region's side first.
    let mut order: Vec<_> = (0..elements.len()).collect();
    order.sort_by_key(|&e| element_regions[e]);
    for element in order {
        let nodes = elements.nodes(element);
        for (local, corners) in TET4_FACES.iter().enumerate() {
            let face = Face { element, local };
            let key = sorted(corners.map(|c| nodes[c]));
            match faces.get_mut(&key) {
                None => {
                    faces.insert(key, Facet { face, opposite: None });
                }
                Some(facet) => {
                    if let Some(second) = facet.opposite.replace(face) {
                        let elements = [facet.face.element, second.element, element];
                        return Err(MeshError::OverlappingElements {
                            elements: elements.map(|e| element_tags[e]),
                        });
                    }
                }
            }
        }
    }
    Ok(faces)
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
        if let Some(&index) = nodes.iter().find(|&&n| n >= node_tags.len()) {
            let context = format!("surface `{name}`");
            return Err(MeshError::IndexOutOfRange { context, what: "node", index, count: node_tags.len() });
        }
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

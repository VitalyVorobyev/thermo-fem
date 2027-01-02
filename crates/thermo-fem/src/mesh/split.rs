//! Duplicates nodes along internal surfaces, see [`Mesh::split`].

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{Elements, Face, Facet, Mesh, MeshError, Surface};
use crate::element::TET4_FACES;

pub(super) fn split(mesh: &Mesh, names: &[&str]) -> Result<Mesh, MeshError> {
    let mut split = mesh.split.clone();
    for &name in names {
        if mesh.surface(name).is_none() {
            return Err(MeshError::NoSuchSurface(name.into()));
        }
        if !split.iter().any(|known| known == name) {
            split.push(name.into());
        }
    }
    // Also the surfaces split before. Facets of theirs that did not open must not become a way through the new ones.
    let mut cut_faces = HashSet::new();
    for surface in split.iter().filter_map(|name| mesh.surface(name)) {
        for facet in &surface.facets {
            let opposite = facet.opposite.ok_or_else(|| MeshError::SplitAtBoundary(surface.name.clone()))?;
            cut_faces.extend([facet.face, opposite].map(|face| (face.element, face.local)));
        }
    }
    let mut mesh = Mesh { split, ..mesh.clone() };

    // Elements at every node of the split surfaces. Ordered maps make the numbering of new nodes reproducible.
    let mut elements_at: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &(element, local) in &cut_faces {
        for node in mesh.face_nodes(Face { element, local }) {
            elements_at.entry(node).or_default();
        }
    }
    for element in 0..mesh.elements.len() {
        for node in mesh.elements.nodes(element) {
            if let Some(elements) = elements_at.get_mut(node) {
                elements.push(element);
            }
        }
    }

    let mut copies: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut moved = Vec::new();
    for (&node, elements) in &elements_at {
        let parts = parts_at(&mesh, node, elements, &cut_faces);
        for part in parts.into_iter().skip(1) {
            let copy = mesh.nodes.len();
            mesh.nodes.push(mesh.nodes[node]);
            mesh.node_tags.push(mesh.node_tags[node]);
            copies.entry(node).or_default().push(copy);
            moved.extend(part.into_iter().map(|element| (element, node, copy)));
        }
    }
    for (element, node, copy) in moved {
        let nodes: &mut [usize] = match &mut mesh.elements {
            Elements::Tet4(all) => &mut all[element],
            Elements::Tet10(all) => &mut all[element],
        };
        nodes.iter_mut().filter(|slot| **slot == node).for_each(|slot| *slot = copy);
    }
    for &name in names {
        if let Some(surface) = mesh.surface(name)
            && !every_patch_opens(&mesh, surface, |facet| mesh.is_open(facet))
        {
            return Err(MeshError::CannotOpen(name.into()));
        }
    }
    for set in &mut mesh.node_sets {
        let new: Vec<_> = set.nodes.iter().filter_map(|node| copies.get(node)).flatten().copied().collect();
        set.nodes.extend(new);
    }
    Ok(mesh)
}

/// Whether every patch of a surface has a facet whose sides have different nodes. Facets with a common edge belong to one patch.
pub(super) fn every_patch_opens(mesh: &Mesh, surface: &Surface, is_open: impl Fn(Facet) -> bool) -> bool {
    let mut facets_at: HashMap<[u64; 2], usize> = HashMap::new();
    let mut pairs = Vec::new();
    for (position, facet) in surface.facets.iter().enumerate() {
        // Copies of a node have the same tag.
        let corners =
            TET4_FACES[facet.face.local].map(|corner| mesh.elements.nodes(facet.face.element)[corner]);
        let [a, b, c] = corners.map(|node| mesh.node_tags[node]);
        for [a, b] in [[a, b], [b, c], [c, a]] {
            if let Some(other) = facets_at.insert([a.min(b), a.max(b)], position) {
                pairs.push([other, position]);
            }
        }
    }
    let patches = components(surface.facets.len(), pairs.into_iter());
    let facets = patches.iter().zip(&surface.facets);
    let open: HashSet<_> = facets.filter(|(_, facet)| is_open(**facet)).map(|(patch, _)| patch).collect();
    patches.iter().all(|patch| open.contains(patch))
}

/// For every node the first of those that move together if only the faces that `is_joint` accepts can open, although the mesh may be split elsewhere too.
///
/// Away from these faces, they are all nodes with the same tag. Around a node on such a face, the other faces at which the mesh is split join the copies on their sides. This gives the nodes of a mesh that is
/// split at the joints alone.
pub(super) fn joined_nodes(mesh: &Mesh, is_joint: impl Fn(Face) -> bool) -> Vec<usize> {
    let mut first = HashMap::new();
    let tags = mesh.node_tags.iter().enumerate();
    let mut owners: Vec<usize> = tags.map(|(node, tag)| *first.entry(*tag).or_insert(node)).collect();
    let split = mesh.surfaces.iter().filter(|surface| mesh.is_split(surface));
    let (joints, bonded): (Vec<Facet>, Vec<Facet>) =
        split.flat_map(|surface| &surface.facets).partition(|facet| is_joint(facet.face));
    let at_joints: HashSet<u64> = joints
        .iter()
        .flat_map(|facet| mesh.face_nodes(facet.face))
        .map(|node| mesh.node_tags[node])
        .collect();
    if at_joints.is_empty() {
        return owners;
    }
    let sides = |facet: &Facet| {
        let pairs = mesh.face_nodes(facet.face).zip(mesh.opposite_nodes(*facet).unwrap_or_default());
        pairs.map(|(a, b)| [a, b]).collect::<Vec<_>>()
    };
    let joined = components(mesh.nodes.len(), bonded.iter().flat_map(sides));
    for (node, owner) in owners.iter_mut().enumerate() {
        if at_joints.contains(&mesh.node_tags[node]) {
            *owner = joined[node];
        }
    }
    owners
}

/// Divides the elements at a node into the parts that get a node of their own. The first one keeps the old node.
///
/// Elements belong together if a chain of common faces at the node links them without crossing a split surface. A piece that
/// touches the others only at an edge or at the node gets its own node too: no side of the joint has a better claim to it than the other.
fn parts_at(
    mesh: &Mesh,
    node: usize,
    elements: &[usize],
    cut_faces: &HashSet<(usize, usize)>,
) -> Vec<Vec<usize>> {
    // Elements on the faces at the node, given by positions in `elements`, without the faces that are cut.
    let mut faces: HashMap<[usize; 3], Vec<usize>> = HashMap::new();
    for (position, &element) in elements.iter().enumerate() {
        for (local, corners) in TET4_FACES.iter().enumerate() {
            let is_at_node = mesh.face_nodes(Face { element, local }).any(|other| other == node);
            if is_at_node && !cut_faces.contains(&(element, local)) {
                let mut corners = corners.map(|corner| mesh.elements.nodes(element)[corner]);
                corners.sort_unstable();
                faces.entry(corners).or_default().push(position);
            }
        }
    }
    let pairs = faces.values().filter_map(|sides| <[usize; 2]>::try_from(&sides[..]).ok());
    let mut parts: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (&element, part) in elements.iter().zip(components(elements.len(), pairs)) {
        parts.entry(part).or_default().push(element);
    }
    parts.into_values().collect()
}

/// For each of `count` items the smallest item that is linked to it by `pairs`.
fn components(count: usize, pairs: impl Iterator<Item = [usize; 2]>) -> Vec<usize> {
    let mut smallest: Vec<usize> = (0..count).collect();
    fn root(smallest: &[usize], mut item: usize) -> usize {
        while smallest[item] != item {
            item = smallest[item];
        }
        item
    }
    for pair in pairs {
        let [a, b] = pair.map(|item| root(&smallest, item));
        smallest[a.max(b)] = a.min(b);
    }
    (0..count).map(|item| root(&smallest, item)).collect()
}

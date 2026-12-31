//! Duplicates nodes along internal surfaces, see [`Mesh::split`].

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{Elements, Face, Mesh, MeshError, Surface};
use crate::element::TET4_FACES;

pub(super) fn split(mesh: &Mesh, names: &[&str]) -> Result<Mesh, MeshError> {
    let mut cut_faces = HashSet::new();
    let mut split = mesh.split.clone();
    for &name in names {
        let surface = mesh.surface(name).ok_or_else(|| MeshError::NoSuchSurface(name.into()))?;
        for facet in &surface.facets {
            let opposite = facet.opposite.ok_or_else(|| MeshError::SplitAtBoundary(name.into()))?;
            cut_faces.extend([facet.face, opposite].map(|face| (face.element, face.local)));
        }
        if !split.iter().any(|known| known == name) {
            split.push(name.into());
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
            && !every_patch_opens(&mesh, surface)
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
fn every_patch_opens(mesh: &Mesh, surface: &Surface) -> bool {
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
    let open: HashSet<_> =
        facets.filter(|(_, facet)| mesh.is_open(**facet)).map(|(patch, _)| patch).collect();
    patches.iter().all(|patch| open.contains(patch))
}

/// Divides the elements at a node into the parts that get a node of their own. The first one keeps the old node.
///
/// Elements belong together if a chain of common faces at the node links them without crossing a split surface.
/// Elements that touched only at an edge or at the node before were not separated by the surface: such pieces keep the old node.
fn parts_at(
    mesh: &Mesh,
    node: usize,
    elements: &[usize],
    cut_faces: &HashSet<(usize, usize)>,
) -> Vec<Vec<usize>> {
    // Faces at the node with the elements on them, given by positions in `elements`.
    let mut faces: HashMap<[usize; 3], Vec<(usize, bool)>> = HashMap::new();
    for (position, &element) in elements.iter().enumerate() {
        for (local, corners) in TET4_FACES.iter().enumerate() {
            if mesh.face_nodes(Face { element, local }).any(|other| other == node) {
                let mut corners = corners.map(|corner| mesh.elements.nodes(element)[corner]);
                corners.sort_unstable();
                faces.entry(corners).or_default().push((position, cut_faces.contains(&(element, local))));
            }
        }
    }
    let pairs = |with_cut: bool| {
        let pair = move |sides: &Vec<(usize, bool)>| match sides[..] {
            [(a, is_cut), (b, _)] if with_cut || !is_cut => Some([a, b]),
            _ => None,
        };
        faces.values().filter_map(pair)
    };
    let part_of = components(elements.len(), pairs(false));
    let body_of = components(elements.len(), pairs(true));
    let mut parts: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut kept = Vec::new();
    for (position, &element) in elements.iter().enumerate() {
        // A component is named after its first member, so this is the first part of its body.
        if part_of[position] == body_of[position] {
            kept.push(element);
        } else {
            parts.entry(part_of[position]).or_default().push(element);
        }
    }
    std::iter::once(kept).chain(parts.into_values()).collect()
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

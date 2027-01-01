//! How unknowns next to ties follow slow changes of a field, for multigrid (book chapter "Linear solvers").

use std::collections::{BTreeMap, BTreeSet};

use super::{Tie, Weights, cross, dot, sub};
use crate::element::TET_EDGES;
use crate::integrate::face_array;
use crate::linsolve::Entity;
use crate::mesh::{Elements, Mesh, Pair};

/// Values for [`Structure`](crate::linsolve::Structure) that ties need.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct SlowChanges {
    pub means: BTreeMap<usize, Vec<(usize, f64)>>,
    pub coupled: BTreeSet<usize>,
}

impl SlowChanges {
    /// For nodes that share their values under the numbers `owners`. `ties` has the conditions that are used, and for each of their multipliers whether the values of the vertex follow from the tie.
    pub fn new<'a>(
        mesh: &Mesh,
        owners: &[usize],
        entities: &[Entity],
        ties: impl Iterator<Item = (&'a Tie, &'a Weights, Vec<bool>)>,
    ) -> Self {
        // An earlier tie never depends on a later one.
        let mut below: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
        let mut factors: BTreeMap<usize, [(usize, f64); 2]> = BTreeMap::new();
        let mut opposite = BTreeSet::new();
        for (tie, weights, follows) in ties {
            let corners = corners_below(mesh, &tie.pairs).into_iter();
            let corners: BTreeMap<_, _> = corners.map(|(vertex, c)| (owners[vertex], c)).collect();
            for (multiplier, _) in weights.multipliers.iter().zip(follows).filter(|(_, follows)| *follows) {
                let Some(corners) = corners.get(&multiplier.node) else { continue };
                let mut nodes = Vec::new();
                for (corner, weight) in corners.map(|(corner, weight)| (owners[corner], weight)) {
                    match below.get(&corner) {
                        Some(known) => nodes.extend(known.iter().map(|(node, w)| (*node, weight * w))),
                        None => nodes.push((corner, weight)),
                    }
                }
                below.insert(multiplier.node, nodes);
            }
            let faces = tie.pairs.iter().map(|pair| pair.faces[1]);
            opposite.extend(faces.flat_map(|face| mesh.face_nodes(face)).map(|node| owners[node]));
            // The unknown at the middle is what the ends leave, `u - Σ c u`.
            let unknown = weights.edges.iter().filter(|edge| edge.condition.is_none());
            factors.extend(unknown.map(|edge| (edge.node, edge.ends.map(|(end, c)| (end, 0.5 - c)))));
        }
        let mut changes = Self::default();
        for (middle, entity) in entities.iter().enumerate() {
            let Entity::Middle(ends) = entity else { continue };
            if !ends.iter().any(|end| below.contains_key(end)) {
                continue;
            }
            if factors.contains_key(&middle) {
                changes.coupled.insert(middle);
            }
            let ends = factors.get(&middle).copied().unwrap_or(ends.map(|end| (end, 0.5)));
            let of_end = |(end, factor): (usize, f64)| match below.get(&end) {
                Some(nodes) => nodes.iter().map(|(node, weight)| (*node, factor * weight)).collect(),
                None => vec![(end, factor)],
            };
            changes.means.insert(middle, ends.into_iter().flat_map(of_end).collect());
        }
        // All nodes opposite a dependent face depend on each other through it, strongly if its side is much stiffer. The dependent vertices connect them with the middles of edges that keep an unknown.
        changes.coupled.extend(opposite);
        changes
    }
}

/// Corners and middles of edges of all elements, where `owners` are the numbers under which nodes share their values.
pub(crate) fn corners_and_middles(mesh: &Mesh, owners: &[usize]) -> Vec<Entity> {
    let mut entities = vec![Entity::Node; owners.len()];
    if let Elements::Tet10(elements) = mesh.elements() {
        for nodes in elements {
            for (&middle, ends) in nodes[4..].iter().zip(TET_EDGES) {
                entities[owners[middle]] = Entity::Middle(ends.map(|end| owners[nodes[end]]));
            }
        }
    }
    entities
}

/// For every vertex of the dependent surface that touches the other one, the corners of the face below it and the weights that interpolate linear functions there.
fn corners_below(mesh: &Mesh, pairs: &[Pair]) -> BTreeMap<usize, [(usize, f64); 3]> {
    let mut found: BTreeMap<usize, [(usize, f64); 3]> = BTreeMap::new();
    let smallest = |corners: &[(usize, f64); 3]| corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
    for Pair { faces: [dependent, independent], .. } in pairs {
        let nodes = face_array::<3>(mesh, *independent);
        let [a, b, c] = nodes.map(|node| mesh.nodes[node]);
        let (ab, ac) = (sub(b, a), sub(c, a));
        let normal = cross(ab, ac);
        for vertex in mesh.face_nodes(*dependent).take(3) {
            let from_a = sub(mesh.nodes[vertex], a);
            let size = dot(normal, normal);
            let [s, t] = [dot(cross(from_a, ac), normal) / size, dot(cross(ab, from_a), normal) / size];
            let corners = [(nodes[0], 1.0 - s - t), (nodes[1], s), (nodes[2], t)];
            let known = found.entry(vertex).or_insert(corners);
            // The face that contains the vertex has no negative weight.
            if smallest(&corners) > smallest(known) {
                *known = corners;
            }
        }
    }
    found
}

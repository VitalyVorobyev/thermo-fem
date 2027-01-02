//! Ties between displacements (book chapter "Ties").
//!
//! Every multiplier of a tie gives one condition along each of three directions. A vertex loses the conditions along directions in which supports hold it or
//! the middle of an edge next to it, and its neighbours take them over. Temperatures have the same rule with one value.

use std::collections::{BTreeMap, HashMap};

use super::ElasticError;
use super::bubble::{self, BubbleMap};
use super::joint::Contact;
use super::motion;
use super::support::{HeldNode, PARALLEL, perpendicular};
use crate::constraint::{Change, Condition, Conditions};
use crate::element::{ReferenceElement, Tri3, Tri6};
use crate::integrate::{dot, length};
use crate::linsolve::Entity;
use crate::mesh::{Mesh, Multiplier, Pair, SlowChanges, Tie, TiePoint, Weights};

/// Ties with the directions that are left to them.
pub(super) struct ElasticTies<'a> {
    mesh: &'a Mesh,
    owners: &'a [usize],
    ties: Vec<TiedDirections<'a>>,
}

struct TiedDirections<'a> {
    tie: &'a Tie,
    /// For every vertex of the dependent surface the first of its axes along which its displacement follows from the tie.
    first: Vec<usize>,
    /// Conditions that each vertex takes over: the vertex that lost one, its direction and a factor.
    taken: Vec<Vec<(usize, [f64; 3], f64)>>,
}

/// Condition `Σ w · u = 0` for displacements `u` in global coordinates.
struct VectorCondition {
    /// Dependent node and the number of its axis.
    dependent: (usize, usize),
    /// Direction of this axis.
    along: [f64; 3],
    pivot: f64,
    /// By node, followed by faces with a bubble.
    weights: BTreeMap<usize, [f64; 3]>,
    total: [f64; 3],
}

impl<'a> ElasticTies<'a> {
    /// Finds the directions of each vertex and turns its axes so that those without a condition come first.
    pub fn new(
        mesh: &'a Mesh,
        owners: &'a [usize],
        held: &mut BTreeMap<usize, HeldNode>,
    ) -> Result<Self, ElasticError> {
        let ties = mesh.ties().iter().map(|tie| {
            let Weights { multipliers, edges, .. } = &tie.joined;
            let position = |node: usize| multipliers.binary_search_by_key(&node, |m| m.node).ok();
            // The value at the middle of an edge contains those of its ends.
            let mut directions = vec![Vec::new(); multipliers.len()];
            for edge in edges {
                if let Some(held) = held.get(&edge.node) {
                    for vertex in edge.ends.iter().filter_map(|(end, _)| position(*end)) {
                        directions[vertex].extend_from_slice(held.directions());
                    }
                }
            }
            let mut first = vec![3; multipliers.len()];
            for ((first, multiplier), directions) in first.iter_mut().zip(multipliers).zip(&directions) {
                if multiplier.pivot.is_none() {
                    continue;
                }
                if !directions.is_empty() {
                    held.entry(multiplier.node).or_insert_with(HeldNode::free).turn(directions);
                }
                *first = held.get(&multiplier.node).map_or(0, HeldNode::kept);
            }

            let mut taken = vec![Vec::new(); multipliers.len()];
            for (i, multiplier) in multipliers.iter().enumerate().filter(|(_, m)| m.pivot.is_some()) {
                let Some(axes) = held.get(&multiplier.node).map(|held| held.axes) else { continue };
                for lost in &axes[..first[i]] {
                    let takes = |j: usize| {
                        let axes =
                            held.get(&multipliers[j].node).map_or(&[][..], |held| &held.axes[..first[j]]);
                        multipliers[j].pivot.is_some()
                            && axes.iter().all(|axis| dot(*axis, *lost).abs() <= PARALLEL)
                    };
                    let kept: Vec<_> = (0..multipliers.len()).map(takes).collect();
                    let is_known = |node: usize| {
                        let along = held.get(&node).map_or(&[][..], HeldNode::directions);
                        length(perpendicular(*lost, along)) <= PARALLEL
                    };
                    let alone = tie.joined.alone(&kept);
                    if !tie.joined.controls_contacts(&kept, &alone) {
                        return Err(ElasticError::Tie(tie.too_coarse()));
                    }
                    let heirs = tie.joined.heirs(i, mesh.nodes(), &kept, &alone, is_known);
                    for (j, factor) in heirs.ok_or_else(|| ElasticError::Tie(tie.too_coarse()))? {
                        taken[j].push((i, *lost, factor));
                    }
                }
            }
            Ok(TiedDirections { tie, first, taken })
        });
        let ties = ties.collect::<Result<_, ElasticError>>()?;
        Ok(Self { mesh, owners, ties })
    }

    /// Checks that no part can move without deforming, see [`motion::check_supports`].
    ///
    /// Conditions of edges prevent motions too, but not stiffly: under shear, a chip on a single vertex moved twice as far as it should. So the vertices alone have to hold all parts.
    pub fn check_supports(
        &self,
        held: &BTreeMap<usize, HeldNode>,
        contacts: &[Contact],
    ) -> Result<(), ElasticError> {
        let check = |is_reduced: &dyn Fn(usize) -> bool| {
            let ties = self.of_rigid_parts(held, is_reduced);
            motion::check_supports(self.mesh, self.owners, held, &ties, contacts)
        };
        check(&|_| false)?;
        let has_edges =
            |tied: &TiedDirections<'_>| tied.tie.joined.edges.iter().any(|edge| edge.condition.is_some());
        if !self.ties.iter().any(has_edges) || check(&|_| true).is_ok() {
            return Ok(());
        }
        // Several ties can hold a part together, so they are reduced one after the other until it is loose.
        let is_cause = |&last: &usize| check(&|tie| tie <= last).is_err();
        let cause = (0..self.ties.len()).find(is_cause).unwrap_or(0);
        Err(ElasticError::Tie(self.ties[cause].tie.too_coarse()))
    }

    /// Conditions between the nodes of parts that move as a whole, each as displacements in m along vectors. Bubbles are zero then. Without those of edges for the ties that `is_reduced` accepts.
    fn of_rigid_parts(
        &self,
        held: &BTreeMap<usize, HeldNode>,
        is_reduced: &dyn Fn(usize) -> bool,
    ) -> Vec<Vec<(usize, [f64; 3])>> {
        let all = self.ties.iter().enumerate();
        let all = all.flat_map(|(i, tied)| self.conditions(tied, held, None, !is_reduced(i)));
        let scaled = |VectorCondition { pivot, weights, .. }: VectorCondition| {
            weights.into_iter().map(|(node, w)| (node, w.map(|w| w / pivot))).collect()
        };
        all.map(scaled).collect()
    }

    /// Conditions for the unknowns of the system, which are displacements along the axes of each node.
    pub fn for_unknowns(&self, held: &BTreeMap<usize, HeldNode>, bubbles: &BubbleMap) -> Vec<Conditions> {
        let axes = |entity: usize| held.get(&entity).map_or_else(HeldNode::fixed_axes, |held| held.axes);
        let of_tie = |tied: &TiedDirections<'_>| {
            let to_unknowns = |condition: VectorCondition| {
                let along = |(entity, w): (usize, [f64; 3])| {
                    axes(entity).into_iter().enumerate().map(move |(i, axis)| (3 * entity + i, dot(w, axis)))
                };
                let (vertex, axis) = condition.dependent;
                Condition {
                    dependent: 3 * vertex + axis,
                    pivot: condition.pivot,
                    weights: condition
                        .weights
                        .into_iter()
                        .flat_map(along)
                        .filter(|(_, w)| *w != 0.0)
                        .collect(),
                    total: condition.total,
                }
            };
            let conditions = self.conditions(tied, held, Some(bubbles), true);
            let Weights { multipliers, edges, .. } = &tied.tie.joined;
            let mut changes = Vec::new();
            for edge in edges {
                // Along a direction held, the value itself is given, and no end depends on the tie.
                for i in held.get(&edge.node).map_or(0, HeldNode::count)..3 {
                    let axis = axes(edge.node)[i];
                    let mut others = Vec::new();
                    for (end, coefficient) in edge.ends.into_iter().filter(|(_, c)| *c != 0.0) {
                        let first =
                            multipliers.binary_search_by_key(&end, |m| m.node).map_or(3, |j| tied.first[j]);
                        let of_end = (first..3).map(|a| (3 * end + a, coefficient * dot(axis, axes(end)[a])));
                        others.extend(of_end.filter(|(_, c)| *c != 0.0));
                    }
                    if !others.is_empty() {
                        changes.push(Change { index: 3 * edge.node + i, others });
                    }
                }
            }
            Conditions { conditions: conditions.into_iter().map(to_unknowns).collect(), changes }
        };
        self.ties.iter().map(of_tie).collect()
    }

    /// What the ties change for multigrid. A vertex that is held along some direction keeps unknowns of its own, which then stand for all of them.
    pub fn slow_changes(&self, entities: &[Entity]) -> SlowChanges {
        let follows = |tied: &TiedDirections<'_>| tied.first.iter().map(|&first| first == 0).collect();
        let ties = self.ties.iter().map(|tied| (tied.tie, &tied.tie.joined, follows(tied)));
        SlowChanges::new(self.mesh, self.owners, entities, ties)
    }

    /// Conditions of one tie, by ascending node and axis. Without `with_edges`, those of vertices only.
    fn conditions(
        &self,
        tied: &TiedDirections<'_>,
        held: &BTreeMap<usize, HeldNode>,
        bubbles: Option<&BubbleMap>,
        with_edges: bool,
    ) -> Vec<VectorCondition> {
        let Weights { multipliers, edges, .. } = &tied.tie.joined;
        let on_bubbles = match bubbles {
            Some(bubbles) => self.bubble_weights(tied.tie, bubbles),
            None => vec![BTreeMap::new(); multipliers.len()],
        };
        let mut conditions = BTreeMap::new();
        let on_edge_bubbles = match bubbles {
            Some(bubbles) => self.bubble_weights_of_edges(tied.tie, bubbles),
            None => vec![BTreeMap::new(); edges.len()],
        };
        for (edge, on_bubbles) in edges.iter().zip(&on_edge_bubbles).filter(|_| with_edges) {
            let Some(condition) = &edge.condition else { continue };
            let (axes, count) =
                held.get(&edge.node).map_or((HeldNode::fixed_axes(), 0), |held| (held.axes, held.count()));
            for (axis, &along) in axes.iter().enumerate().skip(count) {
                let all = condition.weights.iter().chain(on_bubbles);
                let weights = all.map(|(&entity, weight)| (entity, along.map(|d| weight * d))).collect();
                let total = along.map(|d| condition.area * d);
                let dependent = (edge.node, axis);
                let condition = VectorCondition { dependent, along, pivot: condition.pivot, weights, total };
                conditions.insert(dependent, condition);
            }
        }
        let mut of_vertices = Vec::new();
        for (i, multiplier) in multipliers.iter().enumerate() {
            let Some(pivot) = multiplier.pivot else { continue };
            let axes = held.get(&multiplier.node).map_or_else(HeldNode::fixed_axes, |held| held.axes);
            for (axis, &along) in axes.iter().enumerate().skip(tied.first[i]) {
                let (mut weights, mut total) = (BTreeMap::new(), [0.0; 3]);
                let own = std::iter::once((i, along, 1.0));
                let taken =
                    tied.taken[i].iter().map(|&(k, lost, factor)| (k, lost, factor * dot(along, lost)));
                for (k, direction, factor) in own.chain(taken).filter(|(.., factor)| *factor != 0.0) {
                    for (&entity, weight) in multipliers[k].weights.iter().chain(&on_bubbles[k]) {
                        let sum = weights.entry(entity).or_insert([0.0; 3]);
                        super::add(sum, direction.map(|d| factor * weight * d));
                    }
                    super::add(&mut total, direction.map(|d| factor * multipliers[k].area * d));
                }
                // Without the unknowns of edges that have their own conditions.
                let before = weights.clone();
                for (node, weight) in before {
                    for (_, edge) in conditions.range((node, 0)..(node, 3)) {
                        let factor = -dot(weight, edge.along) / edge.pivot;
                        for (&other, w) in &edge.weights {
                            super::add(weights.entry(other).or_insert([0.0; 3]), w.map(|w| factor * w));
                        }
                        super::add(&mut total, edge.total.map(|t| factor * t));
                    }
                }
                let dependent = (multiplier.node, axis);
                of_vertices.push(VectorCondition { dependent, along, pivot, weights, total });
            }
        }
        conditions.extend(of_vertices.into_iter().map(|condition| (condition.dependent, condition)));
        conditions.into_values().collect()
    }

    /// `∫ ψ b dA` in m² of the function of every edge with the bubbles `b` of faces, negative on the independent side.
    fn bubble_weights_of_edges(&self, tie: &Tie, bubbles: &BubbleMap) -> Vec<BTreeMap<usize, f64>> {
        let edges = &tie.joined.edges;
        let mut on_face: HashMap<_, Vec<(usize, &[f64; 6])>> = HashMap::new();
        for (i, condition) in
            edges.iter().enumerate().filter_map(|(i, edge)| Some((i, edge.condition.as_ref()?)))
        {
            for (face, factors) in &condition.functions {
                on_face.entry((face.element, face.local)).or_default().push((i, factors));
            }
        }
        let mut weights = vec![BTreeMap::new(); edges.len()];
        for Pair { faces, points } in &tie.pairs {
            let functions = on_face.get(&(faces[0].element, faces[0].local));
            for (side, sign) in [(0, 1.0), (1, -1.0)] {
                let bubble = bubbles.of(faces[side].element).and_then(|all| all[faces[side].local]);
                let Some(bubble) = bubble else { continue };
                for &(i, factors) in functions.into_iter().flatten() {
                    let at = |point: &TiePoint| {
                        let psi: f64 =
                            Tri6::values(point.xi[0]).iter().zip(factors).map(|(n, f)| n * f).sum();
                        bubble::on_face(Tri3::values(point.xi[side])) * psi * point.measure
                    };
                    let integral: f64 = points.iter().map(at).sum();
                    *weights[i].entry(self.owners.len() + bubble).or_default() += sign * integral;
                }
            }
        }
        weights
    }

    /// `∫ μ b dA` in m² of every multiplier with the bubbles `b` of faces, negative on the independent side.
    fn bubble_weights(&self, tie: &Tie, bubbles: &BubbleMap) -> Vec<BTreeMap<usize, f64>> {
        // First for the linear function of each vertex.
        let mut of_vertex: BTreeMap<usize, BTreeMap<usize, f64>> = BTreeMap::new();
        for Pair { faces, points } in &tie.pairs {
            for (side, sign) in [(0, 1.0), (1, -1.0)] {
                let on_face = bubbles.of(faces[side].element).and_then(|all| all[faces[side].local]);
                let Some(bubble) = on_face else { continue };
                for (i, vertex) in self.mesh.face_nodes(faces[0]).take(3).enumerate() {
                    let at = |point: &TiePoint| {
                        bubble::on_face(Tri3::values(point.xi[side]))
                            * Tri3::values(point.xi[0])[i]
                            * point.measure
                    };
                    let integral: f64 = points.iter().map(at).sum();
                    let weights = of_vertex.entry(self.owners[vertex]).or_default();
                    *weights.entry(self.owners.len() + bubble).or_default() += sign * integral;
                }
            }
        }
        let of_multiplier = |multiplier: &Multiplier| {
            let mut weights = BTreeMap::new();
            for (vertex, factor) in &multiplier.functions {
                for (&bubble, integral) in of_vertex.get(vertex).into_iter().flatten() {
                    *weights.entry(bubble).or_default() += factor * integral;
                }
            }
            weights
        };
        tie.joined.multipliers.iter().map(of_multiplier).collect()
    }
}

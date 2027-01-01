//! Conditions of a tie as weights of nodes, and the unknowns that they eliminate (book chapter "Ties").

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::{Face, Mesh, Pair, TiedFace, add, cross, dot, length, scaled, sub, tangents};
use crate::element::{ReferenceElement, Tri3};
use crate::integrate::face_array;

/// Share of a face below which its common part with the other side is ignored, because rounding errors in biorthogonal functions grow as it shrinks.
const MIN_SHARE: f64 = 1e-6;
/// Share of the faces on both sides below which a contact does not count beside a larger one. Coordinates of parts side by side can overlap by rounding. A real contact covers all of its own faces, however small it is.
const MIN_CONTACT: f64 = 1e-3;
/// Smallest pivot of a multiplier relative to its value on faces that are covered entirely.
const MIN_PIVOT: f64 = 0.3;
/// Weight of a node relative to the area of the faces at a vertex that can only be rounding. A larger limit would ignore weights that matter.
const UNUSED: f64 = 1e-9;
/// Share of a face from which it counts as covered entirely. On curved faces, both areas differ a little.
const WHOLE: f64 = 0.99;
/// Largest coefficient of a mid-edge function in a vertex function. It is 1/12 on flat faces that are covered entirely.
const MAX_COEFFICIENT: f64 = 0.35;
/// Smallest share of a face that has to be covered for conditions at its edges, because the functions `ψ` grow as the common part shrinks.
const MIN_EDGE_SHARE: f64 = 0.5;
/// Largest number of rings of neighbours around a vertex that take over its multiplier.
const MAX_RINGS: usize = 6;
/// Vertices that move less than this, relative to the longest edge there, stay where they are.
const ROUNDING: f64 = 1e-12;

/// Condition `∫ μ (u_d - u_i) dA = 0` with the multiplier `μ` of a dependent vertex.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Multiplier {
    /// The vertex.
    pub node: usize,
    /// `∫ μ N dA` in m² by node, negative on the independent side.
    pub weights: BTreeMap<usize, f64>,
    /// `∫ μ dA` in m².
    pub area: f64,
    /// Functions of vertices that `μ` consists of, and their factors. More than one if the vertex has taken over multipliers of others.
    pub functions: BTreeMap<usize, f64>,
    /// `∫ μ φ dA` with the function `φ` of this vertex after the change of unknowns at mid-edge nodes. None if the vertex has no multiplier.
    pub pivot: Option<f64>,
    /// Separate patches of the other surface that the faces around the vertex touch.
    contacts: BTreeSet<usize>,
    /// Mean normal of the surface at the vertex.
    normal: [f64; 3],
}

impl Multiplier {
    fn add(&mut self, factor: f64, other: &Self) {
        for (&node, weight) in &other.weights {
            *self.weights.entry(node).or_default() += factor * weight;
        }
        self.area += factor * other.area;
        for (&vertex, share) in &other.functions {
            *self.functions.entry(vertex).or_default() += factor * share;
        }
    }
}

/// Mid-edge node of the dependent surface, whose unknown is `x = u - Σ c u` with the values at both ends.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Edge {
    pub node: usize,
    /// Ends and their coefficients `c`, which are zero for vertices without a multiplier.
    pub ends: [(usize, f64); 2],
    /// Gives `x` from the other side. None if no face at the edge is covered by at least [`MIN_EDGE_SHARE`], or the value is known. Then `x` stays an unknown.
    pub condition: Option<EdgeCondition>,
}

/// Condition `∫ ψ (u_d - u_i) dA = 0` with a function `ψ` that is orthogonal to the functions of all vertices and of other edges.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EdgeCondition {
    /// `∫ ψ N dA` in m² by node, negative on the independent side.
    pub weights: BTreeMap<usize, f64>,
    /// `∫ ψ φ_e dA` with the function `φ_e` of the edge.
    pub pivot: f64,
    /// `∫ ψ dA` in m².
    pub area: f64,
    /// Faces on which `ψ` is not zero, with its factors of their six shape functions.
    pub functions: Vec<(Face, [f64; 6])>,
}

/// Conditions of a tie with everything that depends on the numbers of the nodes.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Weights {
    /// For every vertex of the dependent surface, by ascending node.
    pub multipliers: Vec<Multiplier>,
    /// By ascending node. Empty for linear elements.
    pub edges: Vec<Edge>,
    /// Vertices of the dependent surface that share a face with a common part, for each of `multipliers` and by their positions there.
    neighbours: Vec<Vec<usize>>,
    /// Area in m² of the faces at each of these vertices that the other side touches.
    touched: Vec<f64>,
}

impl Weights {
    /// Conditions for the common parts `pairs` of the faces `dependent` with others. Vertices whose surroundings are not covered well enough have no pivot,
    /// and [`spread`](Self::spread) gives their multipliers to others.
    pub(super) fn new<S: ReferenceElement<2, N>, const N: usize>(
        mesh: &Mesh,
        dependent: &[TiedFace<N>],
        pairs: &[Pair],
    ) -> Self {
        let vertices: BTreeSet<usize> = dependent.iter().flat_map(|face| &face.nodes[..3]).copied().collect();
        let vertices: Vec<_> = vertices.into_iter().collect();
        let position = |node: usize| vertices.partition_point(|&vertex| vertex < node);
        let mut multipliers: Vec<_> = vertices
            .iter()
            .map(|&node| Multiplier {
                node,
                weights: BTreeMap::new(),
                area: 0.0,
                functions: BTreeMap::from([(node, 1.0)]),
                pivot: None,
                contacts: BTreeSet::new(),
                normal: [0.0; 3],
            })
            .collect();
        let mut neighbours = vec![BTreeSet::new(); vertices.len()];
        // Areas at a vertex: of all faces, of those that the other side touches, and of the parts that it covers.
        let mut areas = vec![0.0; vertices.len()];
        let mut touched_areas = vec![0.0; vertices.len()];
        let mut covered_areas = vec![0.0; vertices.len()];
        for face in dependent {
            let corners = [0, 1, 2].map(|corner| position(face.nodes[corner]));
            for corner in corners {
                multipliers[corner].normal = add(multipliers[corner].normal, face.area, face.normal);
                areas[corner] += face.area;
            }
        }
        for multiplier in &mut multipliers {
            multiplier.normal =
                scaled(1.0 / length(multiplier.normal).max(f64::MIN_POSITIVE), multiplier.normal);
        }

        let mut pairs_of: HashMap<_, Vec<&Pair>> = HashMap::new();
        for pair in pairs {
            pairs_of.entry((pair.faces[0].element, pair.faces[0].local)).or_default().push(pair);
        }
        let patches = patches(mesh, pairs);
        let mut pivots = vec![0.0; vertices.len()];
        // `∫ N_k N dA` of each covered face with its own shape functions and those of the faces opposite.
        let mut quadratic = Vec::new();
        for face in dependent {
            let Some(pairs) = pairs_of.get(&(face.face.element, face.face.local)) else { continue };
            // `∫ λ_i N dA` of the dependent nodes and of each independent face, and `∫ λ_i λ_j dA`.
            let mut own = [[0.0; N]; 3];
            let mut mass = [[0.0; 3]; 3];
            let mut others = Vec::new();
            let (mut shapes, mut opposite) = ([[0.0; N]; N], Vec::new());
            for Pair { faces: [_, other], points } in pairs.iter().copied() {
                let mut sums = [[0.0; N]; 3];
                let mut products = [[0.0; N]; N];
                for point in points {
                    let [xi, other_xi] = point.xi;
                    let (linear, shape, other) = (Tri3::values(xi), S::values(xi), S::values(other_xi));
                    for i in 0..3 {
                        let weight = linear[i] * point.measure;
                        (0..N).for_each(|n| own[i][n] += weight * shape[n]);
                        (0..N).for_each(|n| sums[i][n] += weight * other[n]);
                        (0..3).for_each(|j| mass[i][j] += weight * linear[j]);
                    }
                    for k in 0..if N > 3 { N } else { 0 } {
                        let weight = shape[k] * point.measure;
                        (0..N).for_each(|n| shapes[k][n] += weight * shape[n]);
                        (0..N).for_each(|n| products[k][n] += weight * other[n]);
                    }
                }
                others.push((face_array::<N>(mesh, *other), sums));
                opposite.push((face_array::<N>(mesh, *other), products));
            }
            if N > 3 {
                quadratic.push((face, shapes, opposite));
            }
            let shares: [f64; 3] = mass.map(|row| row.iter().sum());
            let covered: f64 = shares.iter().sum();
            if covered < MIN_SHARE * face.area {
                continue;
            }
            let corners = [0, 1, 2].map(|corner| position(face.nodes[corner]));
            // Common area with each contact, and the area of its faces here.
            let mut touched: BTreeMap<usize, [f64; 2]> = BTreeMap::new();
            for pair in pairs {
                let mut nodes = mesh.face_nodes(pair.faces[1]).take(3).map(|node| (node, mesh.nodes[node]));
                let (Some((node, a)), Some((_, b)), Some((_, c))) =
                    (nodes.next(), nodes.next(), nodes.next())
                else {
                    continue;
                };
                let Some(&patch) = patches.get(&node) else { continue };
                let [common, whole] = touched.entry(patch).or_default();
                *common += pair.points.iter().map(|point| point.measure).sum::<f64>();
                *whole += 0.5 * length(cross(sub(b, a), sub(c, a)));
            }
            let largest = touched.values().map(|[common, _]| *common).fold(0.0, f64::max);
            touched.retain(|_, [common, whole]| *common >= largest.min(MIN_CONTACT * whole.min(face.area)));
            let touched: Vec<_> = touched.into_keys().collect();
            for i in 0..3 {
                touched_areas[corners[i]] += face.area;
                covered_areas[corners[i]] += covered;
                neighbours[corners[i]].extend([corners[(i + 1) % 3], corners[(i + 2) % 3]]);
                multipliers[corners[i]].contacts.extend(&touched);
            }
            // Linear elements have functions that are biorthogonal to the shape functions on each face. Quadratic ones
            // use continuous linear functions (book chapter "Ties").
            let combination = if N == 3 {
                let Some(inverse) = inverse(mass) else { continue };
                std::array::from_fn(|i| inverse[i].map(|entry| shares[i] * entry))
            } else {
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            };
            for (i, factors) in combination.iter().enumerate() {
                let vertex = position(face.nodes[i]);
                let multiplier = &mut multipliers[vertex];
                let mut include = |nodes: &[usize; N], sums: &[[f64; N]; 3], sign: f64| {
                    for (n, &node) in nodes.iter().enumerate() {
                        let weight: f64 = (0..3).map(|j| factors[j] * sums[j][n]).sum();
                        *multiplier.weights.entry(node).or_default() += sign * weight;
                    }
                };
                include(&face.nodes, &own, 1.0);
                others.iter().for_each(|(nodes, sums)| include(nodes, sums, -1.0));
                multiplier.area += (0..3).map(|j| factors[j] * shares[j]).sum::<f64>();
                pivots[vertex] += shares[i];
            }
        }

        let mut edges: BTreeMap<usize, Edge> = BTreeMap::new();
        if N > 3 {
            for face in dependent {
                for (i, ends) in [[0, 1], [1, 2], [0, 2]].into_iter().enumerate() {
                    let node = face.nodes[3 + i];
                    let ends = ends.map(|end| (face.nodes[end], 0.0));
                    edges.entry(node).or_insert(Edge { node, ends, condition: None });
                }
            }
        }
        let mut edges_at = vec![Vec::new(); vertices.len()];
        for edge in edges.values() {
            let [a, b] = edge.ends.map(|(end, _)| position(end));
            edges_at[a].push((edge.node, b));
            edges_at[b].push((edge.node, a));
        }
        for i in 0..vertices.len() {
            // Exact pivots for flat faces that are covered entirely. If the contact ends at edges of faces, as between meshes that match, those beside it do not matter.
            let is_whole = covered_areas[i] >= WHOLE * touched_areas[i];
            let entire = if is_whole { touched_areas[i] } else { areas[i] } / if N == 3 { 3.0 } else { 18.0 };
            let (pivot, coefficients) = if N == 3 {
                (pivots[i], Vec::new())
            } else {
                // Edges that lead out of the contact have no weights except for rounding, and would make the system singular.
                let is_used = |&(node, _): &(usize, usize)| {
                    let weight = multipliers[i].weights.get(&node).copied().unwrap_or(0.0);
                    weight.abs() > UNUSED * touched_areas[i]
                };
                edges_at[i].retain(is_used);
                match vertex_function(i, &multipliers, &edges_at[i]) {
                    Some(found) => found,
                    None => continue,
                }
            };
            if pivot <= MIN_PIVOT * entire
                || coefficients.iter().any(|c| c.is_nan() || c.abs() > MAX_COEFFICIENT)
            {
                continue;
            }
            multipliers[i].pivot = Some(pivot);
            for ((node, _), coefficient) in edges_at[i].iter().zip(coefficients) {
                let ends = edges.get_mut(node).into_iter().flat_map(|edge| &mut edge.ends);
                ends.filter(|(end, _)| *end == vertices[i]).for_each(|(_, slot)| *slot = coefficient);
            }
        }
        add_edge_conditions(&mut edges, &quadratic);
        let neighbours = neighbours.into_iter().map(|near| near.into_iter().collect()).collect();
        Self { multipliers, edges: edges.into_values().collect(), neighbours, touched: touched_areas }
    }

    /// The same conditions with the multipliers of vertices without a pivot spread over their neighbours. None if there are no others near, such as where
    /// a separate common part is smaller than the faces.
    pub(super) fn spread(&self, nodes: &[[f64; 3]]) -> Option<Self> {
        let kept: Vec<_> = self.multipliers.iter().map(|multiplier| multiplier.pivot.is_some()).collect();
        let lost = |i: usize| !kept[i] && !self.multipliers[i].weights.is_empty();
        self.given_to_others(lost, nodes, &kept, |_| false)
    }

    /// Adds the multipliers of the vertices that are `lost` to those that are `kept`.
    fn given_to_others(
        &self,
        lost: impl Fn(usize) -> bool,
        nodes: &[[f64; 3]],
        kept: &[bool],
        is_known: impl Fn(usize) -> bool,
    ) -> Option<Self> {
        let alone = self.alone(kept);
        let mut result = self.clone();
        if !self.controls_contacts(kept, &alone) {
            return None;
        }
        for (i, multiplier) in self.multipliers.iter().enumerate().filter(|(i, _)| lost(*i)) {
            for (other, factor) in self.heirs(i, nodes, kept, &alone, &is_known)? {
                result.multipliers[other].add(factor, multiplier);
            }
        }
        Some(result)
    }

    /// Contacts to which at least one of the vertices that are `kept` belongs alone.
    pub(crate) fn alone(&self, kept: &[bool]) -> BTreeSet<usize> {
        let kept = self.multipliers.iter().zip(kept).filter(|(_, kept)| **kept);
        kept.filter(|(vertex, _)| vertex.contacts.len() == 1)
            .flat_map(|(v, _)| &v.contacts)
            .copied()
            .collect()
    }

    /// Whether each contact of the vertices that are `kept` is one of those in [`alone`](Self::alone). A vertex that serves several contacts only controls their mean, so each of them needs one of its own.
    pub(crate) fn controls_contacts(&self, kept: &[bool], alone: &BTreeSet<usize>) -> bool {
        let mut serving = self.multipliers.iter().zip(kept).filter(|(_, kept)| **kept);
        serving.all(|(vertex, _)| vertex.contacts.is_subset(alone))
    }

    /// Largest number of nodes that the value at one vertex depends on, with those that the conditions of edges around it add.
    pub(super) fn most_coupled(&self) -> usize {
        let of_edge: HashMap<_, _> = self
            .edges
            .iter()
            .filter_map(|edge| Some((edge.node, &edge.condition.as_ref()?.weights)))
            .collect();
        let count = |multiplier: &Multiplier| {
            let nodes = multiplier.weights.keys();
            let added = nodes.clone().filter_map(|node| of_edge.get(node)).flat_map(|weights| weights.keys());
            nodes.chain(added).collect::<HashSet<_>>().len()
        };
        self.multipliers.iter().map(count).max().unwrap_or(0)
    }

    /// Vertices that are `kept` and take over the multiplier of vertex `i`, with their factors. None if there are none near, or a contact of this vertex is not
    /// in `alone`. If `is_known` accepts all nodes of the condition, nothing is left to determine there, and nobody has to take it over.
    pub(crate) fn heirs(
        &self,
        i: usize,
        nodes: &[[f64; 3]],
        kept: &[bool],
        alone: &BTreeSet<usize>,
        is_known: impl Fn(usize) -> bool,
    ) -> Option<Vec<(usize, f64)>> {
        // Farther from the next one, an extrapolation would be a guess.
        const FIRST_RING: usize = 3;
        let vertex = &self.multipliers[i];
        if vertex.weights.keys().all(|&node| is_known(node)) {
            // Then the other values do not depend on it, only how the heat or force is counted.
            return Some(self.extrapolation(i, nodes, kept, MAX_RINGS).unwrap_or_default());
        }
        self.extrapolation(i, nodes, kept, FIRST_RING).filter(|_| vertex.contacts.is_subset(alone))
    }

    /// Multipliers that are left if those of the vertices that `is_fixed` accepts are spread over their neighbours. Without others near, a condition
    /// is left out if `is_known` accepts all its nodes, because nothing is left to determine there. None if it does not.
    pub(crate) fn without(
        &self,
        nodes: &[[f64; 3]],
        is_fixed: impl Fn(usize) -> bool,
        is_known: impl Fn(usize) -> bool,
    ) -> Option<Self> {
        let mut kept: Vec<_> = self.multipliers.iter().map(|m| m.pivot.is_some()).collect();
        let position: HashMap<_, _> = self.multipliers.iter().enumerate().map(|(i, m)| (m.node, i)).collect();
        for (kept, multiplier) in kept.iter_mut().zip(&self.multipliers) {
            *kept &= !is_fixed(multiplier.node);
        }
        // The value of a mid-edge node contains those of the ends.
        for edge in self.edges.iter().filter(|edge| is_fixed(edge.node)) {
            edge.ends.iter().filter_map(|(end, _)| position.get(end)).for_each(|&end| kept[end] = false);
        }
        // A vertex that has lost its multiplier before has been spread already.
        let lost = |i: usize| !kept[i] && self.multipliers[i].pivot.is_some();
        let mut result = self.given_to_others(lost, nodes, &kept, is_known)?;
        for (multiplier, kept) in result.multipliers.iter_mut().zip(&kept) {
            multiplier.pivot = multiplier.pivot.filter(|_| *kept);
        }
        for (end, coefficient) in result.edges.iter_mut().flat_map(|edge| &mut edge.ends) {
            if !position.get(end).is_some_and(|&end| kept[end]) {
                *coefficient = 0.0;
            }
        }
        result.edges.iter_mut().filter(|edge| is_fixed(edge.node)).for_each(|edge| edge.condition = None);
        Some(result)
    }

    /// Takes the conditions from edges at vertices that `is_prescribed` accepts, if it accepts no node opposite. Their own unknown then absorbs the step between both sides. With the conditions, a jump of a prescribed temperature
    /// made the next nodes overshoot by up to twice the jump.
    pub(crate) fn release_edges(&mut self, is_prescribed: impl Fn(usize) -> bool) {
        let own: HashSet<_> =
            self.multipliers.iter().map(|m| m.node).chain(self.edges.iter().map(|e| e.node)).collect();
        let is_step = |vertex: &&Multiplier| {
            let mut opposite = vertex.weights.keys().filter(|node| !own.contains(node));
            is_prescribed(vertex.node) && !opposite.any(|&node| is_prescribed(node))
        };
        let steps: HashSet<_> = self.multipliers.iter().filter(is_step).map(|vertex| vertex.node).collect();
        for edge in self.edges.iter_mut().filter(|edge| edge.ends.iter().any(|(end, _)| steps.contains(end)))
        {
            edge.condition = None;
        }
    }

    /// Weights of vertices near vertex `i` that give the value of every linear function at `i`. In a single row of vertices, they give it
    /// for constants and along the row. None if none of the vertices that are `kept` is within `first` rings. Only common parts of the surfaces connect vertices, because the flux
    /// through one contact says nothing about another.
    fn extrapolation(
        &self,
        i: usize,
        nodes: &[[f64; 3]],
        kept: &[bool],
        first: usize,
    ) -> Option<Vec<(usize, f64)>> {
        // Rings of neighbours until they determine a linear function well. The last ones have to do even if they amplify errors.
        const WELL_SPREAD: f64 = 0.05;
        const SPREAD: f64 = 1e-3;
        let origin = nodes[self.multipliers[i].node];
        let axes = tangents(self.multipliers[i].normal);
        let (mut reached, mut ring) = (BTreeSet::from([i]), vec![i]);
        let mut near = Vec::new();
        let mut at = Vec::new();
        for distance in 1..=MAX_RINGS {
            let next: BTreeSet<_> = ring.iter().flat_map(|&v| &self.neighbours[v]).copied().collect();
            ring = next.into_iter().filter(|&v| reached.insert(v)).collect();
            let is_same = |v: usize| !self.multipliers[v].contacts.is_disjoint(&self.multipliers[i].contacts);
            near.extend(ring.iter().copied().filter(|&v| kept[v] && is_same(v)));
            if near.is_empty() && distance >= first {
                return None;
            }
            let place = |&v: &usize| sub(nodes[self.multipliers[v].node], origin);
            at = near.iter().map(place).map(|x| axes.map(|axis| dot(x, axis))).collect();
            if let (weights, true) = linear_weights(&at, WELL_SPREAD) {
                return Some(near.into_iter().zip(weights).collect());
            }
        }
        let (weights, _) = linear_weights(&at, SPREAD);
        (!near.is_empty()).then(|| near.into_iter().zip(weights).collect())
    }
}

/// Integrals of a dependent face: with its own shape functions, and with those of each face opposite.
type Integrals<'a, const N: usize> = (&'a TiedFace<N>, [[f64; N]; N], Vec<([usize; N], [[f64; N]; N])>);

/// Gives every edge at a face that is covered a condition (book chapter "Ties").
///
/// On each face, `ψ = θ_e - Σ c θ_i` with the functions `θ` that are biorthogonal to the shape functions, `∫ θ_k N_n dA = δ_kn`. So `∫ ψ u_d dA` is the unknown `x` of the edge alone.
fn add_edge_conditions<const N: usize>(edges: &mut BTreeMap<usize, Edge>, integrals: &[Integrals<'_, N>]) {
    for (face, shapes, opposite) in integrals {
        // The shape functions add up to one.
        if shapes.iter().flatten().sum::<f64>() < MIN_EDGE_SHARE * face.area {
            continue;
        }
        for e in 3..N {
            let Some(edge) = edges.get_mut(&face.nodes[e]) else { continue };
            let mut target = [0.0; N];
            target[e] = 1.0;
            for (end, coefficient) in edge.ends {
                face.nodes.iter().position(|&n| n == end).into_iter().for_each(|i| target[i] = -coefficient);
            }
            let mut system: Vec<Vec<f64>> = shapes
                .iter()
                .zip(target)
                .map(|(row, target)| row.iter().copied().chain([target]).collect())
                .collect();
            let Some(psi) = solve(&mut system) else { continue };
            // Any factors of the faces would do. Their size makes the function continuous in the mean.
            let size = face.area / 3.0;
            let condition = edge.condition.get_or_insert_with(|| EdgeCondition {
                weights: BTreeMap::new(),
                pivot: 0.0,
                area: 0.0,
                functions: Vec::new(),
            });
            condition.pivot += size;
            for (&n, target) in face.nodes.iter().zip(target).filter(|(_, target)| *target != 0.0) {
                *condition.weights.entry(n).or_default() += size * target;
            }
            for (nodes, products) in opposite {
                for (n, &other) in nodes.iter().enumerate() {
                    let integral: f64 = psi.iter().zip(products).map(|(psi, row)| psi * row[n]).sum();
                    *condition.weights.entry(other).or_default() -= size * integral;
                }
            }
            condition.area += size * target.iter().sum::<f64>();
            condition.functions.push((face.face, std::array::from_fn(|k| size * psi[k])));
        }
    }
}

/// Number of the connected patch of the independent surface for each node of its faces that take part.
fn patches(mesh: &Mesh, pairs: &[Pair]) -> HashMap<usize, usize> {
    fn first(of: &mut HashMap<usize, usize>, node: usize) -> usize {
        let mut at = node;
        while let Some(&next) = of.get(&at).filter(|&&next| next != at) {
            at = next;
        }
        // Short ways for the next search.
        of.insert(node, at);
        at
    }
    let mut of = HashMap::new();
    for pair in pairs {
        let mut nodes = mesh.face_nodes(pair.faces[1]);
        let Some(one) = nodes.next() else { continue };
        for other in nodes {
            let [a, b] = [one, other].map(|node| first(&mut of, node));
            of.insert(a.max(b), a.min(b));
        }
    }
    let nodes: Vec<_> = of.keys().copied().collect();
    nodes.into_iter().map(|node| (node, first(&mut of, node))).collect()
}

/// Moves the dependent surface so that the coordinates satisfy the conditions of the tie. Then a rotation satisfies them too. Nodes that `is_fixed` accepts
/// stay where they are, and so do all if the surfaces fit within rounding. `before` has the conditions before any were spread.
pub(super) fn close_gaps(
    nodes: &mut [[f64; 3]],
    before: &Weights,
    tie: &Weights,
    is_fixed: impl Fn(usize) -> bool,
) {
    const ITERATIONS: usize = 100;
    const ACCURACY: f64 = 1e-14;
    /// Weight of the differences along edges.
    const SMOOTHING: f64 = 0.01;
    let vertices = &tie.multipliers;
    let position = |node: usize| vertices.binary_search_by_key(&node, |multiplier| multiplier.node).ok();
    let given: Vec<_> = vertices.iter().map(|vertex| nodes[vertex.node]).collect();
    let is_rounding = |(i, &shift): (usize, &[f64; 3])| {
        let edges = tie.neighbours[i].iter().map(|&j| length(sub(given[j], given[i])));
        length(shift) <= ROUNDING * edges.fold(0.0, f64::max)
    };
    // `∫ μ (x_d - x_i) dA`.
    let sum = |nodes: &[[f64; 3]], weights: &BTreeMap<usize, f64>| {
        weights.iter().fold([0.0; 3], |sum, (&node, &weight)| add(sum, weight, nodes[node]))
    };
    let gap = |nodes: &[[f64; 3]], multiplier: &Multiplier| sum(nodes, &multiplier.weights);
    let rest = |nodes: &[[f64; 3]], vertex: &Multiplier| {
        vertex.pivot.map_or([0.0; 3], |pivot| scaled(-1.0 / pivot, gap(nodes, vertex)))
    };
    let rest_of_edge = |nodes: &[[f64; 3]], edge: &Edge| {
        edge.condition.as_ref().map_or([0.0; 3], |c| scaled(-1.0 / c.pivot, sum(nodes, &c.weights)))
    };
    let shift_all = |nodes: &mut [[f64; 3]], shifts: &[[f64; 3]], along_edge: &dyn Fn(f64) -> f64| {
        for (vertex, &shift) in vertices.iter().zip(shifts) {
            nodes[vertex.node] = add(nodes[vertex.node], 1.0, shift);
        }
        for edge in tie.edges.iter().filter(|edge| !is_fixed(edge.node)) {
            for (end, coefficient) in edge.ends {
                let shift = position(end).map_or([0.0; 3], |i| shifts[i]);
                nodes[edge.node] = add(nodes[edge.node], along_edge(coefficient), shift);
            }
        }
    };

    // First the surface moves by a field `s` that is linear on each face, so that it stays smooth: `∫ λ_i s dA` should cancel the gap. Where the other side hardly covers the faces at a vertex, the gap says
    // little about its `s`, which could become very large. So a small share of the squares of the differences along edges is added to the integral of the squared gap, and such a vertex follows its neighbours. A uniform gap has no such differences and closes
    // exactly. With the functions `λ` that are not spread, this matrix is symmetric and positive definite. Divided by its row sums without signs, it has a small condition number, so conjugate gradients take few steps.
    let free: Vec<_> = before.multipliers.iter().map(|v| v.area > 0.0 && !is_fixed(v.node)).collect();
    let links: Vec<Vec<_>> = (0..vertices.len())
        .map(|i| {
            let near = before.neighbours[i].iter().filter(|&&j| free[i] && free[j]);
            let link = |&j: &usize| (j, SMOOTHING * before.touched[i].max(before.touched[j]));
            near.map(link).collect()
        })
        .collect();
    let sizes = before.multipliers.iter().zip(&links);
    let sizes: Vec<_> =
        sizes.map(|(v, links)| v.area + links.iter().map(|(_, w)| 2.0 * w).sum::<f64>()).collect();
    let mean = |values: &[[f64; 3]]| -> Vec<[f64; 3]> {
        let all = sizes.iter().zip(values).zip(&free);
        all.map(|((size, x), free)| if *free { scaled(1.0 / size, *x) } else { [0.0; 3] }).collect()
    };
    let product = |a: &[[f64; 3]], b: &[[f64; 3]]| {
        a.iter().zip(b).zip(&free).filter(|(_, free)| **free).map(|((a, b), _)| dot(*a, *b)).sum::<f64>()
    };
    let none = vec![[0.0; 3]; nodes.len()];
    let gaps = before.multipliers.iter().map(|vertex| scaled(-1.0, gap(nodes, vertex)));
    let mut residual: Vec<_> = gaps.collect();
    let mut direction = mean(&residual);
    let gaps = before
        .multipliers
        .iter()
        .map(|v| if v.area > 0.0 { scaled(1.0 / v.area, gap(nodes, v)) } else { [0.0; 3] });
    let gaps: Vec<_> = gaps.zip(&free).map(|(gap, free)| if *free { gap } else { [0.0; 3] }).collect();
    if gaps.iter().enumerate().all(is_rounding)
        && tie.multipliers.iter().enumerate().all(|(i, v)| is_rounding((i, &rest(nodes, v))))
        // Edges can bow in turn to both sides, which no function of a vertex notices.
        && tie.edges.iter().all(|edge| {
            let [a, b] = edge.ends.map(|(end, _)| nodes[end]);
            length(rest_of_edge(nodes, edge)) <= ROUNDING * length(sub(b, a))
        })
    {
        return;
    }
    let mut shifts = vec![[0.0; 3]; vertices.len()];
    let mut size = product(&residual, &direction);
    let smallest = ACCURACY * ACCURACY * size;
    for _ in 0..ITERATIONS {
        if size <= smallest || size == 0.0 {
            break;
        }
        let mut moves = none.clone();
        shift_all(&mut moves, &direction, &|_| 0.5);
        let images = before.multipliers.iter().zip(&links).enumerate().map(|(i, (vertex, links))| {
            let differences = links.iter().map(|&(j, weight)| (weight, sub(direction[i], direction[j])));
            differences.fold(gap(&moves, vertex), |sum, (weight, d)| add(sum, weight, d))
        });
        let images: Vec<_> = images.collect();
        let step = size / product(&direction, &images);
        for i in 0..vertices.len() {
            shifts[i] = add(shifts[i], step, direction[i]);
            residual[i] = add(residual[i], -step, images[i]);
        }
        let means = mean(&residual);
        let next = product(&residual, &means);
        for (direction, mean) in direction.iter_mut().zip(means) {
            *direction = add(mean, next / size, *direction);
        }
        size = next;
    }
    shift_all(nodes, &shifts, &|_| 0.5);
    // Then the unknowns of the tie take up the rest exactly, first those of edges, which do not depend on the vertices.
    for edge in &tie.edges {
        nodes[edge.node] = add(nodes[edge.node], 1.0, rest_of_edge(nodes, edge));
    }
    let shifts: Vec<_> = vertices.iter().map(|vertex| rest(nodes, vertex)).collect();
    shift_all(nodes, &shifts, &|coefficient| coefficient);
}

/// Function `φ_i + Σ c_e φ_e` of vertex `i` with the functions of the mid-edge nodes `edges` around it, which is orthogonal to the multipliers of all other
/// vertices: its integral with its own multiplier and the coefficients `c_e`.
fn vertex_function(
    i: usize,
    multipliers: &[Multiplier],
    edges: &[(usize, usize)],
) -> Option<(f64, Vec<f64>)> {
    let weight = |vertex: usize, node: usize| multipliers[vertex].weights.get(&node).copied().unwrap_or(0.0);
    let node = multipliers[i].node;
    let mut matrix: Vec<Vec<f64>> = edges
        .iter()
        .map(|&(_, other)| {
            let row = edges.iter().map(|&(edge, _)| weight(other, edge));
            row.chain([-weight(other, node)]).collect()
        })
        .collect();
    let coefficients = solve(&mut matrix)?;
    let along_edges = edges.iter().zip(&coefficients).map(|(&(edge, _), c)| c * weight(i, edge));
    Some((weight(i, node) + along_edges.sum::<f64>(), coefficients))
}

/// Solution of a small system whose right-hand side is the last column, by Gaussian elimination. None if it is singular.
pub(super) fn solve(matrix: &mut [Vec<f64>]) -> Option<Vec<f64>> {
    let size = matrix.len();
    let largest = matrix.iter().flatten().fold(0.0_f64, |largest, entry| largest.max(entry.abs()));
    for column in 0..size {
        let pivot = (column..size).max_by(|&a, &b| {
            let [a, b] = [a, b].map(|row| matrix[row][column].abs());
            a.total_cmp(&b)
        })?;
        let size = matrix[pivot][column].abs();
        if size.is_nan() || size <= 1e-10 * largest {
            return None;
        }
        matrix.swap(column, pivot);
        let (above, below) = matrix.split_at_mut(column + 1);
        let pivot_row = &above[column];
        for row in below {
            let factor = row[column] / pivot_row[column];
            row.iter_mut().zip(pivot_row).skip(column).for_each(|(entry, pivot)| *entry -= factor * pivot);
        }
    }
    let mut solution = vec![0.0; size];
    for row in (0..size).rev() {
        let known: f64 = (row + 1..size).map(|k| matrix[row][k] * solution[k]).sum();
        solution[row] = (matrix[row][size] - known) / matrix[row][row];
    }
    Some(solution)
}

/// Weights `w` of points in a plane with `Σ w f(x) = f(0)` for linear functions, the smallest ones, and whether they are exact for all of
/// these functions. If the points lie almost on a line, they are exact for constants and along the line: if the sum of the squares of the distances from it
/// is less than `min_spread` times the square of the largest distance from the origin. Far points that are close together amplify errors.
pub(super) fn linear_weights(points: &[[f64; 2]], min_spread: f64) -> (Vec<f64>, bool) {
    let count = points.len() as f64;
    let mean: [f64; 2] = std::array::from_fn(|k| points.iter().map(|x| x[k]).sum::<f64>() / count);
    let from_mean = |x: &[f64; 2]| [x[0] - mean[0], x[1] - mean[1]];
    let moment = |j: usize, k: usize| points.iter().map(from_mean).map(|x| x[j] * x[k]).sum::<f64>();
    let [xx, xy, yy] = [moment(0, 0), moment(0, 1), moment(1, 1)];
    // Principal axes of the points.
    let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
    let (sin, cos) = angle.sin_cos();
    let axes = [
        ([cos, sin], cos * cos * xx + 2.0 * sin * cos * xy + sin * sin * yy),
        ([-sin, cos], sin * sin * xx - 2.0 * sin * cos * xy + cos * cos * yy),
    ];
    let farthest = points.iter().map(|x| x[0] * x[0] + x[1] * x[1]).fold(0.0, f64::max);
    let mut weights = vec![1.0 / count; points.len()];
    let mut is_linear = !points.is_empty();
    for (axis, moment) in axes {
        if moment <= min_spread * farthest {
            is_linear = false;
            continue;
        }
        let along = |x: [f64; 2]| axis[0] * x[0] + axis[1] * x[1];
        let origin = -along(mean);
        weights.iter_mut().zip(points).for_each(|(w, x)| *w += along(from_mean(x)) * origin / moment);
    }
    (weights, is_linear)
}

fn inverse(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let rows = [cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])];
    let determinant = dot(m[0], rows[0]);
    let size = m[0][0] * m[1][1] * m[2][2];
    if determinant.is_nan() || determinant <= 1e-13 * size {
        return None;
    }
    // The matrix is symmetric, so its cofactors need no transposition.
    Some(rows.map(|row| row.map(|entry| entry / determinant)))
}

//! Ties between surfaces whose meshes do not match, by mortar coupling (book chapter "Ties").

use std::collections::{BTreeMap, BTreeSet, HashMap};

use rayon::prelude::*;

use super::{Elements, Face, Mesh, MeshError};
use crate::element::quadrature::TRI_7;
use crate::element::{ReferenceElement, TET_EDGES, Tri3, Tri6, map_surface};
use crate::integrate::face_array;

#[cfg(test)]
mod tests;
mod weights;

use weights::close_gaps;
pub(crate) use weights::{Edge, Multiplier, Weights};

/// Largest distance between two faces that are tied, relative to the longest edge of the smaller one. Where the surfaces are curved, more is possible, but never more than this
/// relative to the larger one. Chords of 45° leave gaps of 0.1 edge lengths.
const MAX_GAP: f64 = 0.1;
/// Distance between a face and a curved surface through its corners, relative to its longest edge and the largest angle in rad between both: 1/4 for a cylinder, and `1/√12` for an equilateral face on a sphere.
const BEND: f64 = 0.3;
/// Largest angle in rad between a face and a curved surface through its corners. Chords reach [`MAX_GAP`] at 0.4. A chamfer of 45° is not part of a curve.
const MAX_TILT: f64 = 0.6;
/// Largest cosine between the outward normals of two faces that are tied, so at least 120° apart. Faces around a corner do not see each other.
const MAX_COSINE: f64 = -0.5;
/// Curved edges are divided until chords are closer to them than this, relative to the length of the edge. Points between an edge and its chord would belong to the wrong face, or to none at the end of the surface.
const MAX_BEND: f64 = 1e-4;
/// Largest number of pieces of an edge, enough for a bend of 0.1, as in an arc of 45°.
const MAX_PIECES: f64 = 10.0;
/// Largest share of a dependent face that may be covered. More than all of it lies opposite several layers.
const MAX_COVER: f64 = 1.01;
/// The same for independent faces. Seen along the normals of a curved dependent surface, its faces overlap a little.
const MAX_USE: f64 = 1.5;
/// Largest number of nodes that one dependent vertex may couple with each other. Their part of the matrix is dense and needs about 1 GB.
const MAX_COUPLED: usize = 10_000;
/// Largest distance that closing gaps may move a node, relative to the largest gap.
const MAX_MOVE: f64 = 10.0;

/// Two surfaces that [`Mesh::with_ties`] ties to each other.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiedSurfaces {
    /// Name of the tie. It must differ from the names of surfaces.
    pub name: String,
    /// Surface whose temperatures follow the other one.
    pub dependent: String,
    /// Surface of the other part.
    pub independent: String,
}

/// Two surfaces whose meshes do not match, tied where they face each other.
#[derive(Debug, Clone, PartialEq)]
pub struct Tie {
    surfaces: TiedSurfaces,
    covered_area: f64,
    largest_gap: f64,
    pub(crate) pairs: Vec<Pair>,
    pub(crate) weights: Weights,
}

impl Tie {
    /// Name of the tie.
    pub fn name(&self) -> &str {
        &self.surfaces.name
    }

    /// Name of the surface that follows the other one.
    pub fn dependent(&self) -> &str {
        &self.surfaces.dependent
    }

    /// Name of the other surface.
    pub fn independent(&self) -> &str {
        &self.surfaces.independent
    }

    /// Area in m² on which the surfaces face each other.
    pub fn covered_area(&self) -> f64 {
        self.covered_area
    }

    /// Largest distance in m between the surfaces, or their largest overlap, in the given mesh. A value far above rounding is usual for curved surfaces.
    pub fn largest_gap(&self) -> f64 {
        self.largest_gap
    }

    /// Root mean square of the difference between the `values` of both sides over the area of the tie, such as temperatures at the nodes of `mesh`.
    ///
    /// A tie without conductance makes both sides equal only as far as the faces of the dependent surface can follow. A result above a few percent of the range of the values shows that
    /// the elements are too large for what happens at the tie, for example next to a source smaller than the faces. A small one does not show that they are small enough.
    /// With a conductance, it is the jump of the temperature at the joint.
    ///
    /// # Panics
    ///
    /// If there are fewer values than nodes.
    pub fn mean_difference(&self, mesh: &Mesh, values: &[f64]) -> f64 {
        let value = |face: Face, xi: [f64; 2]| match mesh.elements {
            Elements::Tet4(_) => value_on::<Tri3, 3>(mesh, values, face, xi),
            Elements::Tet10(_) => value_on::<Tri6, 6>(mesh, values, face, xi),
        };
        let (mut sum, mut area) = (0.0, 0.0);
        for Pair { faces, points } in &self.pairs {
            for point in points {
                let difference = value(faces[0], point.xi[0]) - value(faces[1], point.xi[1]);
                // Pieces at curved edges can count negative.
                sum += point.measure.abs() * difference * difference;
                area += point.measure.abs();
            }
        }
        (sum / area).sqrt()
    }

    /// Nodes of all faces on both sides that take part.
    fn nodes<'m>(&'m self, mesh: &'m Mesh) -> impl Iterator<Item = usize> + 'm {
        self.pairs.iter().flat_map(|pair| pair.faces).flat_map(|face| mesh.face_nodes(face))
    }

    /// The error for multipliers that no vertex can take.
    pub(crate) fn too_coarse(&self) -> MeshError {
        MeshError::TieTooCoarse(self.name().into())
    }
}

fn value_on<S: ReferenceElement<2, N>, const N: usize>(
    mesh: &Mesh,
    values: &[f64],
    face: Face,
    xi: [f64; 2],
) -> f64 {
    face_array::<N>(mesh, face).iter().zip(S::values(xi)).map(|(&node, shape)| shape * values[node]).sum()
}

/// Common part of two faces that are tied, the dependent one first.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Pair {
    pub faces: [Face; 2],
    pub points: Vec<TiePoint>,
}

/// Integration point on both faces of a [`Pair`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TiePoint {
    /// Reference coordinates on each face.
    pub xi: [[f64; 2]; 2],
    /// Area in m² that belongs to the point.
    pub measure: f64,
}

/// Ties surfaces of a checked mesh, and moves the dependent ones so that rigid motions satisfy the conditions.
pub(super) fn tie(mesh: &mut Mesh, ties: &[TiedSurfaces]) -> Result<(), MeshError> {
    let mut tied_faces = HashMap::new();
    for surfaces in ties {
        check_surfaces(mesh, surfaces, &mut tied_faces)?;
    }
    let mut names = BTreeSet::new();
    if let Some(tie) = ties.iter().find(|tie| tie.name.is_empty() || !names.insert(&tie.name)) {
        return Err(MeshError::TieName(tie.name.clone()));
    }
    let original = mesh.nodes.clone();
    let mut used = BTreeSet::new();
    for surfaces in ties {
        let mut tie = match mesh.elements {
            Elements::Tet4(_) => Builder::<Tri3, 3>::new(mesh, &original, surfaces)?.build(),
            Elements::Tet10(_) => Builder::<Tri6, 6>::new(mesh, &original, surfaces)?.build(),
        }?;
        // Otherwise, ties could depend on each other in a circle.
        let is_used = |node: usize| used.contains(&node);
        let spread =
            tie.weights.spread(&original).and_then(|spread| spread.without(&original, is_used, |_| false));
        let spread = spread.ok_or_else(|| tie.too_coarse())?;
        let before = mesh.nodes.clone();
        close_gaps(&mut mesh.nodes, &tie.weights, &spread, is_used);
        // Rounding of the coordinates can look like a gap.
        let size = mesh.nodes.iter().flatten().fold(0.0, |size: f64, x| size.max(x.abs()));
        let limit = MAX_MOVE * tie.largest_gap + 1e-9 * size;
        for vertex in &spread.multipliers {
            let moved = length(sub(mesh.nodes[vertex.node], before[vertex.node]));
            if moved.is_nan() || moved > limit {
                return Err(MeshError::TieGap { tie: tie.name().into(), node: mesh.node_tags[vertex.node] });
            }
        }
        tie.weights = spread;
        straighten(mesh, &before, &tie.weights);
        used.extend(tie.nodes(mesh));
        mesh.ties.push(tie);
    }
    Ok(())
}

/// Weights for the copies of nodes after a mesh with ties was split. The copies are where the nodes were, so the surfaces still fit.
pub(super) fn update(mesh: &mut Mesh) -> Result<(), MeshError> {
    let mut used = BTreeSet::new();
    let mut ties = mesh.ties.clone();
    for tie in &mut ties {
        let weights = match mesh.elements {
            Elements::Tet4(_) => weights_of::<Tri3, 3>(mesh, tie)?,
            Elements::Tet10(_) => weights_of::<Tri6, 6>(mesh, tie)?,
        };
        let weights = weights
            .spread(&mesh.nodes)
            .and_then(|weights| weights.without(&mesh.nodes, |node| used.contains(&node), |_| false));
        tie.weights = weights.ok_or_else(|| tie.too_coarse())?;
        used.extend(tie.nodes(mesh));
    }
    mesh.ties = ties;
    Ok(())
}

fn weights_of<S: ReferenceElement<2, N>, const N: usize>(
    mesh: &Mesh,
    tie: &Tie,
) -> Result<Weights, MeshError> {
    Ok(Weights::new::<S, N>(mesh, &tied_faces(mesh, &mesh.nodes, tie.dependent())?, &tie.pairs))
}

fn check_surfaces(
    mesh: &Mesh,
    tie: &TiedSurfaces,
    tied_faces: &mut HashMap<(usize, usize), String>,
) -> Result<(), MeshError> {
    if mesh.surface(&tie.name).is_some() || mesh.node_set(&tie.name).is_some() {
        return Err(MeshError::TieName(tie.name.clone()));
    }
    let mut nodes = Vec::new();
    for name in [&tie.dependent, &tie.independent] {
        let surface = mesh
            .surface(name)
            .ok_or_else(|| MeshError::TieSurface { tie: tie.name.clone(), surface: name.clone() })?;
        for facet in surface.facets() {
            let first = tied_faces.insert((facet.face.element, facet.face.local), tie.name.clone());
            if facet.opposite.is_some() || first.is_some() {
                return Err(MeshError::TiedFace { tie: tie.name.clone(), surface: name.clone() });
            }
        }
        nodes.push(surface.facets().iter().flat_map(|f| mesh.face_nodes(f.face)).collect::<BTreeSet<_>>());
    }
    match nodes[0].intersection(&nodes[1]).next() {
        Some(&node) => Err(MeshError::TieSharesNodes { tie: tie.name.clone(), node: mesh.node_tags[node] }),
        None => Ok(()),
    }
}

/// Moves the mid-edge nodes of edges that lead away from the dependent surface by half as much as their ends, so that straight edges stay straight.
fn straighten(mesh: &mut Mesh, before: &[[f64; 3]], tie: &Weights) {
    let Elements::Tet10(elements) = &mesh.elements else { return };
    let moved = |node: usize| sub(mesh.nodes[node], before[node]);
    let mut shifts = BTreeMap::new();
    for element in elements {
        for (ends, &node) in TET_EDGES.iter().zip(&element[4..]) {
            let shift = ends.iter().fold([0.0; 3], |sum, &end| add(sum, 0.5, moved(element[end])));
            let is_on_surface = || tie.edges.binary_search_by_key(&node, |edge| edge.node).is_ok();
            if shift != [0.0; 3] && !is_on_surface() {
                shifts.insert(node, shift);
            }
        }
    }
    for (node, shift) in shifts {
        mesh.nodes[node] = add(mesh.nodes[node], 1.0, shift);
    }
}

/// Dependent and independent faces of one tie, with `N` nodes each.
struct Builder<'m, S, const N: usize> {
    mesh: &'m Mesh,
    surfaces: &'m TiedSurfaces,
    sides: [Vec<TiedFace<N>>; 2],
    element: std::marker::PhantomData<fn() -> S>,
}

/// Common part of two faces, given by their positions in both sides.
struct Overlap {
    /// Its share of the area of each face.
    shares: [f64; 2],
    faces: [usize; 2],
    points: Vec<TiePoint>,
    /// Largest and smallest distance between the faces.
    gap: f64,
    closest: f64,
}

struct TiedFace<const N: usize> {
    face: Face,
    nodes: [usize; N],
    x: [[f64; 3]; N],
    /// Unit normal of the triangle of the corners, which points out of the body.
    normal: [f64; 3],
    area: f64,
    longest_edge: f64,
    /// Number of straight pieces that stand for the edges between the corners 0-1, 1-2 and 2-0.
    pieces: [usize; 3],
    /// Smallest and largest coordinates.
    bounds: [[f64; 3]; 2],
}

/// Corners at the ends of the edges of a face.
const EDGES: [[usize; 2]; 3] = [[0, 1], [1, 2], [2, 0]];

/// Faces of the surface `name` with the given coordinates of all nodes.
fn tied_faces<const N: usize>(
    mesh: &Mesh,
    nodes: &[[f64; 3]],
    name: &str,
) -> Result<Vec<TiedFace<N>>, MeshError> {
    let surface = mesh.surface(name).ok_or_else(|| MeshError::NoSuchSurface(name.into()))?;
    let faces = surface.facets().iter().map(|facet| {
        let ids = face_array::<N>(mesh, facet.face);
        let x = ids.map(|node| nodes[node]);
        let area = scaled(0.5, cross(sub(x[1], x[0]), sub(x[2], x[0])));
        let bound = |better: fn(f64, f64) -> f64| {
            x.iter().skip(1).fold(x[0], |b, x| std::array::from_fn(|i| better(b[i], x[i])))
        };
        let lengths = EDGES.map(|[a, b]| length(sub(x[a], x[b])));
        let normal = scaled(1.0 / length(area), area);
        let pieces = std::array::from_fn(|i| {
            let [a, b] = EDGES[i];
            // The mid-edge nodes are in the same order as the edges. Both faces at an edge have to divide it alike, so the bend out of their planes counts too.
            let Some(&mid) = x.get(3 + i) else { return 1 };
            let bend = length(sub(mid, scaled(0.5, add(x[a], 1.0, x[b])))) / lengths[i];
            (bend / MAX_BEND).sqrt().ceil().clamp(1.0, MAX_PIECES) as usize
        });
        TiedFace {
            pieces,
            face: facet.face,
            nodes: ids,
            x,
            normal,
            area: length(area),
            longest_edge: lengths.into_iter().fold(0.0, f64::max),
            bounds: [bound(f64::min), bound(f64::max)],
        }
    });
    Ok(faces.collect())
}

impl<'m, S: ReferenceElement<2, N>, const N: usize> Builder<'m, S, N> {
    fn new(mesh: &'m Mesh, nodes: &[[f64; 3]], surfaces: &'m TiedSurfaces) -> Result<Self, MeshError> {
        let side = |name| tied_faces(mesh, nodes, name);
        let sides = [side(&surfaces.dependent)?, side(&surfaces.independent)?];
        Ok(Self { mesh, surfaces, sides, element: std::marker::PhantomData })
    }

    fn build(self) -> Result<Tie, MeshError> {
        let overlaps = self.overlaps()?;
        if overlaps.is_empty() {
            let Self { surfaces, .. } = self;
            return Err(MeshError::TieDoesNotTouch {
                tie: surfaces.name.clone(),
                surfaces: [surfaces.dependent.clone(), surfaces.independent.clone()],
            });
        }
        self.check_layers(&overlaps)?;
        let points = overlaps.iter().flat_map(|overlap| &overlap.points);
        let covered_area = points.map(|point| point.measure).sum();
        let largest_gap = overlaps.iter().map(|overlap| overlap.gap).fold(0.0, f64::max);
        let pairs =
            overlaps.into_iter().map(|Overlap { faces: [dependent, independent], points, .. }| {
                let faces = [self.sides[0][dependent].face, self.sides[1][independent].face];
                Pair { faces, points }
            });
        let pairs: Vec<_> = pairs.collect();
        let weights = Weights::new::<S, N>(self.mesh, &self.sides[0], &pairs);
        let coupled = weights.multipliers.iter().map(|multiplier| multiplier.weights.len()).max();
        if let Some(nodes) = coupled.filter(|&nodes| nodes > MAX_COUPLED) {
            return Err(MeshError::TieTooUneven { tie: self.surfaces.name.clone(), nodes });
        }
        Ok(Tie { surfaces: self.surfaces.clone(), covered_area, largest_gap, pairs, weights })
    }

    /// Checks that no face lies opposite several layers of the other surface, which would all be tied to it.
    fn check_layers(&self, overlaps: &[Overlap]) -> Result<(), MeshError> {
        let names = [&self.surfaces.dependent, &self.surfaces.independent];
        for (side, limit) in [MAX_COVER, MAX_USE].into_iter().enumerate() {
            let mut covered = vec![0.0; self.sides[side].len()];
            for overlap in overlaps {
                covered[overlap.faces[side]] += overlap.shares[side];
            }
            if let Some(face) = covered.iter().position(|&share| share > limit) {
                let element = self.mesh.element_tags[self.sides[side][face].face.element];
                let (tie, surface) = (self.surfaces.name.clone(), names[side].clone());
                return Err(MeshError::TiedTwice { tie, surface, element });
            }
        }
        Ok(())
    }

    /// Common parts of all faces, by dependent face.
    fn overlaps(&self) -> Result<Vec<Overlap>, MeshError> {
        let [dependent, independent] = &self.sides;
        // Faces of the other side ordered along the axis in which they extend furthest.
        let extent = |i: usize| {
            let low = independent.iter().map(|face| face.bounds[0][i]).fold(f64::INFINITY, f64::min);
            independent.iter().map(|face| face.bounds[1][i]).fold(f64::NEG_INFINITY, f64::max) - low
        };
        let axis = (0..3).max_by(|&a, &b| extent(a).total_cmp(&extent(b))).unwrap_or(0);
        let mut order: Vec<_> = (0..independent.len()).collect();
        order.sort_by(|&a, &b| independent[a].bounds[0][axis].total_cmp(&independent[b].bounds[0][axis]));
        let widest = independent.iter().map(|f| f.bounds[1][axis] - f.bounds[0][axis]).fold(0.0, f64::max);
        let longest = independent.iter().map(|face| face.longest_edge).fold(0.0, f64::max);

        let of_face = |d: usize| {
            let face = &dependent[d];
            let reach = MAX_GAP * face.longest_edge.max(longest);
            let [low, high] = [face.bounds[0][axis] - reach - widest, face.bounds[1][axis] + reach];
            let first = order.partition_point(|&i| independent[i].bounds[0][axis] < low);
            let mut found = Vec::new();
            for &i in order[first..].iter().take_while(|&&i| independent[i].bounds[0][axis] <= high) {
                let other = &independent[i];
                let is_near = (0..3).all(|k| {
                    face.bounds[0][k] - reach <= other.bounds[1][k]
                        && other.bounds[0][k] <= face.bounds[1][k] + reach
                });
                if is_near && dot(face.normal, other.normal) < MAX_COSINE {
                    found.extend(self.common_part([d, i])?);
                }
            }
            // The order along the axis is arbitrary for equal coordinates.
            found.sort_by_key(|overlap| overlap.faces[1]);
            Ok(found)
        };
        // Of several errors, always the same one.
        let found: Vec<Result<Vec<_>, MeshError>> =
            (0..dependent.len()).into_par_iter().map(of_face).collect();
        let found = found.into_iter().collect::<Result<Vec<_>, _>>()?;
        Ok(self.without_gaps(found.into_iter().flatten().collect()))
    }

    /// Leaves out faces with a gap that the curvature of the surfaces does not explain.
    ///
    /// A surface is curved where the faces opposite a large face are tilted against it. As both pass through the same surface, they also have to touch the large face somewhere, or be connected with others that do.
    fn without_gaps(&self, mut overlaps: Vec<Overlap>) -> Vec<Overlap> {
        let edge = |side: usize, overlap: &Overlap| self.sides[side][overlap.faces[side]].longest_edge;
        let small = |overlap: &Overlap| MAX_GAP * edge(0, overlap).min(edge(1, overlap));
        let mut is_explained = vec![false; overlaps.len()];
        for side in [0, 1] {
            // Faces of the other side that could belong to a curve, for every face that is the larger one.
            let mut opposite: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
            for (i, overlap) in overlaps.iter().enumerate() {
                let [a, b] = [0, 1].map(|side| self.sides[side][overlap.faces[side]].normal);
                let tilt = 2.0 * (0.5 * length(add(a, 1.0, b))).min(1.0).asin();
                if edge(side, overlap) >= edge(1 - side, overlap) && tilt <= MAX_TILT {
                    opposite.entry(overlap.faces[side]).or_default().push((i, tilt));
                }
            }
            for (face, others) in opposite {
                let length = self.sides[side][face].longest_edge;
                for patch in self.connected(1 - side, &others, &overlaps) {
                    if patch.iter().any(|&(i, _)| overlaps[i].closest <= small(&overlaps[i])) {
                        let bend = BEND * length * patch.iter().map(|(_, tilt)| *tilt).fold(0.0, f64::max);
                        for (i, _) in patch {
                            let most = (small(&overlaps[i]) + bend).min(MAX_GAP * length);
                            is_explained[i] |= overlaps[i].gap <= most;
                        }
                    }
                }
            }
        }
        let mut is_explained = is_explained.into_iter();
        overlaps.retain(|overlap| is_explained.next() == Some(true) || overlap.gap <= small(overlap));
        overlaps
    }

    /// Divides overlaps into groups whose faces on `side` are connected by common edges.
    fn connected(&self, side: usize, all: &[(usize, f64)], overlaps: &[Overlap]) -> Vec<Vec<(usize, f64)>> {
        let mut at_edge: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
        let edges = |place: usize| {
            let nodes = &self.sides[side][overlaps[all[place].0].faces[side]].nodes;
            EDGES.map(|[a, b]| [nodes[a].min(nodes[b]), nodes[a].max(nodes[b])])
        };
        for place in 0..all.len() {
            edges(place).into_iter().for_each(|edge| at_edge.entry(edge).or_default().push(place));
        }
        let mut is_found = vec![false; all.len()];
        let mut groups = Vec::new();
        for first in 0..all.len() {
            if std::mem::replace(&mut is_found[first], true) {
                continue;
            }
            let mut group = vec![first];
            let mut next = 0;
            while let Some(&place) = group.get(next) {
                next += 1;
                for &other in edges(place).iter().flat_map(|edge| &at_edge[edge]) {
                    if !std::mem::replace(&mut is_found[other], true) {
                        group.push(other);
                    }
                }
            }
            groups.push(group.into_iter().map(|place| all[place]).collect());
        }
        groups
    }

    /// Common part of two faces, seen along the normal of the dependent one. None if there is none or they are too far apart.
    fn common_part(&self, faces: [usize; 2]) -> Result<Option<Overlap>, MeshError> {
        let [face, other] = [0, 1].map(|side| &self.sides[side][faces[side]]);
        let origin = face.x[0];
        let axes = tangents(face.normal);
        let flat = |x: [f64; 3]| axes.map(|axis| dot(sub(x, origin), axis));
        let own = triangles::<S, N>(face, &flat);
        // Seen from the dependent side, the other triangles run clockwise.
        let others = triangles::<S, N>(other, &flat).into_iter().map(|[a, b, c]| [a, c, b]);
        let others: Vec<_> = others.collect();
        let size = |triangles: &[[[f64; 2]; 3]]| triangles.iter().map(signed_area).sum::<f64>();
        let sizes = [size(&own), size(&others)];
        let most = MAX_GAP * face.longest_edge.max(other.longest_edge);
        let (mut points, mut largest, mut closest, mut common) = (Vec::new(), 0.0_f64, f64::INFINITY, 0.0);
        for (own, others) in own.iter().flat_map(|own| others.iter().map(move |others| (own, others))) {
            // A piece that lies beyond a strongly curved edge runs the other way around, and another one covers the same place once too often.
            let sign = signed_area(own).signum() * signed_area(others).signum();
            let polygon = clip(&counterclockwise(own), &counterclockwise(others));
            for i in 1..polygon.len().saturating_sub(1) {
                let triangle = [polygon[0], polygon[i], polygon[i + 1]];
                let area = signed_area(&triangle);
                if area <= 1e-14 * face.area {
                    continue;
                }
                common += sign * area;
                for rule in TRI_7.points {
                    let [s, t] = rule.xi;
                    let at: [f64; 2] = std::array::from_fn(|k| {
                        (1.0 - s - t) * triangle[0][k] + s * triangle[1][k] + t * triangle[2][k]
                    });
                    let found = |face: &TiedFace<N>| {
                        locate::<S, N>(&face.x, &flat, at).ok_or_else(|| MeshError::TieTooCurved {
                            tie: self.surfaces.name.clone(),
                            element: self.mesh.element_tags[face.face.element],
                        })
                    };
                    let xi = [found(face)?, found(other)?];
                    let position = |face: &TiedFace<N>, xi| interpolate(&face.x, &S::values(xi));
                    let gap = dot(sub(position(other, xi[1]), position(face, xi[0])), face.normal).abs();
                    if gap > most {
                        return Ok(None);
                    }
                    largest = largest.max(gap);
                    closest = closest.min(gap);
                    let normal = map_surface::<S, N>(&face.x, xi[0]).area_vector;
                    // Area on the curved face for an area in the plane.
                    let slope = length(normal) / dot(normal, face.normal).abs();
                    points.push(TiePoint { xi, measure: sign * 2.0 * area * rule.weight * slope });
                }
            }
        }
        let shares = sizes.map(|size| common / size);
        Ok((!points.is_empty()).then_some(Overlap { shares, faces, points, gap: largest, closest }))
    }
}

/// Triangles in the plane of `flat` that make up a face: that of its corners, or around its centre if edges are curved. The area of some can be negative.
fn triangles<S: ReferenceElement<2, N>, const N: usize>(
    face: &TiedFace<N>,
    flat: &impl Fn([f64; 3]) -> [f64; 2],
) -> Vec<[[f64; 2]; 3]> {
    const CORNERS: [[f64; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let corners = [0, 1, 2].map(|corner| flat(face.x[corner]));
    if face.pieces == [1; 3] {
        return vec![corners];
    }
    let centre = std::array::from_fn(|k| corners.iter().map(|x| x[k]).sum::<f64>() / 3.0);
    let mut outline = Vec::new();
    for ([a, b], pieces) in EDGES.into_iter().zip(face.pieces) {
        outline.extend((0..pieces).map(|piece| {
            let share = piece as f64 / pieces as f64;
            let xi = std::array::from_fn(|k| CORNERS[a][k] + share * (CORNERS[b][k] - CORNERS[a][k]));
            flat(interpolate(&face.x, &S::values(xi)))
        }));
    }
    let next = outline.iter().cycle().skip(1);
    outline.iter().zip(next).map(|(&a, &b)| [centre, a, b]).collect()
}

/// Reference coordinates of the point of a face that `flat` maps to `target`, by Newton's method. The mapping of a flat face with
/// straight edges is linear, so that the first step finds it.
fn locate<S: ReferenceElement<2, N>, const N: usize>(
    x: &[[f64; 3]; N],
    flat: &impl Fn([f64; 3]) -> [f64; 2],
    target: [f64; 2],
) -> Option<[f64; 2]> {
    const STEPS: usize = 20;
    let nodes = x.map(flat);
    let size = (0..3).map(|i| norm2(sub2(nodes[i], nodes[(i + 1) % 3]))).fold(0.0, f64::max);
    let mut xi = [1.0 / 3.0; 2];
    for _ in 0..STEPS {
        let shape = S::values(xi);
        let reached: [f64; 2] = std::array::from_fn(|k| nodes.iter().zip(shape).map(|(x, n)| n * x[k]).sum());
        let left = sub2(target, reached);
        let gradients = S::gradients(xi);
        let jacobian: [[f64; 2]; 2] = std::array::from_fn(|k| {
            std::array::from_fn(|d| nodes.iter().zip(&gradients).map(|(x, g)| x[k] * g[d]).sum())
        });
        let determinant = jacobian[0][0] * jacobian[1][1] - jacobian[0][1] * jacobian[1][0];
        let step = [
            (jacobian[1][1] * left[0] - jacobian[0][1] * left[1]) / determinant,
            (jacobian[0][0] * left[1] - jacobian[1][0] * left[0]) / determinant,
        ];
        xi = [xi[0] + step[0], xi[1] + step[1]];
        if !step.iter().all(|s| s.is_finite()) {
            return None;
        }
        // Converges quadratically, so the next step would be far below rounding.
        if norm2(left) <= 1e-9 * size {
            return Some(xi);
        }
    }
    None
}

/// Common part of two triangles that run counterclockwise, as a convex polygon (Sutherland and Hodgman).
fn clip(triangle: &[[f64; 2]; 3], other: &[[f64; 2]; 3]) -> Vec<[f64; 2]> {
    let mut polygon = other.to_vec();
    for i in 0..3 {
        let (start, end) = (triangle[i], triangle[(i + 1) % 3]);
        let along = sub2(end, start);
        // Positive inside.
        let side = |x: [f64; 2]| along[0] * (x[1] - start[1]) - along[1] * (x[0] - start[0]);
        let mut next = Vec::with_capacity(polygon.len() + 1);
        for (k, &point) in polygon.iter().enumerate() {
            let before = polygon[(k + polygon.len() - 1) % polygon.len()];
            let [inside_before, inside] = [side(before), side(point)];
            if (inside_before < 0.0) != (inside < 0.0) {
                let share = inside_before / (inside_before - inside);
                next.push(std::array::from_fn(|d| before[d] + share * (point[d] - before[d])));
            }
            if inside >= 0.0 {
                next.push(point);
            }
        }
        polygon = next;
    }
    polygon
}

fn counterclockwise(&[a, b, c]: &[[f64; 2]; 3]) -> [[f64; 2]; 3] {
    if signed_area(&[a, b, c]) < 0.0 { [a, c, b] } else { [a, b, c] }
}

fn signed_area([a, b, c]: &[[f64; 2]; 3]) -> f64 {
    let (ab, ac) = (sub2(*b, *a), sub2(*c, *a));
    0.5 * (ab[0] * ac[1] - ab[1] * ac[0])
}

/// Two unit vectors that form a right-handed system with the unit vector `normal` as the third.
fn tangents(normal: [f64; 3]) -> [[f64; 3]; 2] {
    let smallest = (0..3).min_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs())).unwrap_or(0);
    let axis = std::array::from_fn(|i| if i == smallest { 1.0 } else { 0.0 });
    let first = cross(axis, normal);
    let first = scaled(1.0 / length(first), first);
    [first, cross(normal, first)]
}

fn interpolate<const N: usize>(x: &[[f64; 3]; N], shape: &[f64; N]) -> [f64; 3] {
    std::array::from_fn(|i| x.iter().zip(shape).map(|(x, n)| x[i] * n).sum())
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: [f64; 3], factor: f64, b: [f64; 3]) -> [f64; 3] {
    [a[0] + factor * b[0], a[1] + factor * b[1], a[2] + factor * b[2]]
}

fn scaled(factor: f64, a: [f64; 3]) -> [f64; 3] {
    a.map(|a| factor * a)
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn norm2(a: [f64; 2]) -> f64 {
    (a[0] * a[0] + a[1] * a[1]).sqrt()
}

//! Fields on named surfaces, for optical models and other calculations that follow (book chapter "From displacements to optics").

use crate::element::quadrature::TRI_7;
use crate::element::{ReferenceElement, Tri3, Tri6, map_surface};
use crate::integrate::{dot, length};
use crate::mesh::{Face, Mesh};

/// One side of a named surface, on which nodal fields of the mesh can be evaluated.
///
/// All integrals use the points of [`samples`](Self::samples).
#[derive(Debug, Clone)]
pub struct SurfaceView<'m> {
    mesh: &'m Mesh,
    /// Nodes of every facet on this side, in the order of the first side, so that reference coordinates mean the same on both.
    facets: Vec<FacetNodes>,
    /// The same for the other side, if every facet has one.
    others: Option<Vec<FacetNodes>>,
    /// -1 on the second side, whose normals are opposite to the order of the nodes.
    sign: f64,
}

#[derive(Debug, Clone, Copy)]
enum FacetNodes {
    Tri3([usize; 3]),
    Tri6([usize; 6]),
}

impl FacetNodes {
    fn as_slice(&self) -> &[usize] {
        match self {
            Self::Tri3(nodes) => nodes,
            Self::Tri6(nodes) => nodes,
        }
    }
}

/// Point on a surface. It is the same place on both sides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfacePoint {
    /// Index into the facets of the surface.
    pub facet: usize,
    /// Reference coordinates, both at least 0 and with a sum of at most 1, apart from rounding. (0, 0), (1, 0) and (0, 1) are the first three nodes that
    /// [`Mesh::face_nodes`] gives for [`Facet::face`](crate::mesh::Facet::face).
    pub xi: [f64; 2],
}

/// Point of a numerical integration over a surface.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SurfaceSample {
    /// Where the fields are evaluated.
    pub point: SurfacePoint,
    /// Position in m.
    pub position: [f64; 3],
    /// Unit vector out of the element on this side.
    pub normal: [f64; 3],
    /// Area in m² that belongs to the point.
    pub area: f64,
}

/// The rigid motion `t + ω × (x - c)` closest to a displacement, in the mean of its square over the area.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigidFit {
    /// Centroid `c` of the undeformed surface in m.
    pub centroid: [f64; 3],
    /// Displacement `t` of the centroid in m.
    pub translation: [f64; 3],
    /// Rotation `ω` in rad, for small angles.
    pub rotation: [f64; 3],
    /// Root mean square over the area of the length of the displacement that is left, in m.
    pub residual: f64,
}

/// A surface cannot be evaluated.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SurfaceError {
    /// The mesh has no surface of this name.
    #[error("the mesh has no surface `{0}`")]
    Unknown(String),
    /// One region lies on both sides of the surface, so that its sides and normals have no common meaning.
    /// For a surface made of several parts, this can depend on the order of the regions, because the first one of each pair gives the side.
    #[error(
        "a region lies on both sides of the surface `{0}`, so that its sides cannot be told apart; divide the surface"
    )]
    NoSides(String),
    /// The surface has no facet of this index, or the coordinates lie outside of it.
    #[error("facet {facet} of the surface has no point at the reference coordinates ({}, {})", xi[0], xi[1])]
    Outside {
        /// Index given.
        facet: usize,
        /// Coordinates given.
        xi: [f64; 2],
    },
    /// The distance to a position is infinite or not a number.
    #[error("the surface has no finite distance to the position {0:?}")]
    TooFar([f64; 3]),
    /// A field does not have one value for each node of the mesh.
    #[error("{found} values for {expected} nodes")]
    Size {
        /// Number of nodes.
        expected: usize,
        /// Number of values.
        found: usize,
    },
    /// A value on the surface is infinite or not a number. The node is given by its tag in the mesh file.
    #[error("the value of node {0} is not finite")]
    NotFinite(u64),
}

/// Shape functions of a facet at a point, with zeros after the last one, and the geometry there.
struct Place {
    shape: [f64; 6],
    position: [f64; 3],
    /// Normal with the length of the area factor in m².
    area_vector: [f64; 3],
}

/// Position on a facet with its derivatives by the reference coordinates.
struct Tangents {
    position: [f64; 3],
    first: [[f64; 3]; 2],
    /// Twice by the first, once by each, and twice by the second.
    second: [[f64; 3]; 3],
}

impl Tangents {
    /// Exact `t` from 0 to 1 whose point `ξ + t d` is closest to a position. Along this line, `x - p = r + t A + ½ t² B`, and half the derivative of its square is
    /// `r·A + (A·A + r·B) t + 3/2 A·B t² + ½ B·B t³`. Between the ends and the places where this cubic has extremes, it has at most one root each.
    fn closest_along(&self, [d, e]: [f64; 2], position: [f64; 3]) -> f64 {
        const HALVINGS: usize = 60;
        let ([a, b], [aa, ab, bb]) = (self.first, self.second);
        let r = minus(self.position, position);
        let first: [f64; 3] = std::array::from_fn(|i| d * a[i] + e * b[i]);
        let second: [f64; 3] = std::array::from_fn(|i| d * d * aa[i] + 2.0 * d * e * ab[i] + e * e * bb[i]);
        let c = [
            dot(r, first),
            dot(first, first) + dot(r, second),
            1.5 * dot(first, second),
            0.5 * dot(second, second),
        ];
        let slope = |t: f64| c[0] + t * (c[1] + t * (c[2] + t * c[3]));
        // Half the change of the square since the start.
        let change = |t: f64| t * (c[0] + t * (c[1] / 2.0 + t * (c[2] / 3.0 + t * c[3] / 4.0)));
        // Roots of `c1 + 2 c2 t + 3 c3 t²`, without the difference of two similar numbers. Those that do not exist are not finite or NaN.
        let q = -(c[2] + (c[2] * c[2] - 3.0 * c[1] * c[3]).sqrt().copysign(c[2]));
        let mut ends =
            [0.0, q / (3.0 * c[3]), c[1] / q, 1.0].map(|t| if t > 0.0 && t < 1.0 { t } else { 0.0 });
        ends[3] = 1.0;
        ends.sort_by(f64::total_cmp);
        let mut best = if change(1.0) < 0.0 { 1.0 } else { 0.0 };
        for [mut low, mut high] in [[ends[0], ends[1]], [ends[1], ends[2]], [ends[2], ends[3]]] {
            if slope(low) < 0.0 && slope(high) > 0.0 {
                for _ in 0..HALVINGS {
                    let middle = 0.5 * (low + high);
                    if slope(middle) < 0.0 { low = middle } else { high = middle }
                }
                if change(high) < change(best) {
                    best = high;
                }
            }
        }
        best
    }
}

/// Whether `a` is closer to `p` than `b`. The part that both distances have in common is not rounded.
fn is_closer(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> bool {
    dot(minus(a, b), plus(minus(a, p), minus(b, p))) < 0.0
}

/// Point of an integral over a displaced surface.
struct Moved {
    area: f64,
    position: [f64; 3],
    displacement: [f64; 3],
}

impl<'m> SurfaceView<'m> {
    /// The side whose elements the normal points out of: the body, or the region listed first if the surface lies between two regions.
    ///
    /// # Errors
    /// If the surface is unknown, or a region lies on both sides, so that they cannot be told apart.
    pub fn new(mesh: &'m Mesh, surface: &str) -> Result<Self, SurfaceError> {
        let found = mesh.surface(surface).ok_or_else(|| SurfaceError::Unknown(surface.into()))?;
        if mesh.area_vector(found).is_none() {
            return Err(SurfaceError::NoSides(surface.into()));
        }
        let nodes = |face: Face| {
            let nodes: Vec<_> = mesh.face_nodes(face).collect();
            match nodes[..] {
                [a, b, c, d, e, f] => FacetNodes::Tri6([a, b, c, d, e, f]),
                _ => FacetNodes::Tri3(std::array::from_fn(|i| nodes[i])),
            }
        };
        let facets = found.facets().iter().map(|facet| nodes(facet.face)).collect();
        // Both sides of a split surface have nodes of their own with the same tags.
        let tag = |node: usize| mesh.node_tags()[node];
        let other = |facet: &crate::mesh::Facet| {
            let opposite = nodes(facet.opposite?);
            let same = |node: usize| {
                opposite.as_slice().iter().copied().find(|&other| tag(other) == tag(node)).unwrap_or(node)
            };
            Some(match nodes(facet.face) {
                FacetNodes::Tri3(first) => FacetNodes::Tri3(first.map(same)),
                FacetNodes::Tri6(first) => FacetNodes::Tri6(first.map(same)),
            })
        };
        let others = found.facets().iter().map(other).collect();
        Ok(Self { mesh, facets, others, sign: 1.0 })
    }

    /// The other side of a surface inside the body, with the opposite normal. Where the mesh is [split](Mesh::split), it has its own nodes, and so its own temperatures and, at [joints that give way](crate::elastic::ElasticModel::joints), displacements.
    /// `None` if any part of the surface lies on the boundary.
    pub fn opposite(&self) -> Option<Self> {
        let facets = self.others.clone()?;
        Some(Self { mesh: self.mesh, facets, others: Some(self.facets.clone()), sign: -self.sign })
    }

    /// Nodes of this side, each once in ascending order, with the integral of their shape functions over the surface in m². The sum is the area.
    ///
    /// The weights suit mean values. They are zero for the corners of flat six-node triangles with straight edges and nodes in their middles, and can be negative on others.
    pub fn nodal_weights(&self) -> Vec<(usize, f64)> {
        let mut weights = std::collections::BTreeMap::new();
        for facet in &self.facets {
            for point in TRI_7.points {
                let place = self.place(facet, point.xi);
                let area = length(place.area_vector) * point.weight;
                for (&node, shape) in facet.as_slice().iter().zip(place.shape) {
                    *weights.entry(node).or_insert(0.0) += shape * area;
                }
            }
        }
        weights.into_iter().collect()
    }

    /// Points for integrals over the surface, seven on each facet. On flat facets with straight edges and nodes in their middles, they integrate polynomials of degree 5 exactly.
    pub fn samples(&self) -> Vec<SurfaceSample> {
        let of_facet = |(facet, nodes)| {
            TRI_7.points.iter().map(move |point| {
                let place = self.place(nodes, point.xi);
                SurfaceSample {
                    point: SurfacePoint { facet, xi: point.xi },
                    position: place.position,
                    normal: self.unit_normal(&place),
                    area: length(place.area_vector) * point.weight,
                }
            })
        };
        self.facets.iter().enumerate().flat_map(of_facet).collect()
    }

    /// Point of the surface that is closest to a position in m, without displacement. [`position`](Self::position) tells how far away it is.
    ///
    /// On a strongly curved facet, several points can be closer than all others around them. The search starts from every node and the middle of a facet,
    /// but it is not proven to find the closest one of them.
    ///
    /// # Errors
    /// If the position is not finite, or so far away that its distance cannot be calculated.
    pub fn closest(&self, position: [f64; 3]) -> Result<SurfacePoint, SurfaceError> {
        // The shape functions of a facet add up to 1, and their absolute values to at most 5/3. No point of the facet is therefore
        // farther from its first node than 5/3 of the largest distance between that node and another one.
        let least = |facet: &FacetNodes| {
            let [first, others @ ..] = facet.as_slice() else { return 0.0 };
            let first = self.mesh.nodes()[*first];
            let to_others = others.iter().map(|&node| length(minus(self.mesh.nodes()[node], first)));
            length(minus(first, position)) - 5.0 / 3.0 * to_others.fold(0.0, f64::max)
        };
        let least: Vec<_> = self.facets.iter().map(least).collect();
        // The facet that may be closest first, so that most of the others need no search.
        let first = (0..least.len()).min_by(|&a, &b| least[a].total_cmp(&least[b]));
        let mut best = None;
        let mut foot = [f64::INFINITY; 3];
        for facet in first.into_iter().chain(0..least.len()) {
            if least[facet] < length(minus(foot, position)) {
                let (xi, found) = self.closest_on(&self.facets[facet], position);
                if best.is_none() || is_closer(position, found, foot) {
                    (best, foot) = (Some(SurfacePoint { facet, xi }), found);
                }
            }
        }
        best.filter(|_| length(minus(foot, position)).is_finite()).ok_or(SurfaceError::TooFar(position))
    }

    /// Point of a facet that is closest to a position, and where it is: the better one of the closest point of its edges, which is exact, and those that
    /// [`descend`](Self::descend) finds inside.
    fn closest_on(&self, facet: &FacetNodes, position: [f64; 3]) -> ([f64; 2], [f64; 3]) {
        const STARTS: [[f64; 2]; 7] =
            [[1.0 / 3.0; 2], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]];
        // All points inside a flat facet are found from any start.
        let starts = if facet.as_slice().len() == 3 { &STARTS[..1] } else { &STARTS[..] };
        let inside = starts.iter().map(|&start| self.descend(facet, position, start));
        let edges = [([0.0, 0.0], [1.0, 0.0]), ([1.0, 0.0], [-1.0, 1.0]), ([0.0, 1.0], [0.0, -1.0])];
        let on_edges = edges.map(|(start, along)| {
            let t = self.tangents(facet, start).closest_along(along, position);
            in_triangle([0, 1].map(|i| start[i] + t * along[i]))
        });
        let feet = on_edges.into_iter().chain(inside).map(|xi| (xi, self.place(facet, xi).position));
        feet.reduce(|a, b| if is_closer(position, b.1, a.1) { b } else { a })
            .unwrap_or((STARTS[0], [f64::INFINITY; 3]))
    }

    /// Newton's method for the least `|x(ξ) - p|² / 2` in the triangle of reference coordinates.
    ///
    /// Its matrix is `Jᵀ J + (x - p) · ∂²x/∂ξ²`. Where this is not positive definite, the second part is left out (Gauss–Newton), so that every step leads to shorter distances.
    fn descend(&self, facet: &FacetNodes, position: [f64; 3], start: [f64; 2]) -> [f64; 2] {
        // Near a minimum inside, steps converge quadratically, and next to a centre of curvature each reduces the error to about two thirds.
        const MOST_STEPS: usize = 100;
        const SHORTEST_PART: f64 = 1e-9;
        const ROUNDING: f64 = 4.0 * f64::EPSILON;
        let mut xi = start;
        for _ in 0..MOST_STEPS {
            let Tangents { position: x, first: [a, b], second: [aa, ab, bb] } = self.tangents(facet, xi);
            let to = minus(x, position);
            let tangential = [dot(a, a), dot(a, b), dot(b, b)];
            let complete =
                [tangential[0] + dot(to, aa), tangential[1] + dot(to, ab), tangential[2] + dot(to, bb)];
            let is_convex = complete[0] > 0.0 && complete[0] * complete[2] > complete[1] * complete[1];
            let matrix = if is_convex { complete } else { tangential };
            let step = step_in_triangle(xi, matrix, [dot(to, a), dot(to, b)]);
            if step.iter().all(|part| part.abs() <= ROUNDING) {
                break;
            }
            // Change of the square of the distance. Positions are quadratic, so that this is exact, and it does not suffer
            // from rounding like the difference of two distances, which hides steps below about 1e-8 of them.
            let change = |next: [f64; 2]| {
                let [s, t] = [next[0] - xi[0], next[1] - xi[1]];
                let moved: [f64; 3] = std::array::from_fn(|i| {
                    s * a[i] + t * b[i] + 0.5 * (s * s * aa[i] + t * t * bb[i]) + s * t * ab[i]
                });
                dot(moved, std::array::from_fn(|i| moved[i] + 2.0 * to[i]))
            };
            let mut best = (xi, 0.0);
            let mut part = 1.0;
            while part > SHORTEST_PART {
                let next = in_triangle([0, 1].map(|i| xi[i] + part * step[i]));
                let gain = change(next);
                if gain < best.1 {
                    best = (next, gain);
                } else if best.1 < 0.0 {
                    break; // shorter parts gain less again
                }
                part *= 0.5;
            }
            if best.1 == 0.0 {
                break;
            }
            xi = best.0;
        }
        xi
    }

    /// Nodes of this side whose values determine that at a point, with their weights, whose sum is 1.
    ///
    /// # Errors
    /// If the surface has no such point.
    pub fn weights(&self, point: SurfacePoint) -> Result<Vec<(usize, f64)>, SurfaceError> {
        let facet = self.facet(point)?;
        let shape = self.place(facet, point.xi).shape;
        Ok(facet.as_slice().iter().copied().zip(shape).collect())
    }

    /// Position in m, without displacement.
    ///
    /// # Errors
    /// If the surface has no such point.
    pub fn position(&self, point: SurfacePoint) -> Result<[f64; 3], SurfaceError> {
        Ok(self.place(self.facet(point)?, point.xi).position)
    }

    /// Unit vector out of the element on this side, without displacement.
    ///
    /// # Errors
    /// If the surface has no such point.
    pub fn normal(&self, point: SurfacePoint) -> Result<[f64; 3], SurfaceError> {
        Ok(self.unit_normal(&self.place(self.facet(point)?, point.xi)))
    }

    /// Value of a field given at every node of the mesh, such as a temperature. Only the values at the nodes of the facet must be finite.
    ///
    /// # Errors
    /// If the surface has no such point, or the field does not fit the mesh or is not finite.
    pub fn value(&self, field: &[f64], point: SurfacePoint) -> Result<f64, SurfaceError> {
        let facet = self.facet(point)?;
        self.check(field, facet.as_slice(), |value| value.is_finite())?;
        let shape = self.place(facet, point.xi).shape;
        Ok(facet.as_slice().iter().zip(shape).map(|(&node, shape)| shape * field[node]).sum())
    }

    /// Value of a vector field given at every node of the mesh, such as a displacement. Only the values at the nodes of the facet must be finite.
    ///
    /// # Errors
    /// If the surface has no such point, or the field does not fit the mesh or is not finite.
    pub fn vector(&self, field: &[[f64; 3]], point: SurfacePoint) -> Result<[f64; 3], SurfaceError> {
        let facet = self.facet(point)?;
        self.check(field, facet.as_slice(), is_finite)?;
        Ok(interpolate(field, facet, &self.place(facet, point.xi)))
    }

    /// Mean value over the area of a field given at every node of the mesh. Only the values at the nodes of this side must be finite.
    ///
    /// # Errors
    /// If the field does not fit the mesh or is not finite.
    pub fn mean(&self, field: &[f64]) -> Result<f64, SurfaceError> {
        let weights = self.nodal_weights();
        let nodes: Vec<_> = weights.iter().map(|&(node, _)| node).collect();
        self.check(field, &nodes, |value| value.is_finite())?;
        // The difference to one value, so that the area cancels exactly for a uniform field.
        let reference = field[nodes[0]];
        let area: f64 = weights.iter().map(|(_, weight)| weight).sum();
        let sum: f64 = weights.iter().map(|&(node, weight)| weight * (field[node] - reference)).sum();
        Ok(reference + sum / area)
    }

    /// Fits a rigid motion to a displacement in m, given at every node of the mesh. Only the values at the nodes of this side must be finite.
    ///
    /// The rotation about the long axis of a narrow strip loses accuracy with the square of its slenderness, to a relative error of about 1e-7 for 10,000 : 1.
    ///
    /// # Errors
    /// If the displacement does not fit the mesh or is not finite.
    pub fn rigid_fit(&self, displacement: &[[f64; 3]]) -> Result<RigidFit, SurfaceError> {
        let nodes: Vec<_> = self.facets.iter().flat_map(|facet| facet.as_slice().to_vec()).collect();
        self.check(displacement, &nodes, is_finite)?;
        let mut points = Vec::with_capacity(self.facets.len() * TRI_7.points.len());
        for facet in &self.facets {
            for point in TRI_7.points {
                let place = self.place(facet, point.xi);
                points.push(Moved {
                    area: length(place.area_vector) * point.weight,
                    position: place.position,
                    displacement: interpolate(displacement, facet, &place),
                });
            }
        }
        let area: f64 = points.iter().map(|point| point.area).sum();
        let mean = |value: &dyn Fn(&Moved) -> [f64; 3]| {
            let mut sum = [0.0; 3];
            for point in &points {
                let value = value(point);
                sum.iter_mut().zip(value).for_each(|(sum, value)| *sum += point.area / area * value);
            }
            sum
        };
        // Means of differences to one point, so that a large distance from the origin costs no digits.
        let Moved { position: start, displacement: first, .. } = points[0];
        let centroid = plus(start, mean(&|point| minus(point.position, start)));
        let translation = plus(first, mean(&|point| minus(point.displacement, first)));
        let from = |point: &Moved| minus(point.position, centroid);
        let moved = |point: &Moved| minus(point.displacement, translation);

        // The mean of |u - t - ω × r|² is smallest if (mean of |r|² 1 - r rᵀ) ω = mean of r × (u - t).
        let moment = mean(&|point| cross(from(point), moved(point)));
        let inertia = [0, 1, 2].map(|i| {
            mean(&|point| {
                let r = from(point);
                std::array::from_fn(|j| if i == j { dot(r, r) } else { 0.0 } - r[i] * r[j])
            })
        });
        let [a, b, c] = inertia;
        // Columns of the inverse times the determinant, which is positive for every area.
        let cofactors = [cross(b, c), cross(c, a), cross(a, b)];
        let determinant = dot(a, cofactors[0]);
        let rotation =
            std::array::from_fn(|i| (0..3).map(|j| cofactors[j][i] * moment[j]).sum::<f64>() / determinant);

        let left = |point: &Moved| minus(moved(point), cross(rotation, from(point)));
        let square: f64 = points.iter().map(|point| point.area / area * dot(left(point), left(point))).sum();
        Ok(RigidFit { centroid, translation, rotation, residual: square.sqrt() })
    }

    fn facet(&self, point: SurfacePoint) -> Result<&FacetNodes, SurfaceError> {
        let SurfacePoint { facet, xi: [a, b] } = point;
        // Points on the three edges may be outside by rounding. Written so that NaN is rejected too.
        const ROUNDING: f64 = 4.0 * f64::EPSILON;
        let is_inside = a >= -ROUNDING && b >= -ROUNDING && a + b <= 1.0 + ROUNDING;
        let facet = self.facets.get(facet).filter(|_| is_inside);
        facet.ok_or(SurfaceError::Outside { facet: point.facet, xi: point.xi })
    }

    fn place(&self, facet: &FacetNodes, xi: [f64; 2]) -> Place {
        fn place<E: ReferenceElement<2, N>, const N: usize>(
            mesh: &Mesh,
            nodes: &[usize; N],
            xi: [f64; 2],
        ) -> Place {
            let x = nodes.map(|node| mesh.nodes()[node]);
            let mut shape = [0.0; 6];
            shape.iter_mut().zip(E::values(xi)).for_each(|(shape, value)| *shape = value);
            let position = std::array::from_fn(|i| x.iter().zip(shape).map(|(x, shape)| x[i] * shape).sum());
            Place { shape, position, area_vector: map_surface::<E, N>(&x, xi).area_vector }
        }
        match facet {
            FacetNodes::Tri3(nodes) => place::<Tri3, 3>(self.mesh, nodes, xi),
            FacetNodes::Tri6(nodes) => place::<Tri6, 6>(self.mesh, nodes, xi),
        }
    }

    fn tangents(&self, facet: &FacetNodes, xi: [f64; 2]) -> Tangents {
        fn tangents<E: ReferenceElement<2, N>, const N: usize>(
            mesh: &Mesh,
            nodes: &[usize; N],
            xi: [f64; 2],
        ) -> Tangents {
            let x = nodes.map(|node| mesh.nodes()[node]);
            let sum = |weight: &dyn Fn(usize) -> f64| {
                std::array::from_fn(|i| (0..N).map(|n| weight(n) * x[n][i]).sum::<f64>())
            };
            let along = |xi: [f64; 2]| {
                let gradients = E::gradients(xi);
                [sum(&|n| gradients[n][0]), sum(&|n| gradients[n][1])]
            };
            // First derivatives are at most linear, so that their differences over the triangle are the second ones.
            let [origin, right, up] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].map(along);
            let second = [minus(right[0], origin[0]), minus(up[0], origin[0]), minus(up[1], origin[1])];
            let values = E::values(xi);
            Tangents { position: sum(&|n| values[n]), first: along(xi), second }
        }
        match facet {
            FacetNodes::Tri3(nodes) => tangents::<Tri3, 3>(self.mesh, nodes, xi),
            FacetNodes::Tri6(nodes) => tangents::<Tri6, 6>(self.mesh, nodes, xi),
        }
    }

    fn unit_normal(&self, place: &Place) -> [f64; 3] {
        let size = self.sign * length(place.area_vector);
        place.area_vector.map(|a| a / size)
    }

    fn check<T>(
        &self,
        field: &[T],
        nodes: &[usize],
        is_finite: impl Fn(&T) -> bool,
    ) -> Result<(), SurfaceError> {
        let expected = self.mesh.nodes().len();
        if field.len() != expected {
            return Err(SurfaceError::Size { expected, found: field.len() });
        }
        match nodes.iter().find(|&&node| !is_finite(&field[node])) {
            Some(&node) => Err(SurfaceError::NotFinite(self.mesh.node_tags()[node])),
            None => Ok(()),
        }
    }
}

fn interpolate(field: &[[f64; 3]], facet: &FacetNodes, place: &Place) -> [f64; 3] {
    let nodes = || facet.as_slice().iter().zip(place.shape);
    std::array::from_fn(|i| nodes().map(|(&node, shape)| shape * field[node][i]).sum())
}

/// The step `d` that makes `½ dᵀ H d + gᵀ d` least without leaving the triangle of reference coordinates. `H` is positive definite and given by its entries 11, 12 and 22.
///
/// The step instead of its end, so that rounding in thin triangles is corrected by the steps that follow.
fn step_in_triangle([x, y]: [f64; 2], [h11, h12, h22]: [f64; 3], [g1, g2]: [f64; 2]) -> [f64; 2] {
    let determinant = h11 * h22 - h12 * h12;
    let [s, t] = [(h12 * g2 - h22 * g1) / determinant, (h12 * g1 - h11 * g2) / determinant];
    if x + s >= 0.0 && y + t >= 0.0 && x + s + y + t <= 1.0 {
        return [s, t];
    }
    // Otherwise it ends on one of the three edges.
    let down = -y;
    let left = -x;
    let to_third = 1.0 - x - y;
    let along_first = (-(g1 + h12 * down) / h11).clamp(-x, 1.0 - x);
    let along_second = (-(g2 + h12 * left) / h22).clamp(-y, 1.0 - y);
    // On the third edge, the second part of the step is `to_third` minus the first.
    let along_third = ((g2 - g1 - (h12 - h22) * to_third) / (h11 - 2.0 * h12 + h22)).clamp(-x, 1.0 - x);
    let ends = [[along_first, down], [left, along_second], [along_third, to_third - along_third]];
    let value = |[s, t]: [f64; 2]| 0.5 * (h11 * s * s + h22 * t * t) + h12 * s * t + g1 * s + g2 * t;
    ends.into_iter().reduce(|a, b| if value(b) < value(a) { b } else { a }).unwrap_or([0.0; 2])
}

/// Removes what rounding adds beyond the edges.
fn in_triangle([x, y]: [f64; 2]) -> [f64; 2] {
    let x = x.clamp(0.0, 1.0);
    [x, y.clamp(0.0, 1.0 - x)]
}

fn is_finite(value: &[f64; 3]) -> bool {
    value.iter().all(|v| v.is_finite())
}

fn plus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] + b[i])
}

fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

//! Integrals over regions and surfaces for load vectors and totals.

use crate::element::quadrature::{TET_14, TRI_7};
use crate::element::{ReferenceElement, TET4_FACES, Tet4, Tet10, Tri3, Tri6, map_surface, map_volume};
use crate::mesh::{Elements, Face, Facet, Mesh, Region};

/// Point of a numerical integration.
#[derive(Clone, Copy)]
pub(crate) struct Point<'p> {
    /// Nodes of the element or face, and their shape functions here.
    pub nodes: &'p [usize],
    pub shape: &'p [f64],
    pub position: [f64; 3],
    /// Volume in m³ or area in m² that belongs to the point.
    pub measure: f64,
    /// The element, on a face the one on its first side, and the barycentric coordinates in it.
    pub element: usize,
    pub barycentric: [f64; 4],
}

impl Point<'_> {
    /// Distributes a heat flow over the nodes.
    pub fn add_to(&self, load: &mut [f64], flow: f64) {
        for (&node, shape) in self.nodes.iter().zip(self.shape) {
            load[node] += shape * flow;
        }
    }

    pub fn interpolate(&self, values: &[f64]) -> f64 {
        self.nodes.iter().zip(self.shape).map(|(&node, shape)| shape * values[node]).sum()
    }
}

/// Calls `each` at the integration points of a region until it fails.
pub(crate) fn over_region<Error>(
    mesh: &Mesh,
    region: &Region,
    mut each: impl FnMut(Point<'_>) -> Result<(), Error>,
) -> Result<(), Error> {
    fn run<E: ReferenceElement<3, N>, const N: usize, Error>(
        mesh: &Mesh,
        element: usize,
        nodes: &[usize; N],
        each: &mut impl FnMut(Point<'_>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let x = nodes.map(|node| mesh.nodes()[node]);
        TET_14.points.iter().try_for_each(|point| {
            let shape = E::values(point.xi);
            // The mesh excludes elements without a valid mapping.
            let determinant = map_volume::<E, N>(&x, point.xi).map_or(f64::NAN, |map| map.determinant);
            let position = interpolate(&x, &shape);
            let [a, b, c] = point.xi;
            let barycentric = [1.0 - a - b - c, a, b, c];
            let measure = determinant * point.weight;
            each(Point { nodes, shape: &shape, position, measure, element, barycentric })
        })
    }
    region.elements().iter().try_for_each(|&element| match mesh.elements() {
        Elements::Tet4(all) => run::<Tet4, 4, _>(mesh, element, &all[element], &mut each),
        Elements::Tet10(all) => run::<Tet10, 10, _>(mesh, element, &all[element], &mut each),
    })
}

/// Calls `each` at the integration points of the first side of facets until it fails, with the outward area vector in m² that belongs to the point.
pub(crate) fn over_facets<Error>(
    mesh: &Mesh,
    facets: &[Facet],
    mut each: impl FnMut(Point<'_>, [f64; 3]) -> Result<(), Error>,
) -> Result<(), Error> {
    fn run<E: ReferenceElement<2, N>, const N: usize, Error>(
        mesh: &Mesh,
        face: Face,
        nodes: [usize; N],
        each: &mut impl FnMut(Point<'_>, [f64; 3]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let x = nodes.map(|node| mesh.nodes()[node]);
        TRI_7.points.iter().try_for_each(|point| {
            let shape = E::values(point.xi);
            let area = map_surface::<E, N>(&x, point.xi).area_vector.map(|a| a * point.weight);
            let position = interpolate(&x, &shape);
            let [a, b] = point.xi;
            let mut barycentric = [0.0; 4];
            for (corner, l) in TET4_FACES[face.local].into_iter().zip([1.0 - a - b, a, b]) {
                barycentric[corner] = l;
            }
            let (measure, element) = (length(area), face.element);
            each(Point { nodes: &nodes, shape: &shape, position, measure, element, barycentric }, area)
        })
    }
    facets.iter().try_for_each(|facet| match mesh.elements() {
        Elements::Tet4(_) => run::<Tri3, 3, _>(mesh, facet.face, face_array(mesh, facet.face), &mut each),
        Elements::Tet10(_) => run::<Tri6, 6, _>(mesh, facet.face, face_array(mesh, facet.face), &mut each),
    })
}

pub(crate) fn face_array<const N: usize>(mesh: &Mesh, face: Face) -> [usize; N] {
    let mut nodes = [0; N];
    for (slot, node) in nodes.iter_mut().zip(mesh.face_nodes(face)) {
        *slot = node;
    }
    nodes
}

fn interpolate<const N: usize>(x: &[[f64; 3]; N], shape: &[f64; N]) -> [f64; 3] {
    std::array::from_fn(|i| x.iter().zip(shape).map(|(x, shape)| x[i] * shape).sum())
}

pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn length(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

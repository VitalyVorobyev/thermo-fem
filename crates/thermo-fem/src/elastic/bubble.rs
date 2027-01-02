//! Elements for materials that hardly change their volume, after Crouzeix and Raviart. See the book chapter "Nearly incompressible materials".
//!
//! The displacement is quadratic, plus a cubic bubble `27 Lᵢ Lⱼ Lₖ` for each face and a quartic one `256 L₀ L₁ L₂ L₃` for the element. The change of
//! volume is projected onto functions that are linear in the element. Neighbours share the unknowns of faces, also
//! if the other element is a standard one. Those of the element itself are eliminated before assembly.

use std::collections::HashMap;

use rayon::prelude::*;

use super::{Formulation, inner, strain_matrix};
use crate::element::quadrature::TET_14;
use crate::element::{ReferenceElement, TET4_FACES, Tet10, map_volume};
use crate::mesh::{Elements, Mesh, Surface};

/// Shape functions of an element: ten nodes, four faces and the element.
const SHAPES: usize = 15;
/// Position of the bubble of the element.
const CELL: usize = 14;
/// Unknowns that remain after the elimination of the bubble of the element.
pub(super) const UNKNOWNS: usize = 42;

/// Faces and elements with bubbles.
#[derive(Default)]
pub(super) struct BubbleMap {
    /// Index of the bubble of each face, by element. Empty if the whole mesh has the standard formulation.
    faces: Vec<[Option<usize>; 4]>,
    /// Number of every element whose change of volume is projected, by element.
    projected: Vec<Option<usize>>,
    /// Index of a face by the lowest nodes at the places of its corners, ascending.
    index: HashMap<[usize; 3], usize>,
    /// The six nodes of each face.
    pub nodes: Vec<[usize; 6]>,
}

/// Values of the face functions of [`Tri6`](crate::element::Tri6) at the centre.
pub(super) const AT_CENTRE: [f64; 6] = [-1.0 / 9.0, -1.0 / 9.0, -1.0 / 9.0, 4.0 / 9.0, 4.0 / 9.0, 4.0 / 9.0];

impl BubbleMap {
    /// Bubbles for the regions with a [nearly incompressible](Formulation::NearlyIncompressible) formulation, which must consist of
    /// quadratic elements. `owners` is the node whose displacement each node shares, so that both sides of a bonded joint share bubbles too.
    pub fn new(mesh: &Mesh, owners: &[usize], formulations: &[Formulation]) -> Self {
        let Elements::Tet10(elements) = mesh.elements() else { return Self::default() };
        if formulations.iter().all(|f| *f == Formulation::Standard) {
            return Self::default();
        }
        let (mut index, mut nodes, mut count) = (HashMap::new(), Vec::new(), 0);
        let mut projected = vec![None; elements.len()];
        for (element, &region) in mesh.element_regions().iter().enumerate() {
            if formulations[region] == Formulation::NearlyIncompressible {
                projected[element] = Some(count);
                count += 1;
                for face in crate::element::TET10_FACES {
                    let face = face.map(|n| elements[element][n]);
                    index.entry(key([face[0], face[1], face[2]], owners)).or_insert_with(|| {
                        nodes.push(face);
                        nodes.len() - 1
                    });
                }
            }
        }
        let of_element = |nodes: &[usize; 10]| {
            TET4_FACES.map(|face| index.get(&key(face.map(|n| nodes[n]), owners)).copied())
        };
        let faces = elements.iter().map(of_element).collect();
        Self { faces, projected, index, nodes }
    }

    /// Bubbles of the faces of an element, or `None` if it has none.
    pub fn of(&self, element: usize) -> Option<[Option<usize>; 4]> {
        self.faces.get(element).copied().filter(|faces| faces.iter().any(Option::is_some))
    }

    /// Number of elements with a bubble of their own.
    pub fn cell_count(&self) -> usize {
        self.projected.iter().flatten().count()
    }

    /// Number of an element among those with a bubble of their own.
    pub fn cell(&self, element: usize) -> Option<usize> {
        self.projected.get(element).copied().flatten()
    }

    /// Bubbles on the faces of a surface.
    pub fn on<'s>(
        &'s self,
        mesh: &'s Mesh,
        surface: &'s Surface,
        owners: &'s [usize],
    ) -> impl Iterator<Item = usize> + 's {
        surface.facets().iter().filter_map(move |facet| {
            let mut corners = [0; 3];
            corners.iter_mut().zip(mesh.face_nodes(facet.face)).for_each(|(corner, node)| *corner = node);
            self.index.get(&key(corners, owners)).copied()
        })
    }

    /// Spreads a load at the place with barycentric coordinates `l` over the bubbles of an element.
    pub fn spread(
        &self,
        element: usize,
        l: [f64; 4],
        mut to_face: impl FnMut(usize, f64),
        to_cell: impl FnOnce(usize, f64),
    ) {
        if let Some(faces) = self.of(element) {
            for (face, corners) in faces.into_iter().zip(TET4_FACES) {
                if let Some(face) = face {
                    to_face(face, on_face(corners.map(|i| l[i])));
                }
            }
        }
        if let Some(cell) = self.cell(element) {
            to_cell(cell, 256.0 * l.iter().product::<f64>());
        }
    }
}

/// Bubble of a face, which is one at its centre, by the barycentric coordinates on the face.
pub(super) fn on_face(l: [f64; 3]) -> f64 {
    27.0 * l[0] * l[1] * l[2]
}

fn key(corners: [usize; 3], owners: &[usize]) -> [usize; 3] {
    let mut key = corners.map(|node| owners[node]);
    key.sort_unstable();
    key
}

/// Barycentric coordinates.
pub(super) fn barycentric([a, b, c]: [f64; 3]) -> [f64; 4] {
    [1.0 - a - b - c, a, b, c]
}

/// Geometry and projection of an element with bubbles.
pub(super) struct Element {
    x: [[f64; 3]; 10],
    has_face: [bool; 4],
    has_cell: bool,
    projection: Option<Projection>,
}

/// Projection onto linear functions, by their values at the corners.
struct Projection {
    /// Inverse of `∫ Lₚ L_q dV`.
    inverse: [[f64; 4]; 4],
    /// Projected divergence of every shape function in each global direction.
    divergence: [[[f64; 3]; SHAPES]; 4],
}

/// Strain by a unit of displacement of each shape function in each global direction, in Voigt order.
type Strains = [[[f64; 3]; 6]; SHAPES];

/// Point of the integration over an element.
struct Point {
    l: [f64; 4],
    xi: [f64; 3],
    volume: f64,
}

impl Element {
    pub fn new(mesh: &Mesh, nodes: &[usize; 10], faces: [Option<usize>; 4], is_projected: bool) -> Self {
        let x = nodes.map(|node| mesh.nodes()[node]);
        let mut element =
            Self { x, has_face: faces.map(|face| face.is_some()), has_cell: is_projected, projection: None };
        if is_projected {
            let (mut mass, mut divergence) = ([[0.0; 4]; 4], [[[0.0; 3]; SHAPES]; 4]);
            for point in element.points() {
                let gradients = element.gradients(point.xi);
                for p in 0..4 {
                    let weight = point.l[p] * point.volume;
                    (0..4).for_each(|q| mass[p][q] += weight * point.l[q]);
                    for (sum, gradient) in divergence[p].iter_mut().zip(gradients) {
                        sum.iter_mut().zip(gradient).for_each(|(sum, g)| *sum += weight * g);
                    }
                }
            }
            let inverse = invert(mass);
            let divergence = std::array::from_fn(|p| {
                std::array::from_fn(|a| {
                    std::array::from_fn(|i| (0..4).map(|q| inverse[p][q] * divergence[q][a][i]).sum())
                })
            });
            element.projection = Some(Projection { inverse, divergence });
        }
        element
    }

    fn points(&self) -> impl Iterator<Item = Point> + '_ {
        TET_14.points.iter().map(|point| {
            // The mesh excludes elements without a valid mapping.
            let determinant =
                map_volume::<Tet10, 10>(&self.x, point.xi).map_or(f64::NAN, |map| map.determinant);
            Point { l: barycentric(point.xi), xi: point.xi, volume: determinant * point.weight }
        })
    }

    /// Gradients of all shape functions in 1/m. Zero for bubbles that the element does not have.
    fn gradients(&self, xi: [f64; 3]) -> [[f64; 3]; SHAPES] {
        let nodal = map_volume::<Tet10, 10>(&self.x, xi).map_or([[f64::NAN; 3]; 10], |map| map.gradients);
        let l = barycentric(xi);
        // The quadratic functions contain the linear ones.
        let of_corner: [[f64; 3]; 4] = std::array::from_fn(|corner| {
            let values = Tet10::NODES.map(|node| barycentric(node)[corner]);
            std::array::from_fn(|i| values.iter().zip(&nodal).map(|(value, g)| value * g[i]).sum())
        });
        let product = |corners: &[usize], factor: f64| -> [f64; 3] {
            std::array::from_fn(|i| {
                let without = |n: usize| corners.iter().filter(|&&m| m != n).map(|&m| l[m]).product::<f64>();
                factor * corners.iter().map(|&n| of_corner[n][i] * without(n)).sum::<f64>()
            })
        };
        std::array::from_fn(|a| match a {
            0..10 => nodal[a],
            CELL if self.has_cell => product(&[0, 1, 2, 3], 256.0),
            10..CELL if self.has_face[a - 10] => product(&TET4_FACES[a - 10], 27.0),
            _ => [0.0; 3],
        })
    }

    fn strains(&self, xi: [f64; 3]) -> Strains {
        let gradients = self.gradients(xi);
        let mut strains = gradients.map(strain_matrix);
        if let Some(projection) = &self.projection {
            let l = barycentric(xi);
            for (a, strain) in strains.iter_mut().enumerate() {
                for i in 0..3 {
                    let projected: f64 = (0..4).map(|p| l[p] * projection.divergence[p][a][i]).sum();
                    let change = (projected - gradients[a][i]) / 3.0;
                    strain.iter_mut().take(3).for_each(|row| row[i] += change);
                }
            }
        }
        strains
    }

    /// Strain that is caused by heat at places given by reference coordinates. `strain` gives it at any place.
    /// Its change of volume is projected like that of the displacement.
    fn thermal<'s>(&self, strain: impl Fn([f64; 3]) -> [f64; 6] + 's) -> impl Fn([f64; 3]) -> [f64; 6] + 's {
        let volume = |strain: &[f64; 6]| strain[0] + strain[1] + strain[2];
        let projected = self.projection.as_ref().map(|projection| {
            let mut sums = [0.0; 4];
            for point in self.points() {
                let change = volume(&strain(point.xi)) * point.volume;
                sums.iter_mut().zip(point.l).for_each(|(sum, l)| *sum += l * change);
            }
            projection.inverse.map(|row| row.iter().zip(sums).map(|(a, b)| a * b).sum::<f64>())
        });
        move |xi| {
            let mut strain = strain(xi);
            if let Some(projected) = projected {
                let projected: f64 = projected.iter().zip(barycentric(xi)).map(|(a, b)| a * b).sum();
                let change = (projected - volume(&strain)) / 3.0;
                strain.iter_mut().take(3).for_each(|component| *component += change);
            }
            strain
        }
    }

    /// Forces in N by thermal strain on all shape functions.
    pub fn thermal_load(
        &self,
        elasticity: impl Fn([f64; 3]) -> [[f64; 6]; 6],
        strain: impl Fn([f64; 3]) -> [f64; 6],
    ) -> [[f64; 3]; SHAPES] {
        let thermal = self.thermal(strain);
        let mut load = [[0.0; 3]; SHAPES];
        for point in self.points() {
            let strain = thermal(point.xi);
            let stress = elasticity(point.xi).map(|row| inner(&row, &strain) * point.volume);
            for (force, by_component) in load.iter_mut().zip(self.strains(point.xi)) {
                for (i, force) in force.iter_mut().enumerate() {
                    *force += by_component.iter().zip(stress).map(|(row, s)| row[i] * s).sum::<f64>();
                }
            }
        }
        load
    }

    /// Stress in Pa at places given by reference coordinates, by the displacement in m of all shape functions.
    pub fn stresses<const P: usize>(
        &self,
        elasticity: impl Fn([f64; 3]) -> [[f64; 6]; 6],
        displacement: &[[f64; 3]; SHAPES],
        thermal: Option<impl Fn([f64; 3]) -> [f64; 6]>,
        places: [[f64; 3]; P],
    ) -> [[f64; 6]; P] {
        let thermal = thermal.map(|strain| self.thermal(strain));
        places.map(|xi| {
            let mut strain = [0.0; 6];
            for (by_component, u) in self.strains(xi).iter().zip(displacement) {
                strain.iter_mut().zip(by_component).for_each(|(sum, row)| {
                    *sum += row.iter().zip(u).map(|(row, u)| row * u).sum::<f64>();
                });
            }
            if let Some(thermal) = &thermal {
                strain.iter_mut().zip(thermal(xi)).for_each(|(strain, thermal)| *strain -= thermal);
            }
            elasticity(xi).map(|row| inner(&row, &strain))
        })
    }

    /// Upper triangle of the stiffness in N/m for displacements along `axes` of each node and face. The bubble of the element is eliminated.
    pub fn stiffness(
        &self,
        elasticity: impl Fn([f64; 3]) -> [[f64; 6]; 6],
        axes: &[Option<[[f64; 3]; 3]>; CELL],
    ) -> ([[f64; UNKNOWNS]; UNKNOWNS], Eliminated) {
        const ALL: usize = 3 * SHAPES;
        let mut full = [[0.0; ALL]; ALL];
        for point in self.points() {
            let by_component = self.strains(point.xi);
            let elasticity = elasticity(point.xi);
            let strains: [[f64; 6]; ALL] = std::array::from_fn(|unknown| {
                let (a, i) = (unknown / 3, unknown % 3);
                match axes.get(a).copied().flatten() {
                    Some(axes) => by_component[a].map(|row| (0..3).map(|j| row[j] * axes[i][j]).sum()),
                    None => by_component[a].map(|row| row[i]),
                }
            });
            for b in 0..ALL {
                let stress = elasticity.map(|row| inner(&row, &strains[b]) * point.volume);
                for a in 0..=b {
                    full[a][b] += inner(&strains[a], &stress);
                }
            }
        }
        let mut eliminated = Eliminated::default();
        if self.has_cell {
            let own = std::array::from_fn(|i| {
                std::array::from_fn(|j| full[UNKNOWNS + i.min(j)][UNKNOWNS + i.max(j)])
            });
            eliminated.inverse = invert(own);
            eliminated.by_others = std::array::from_fn(|i| {
                std::array::from_fn(|a| {
                    (0..3).map(|j| eliminated.inverse[i][j] * full[a][UNKNOWNS + j]).sum()
                })
            });
        }
        let reduced = std::array::from_fn(|a| {
            std::array::from_fn(|b| {
                if a > b {
                    return 0.0;
                }
                let by_cell = |i: usize| full[a][UNKNOWNS + i] * eliminated.by_others[i][b];
                full[a][b] - (0..3).map(by_cell).sum::<f64>()
            })
        });
        (reduced, eliminated)
    }
}

/// What gives the bubble of an element from its load `f` and the other unknowns: `inverse f - by_others u`.
#[derive(Clone)]
pub(super) struct Eliminated {
    pub inverse: [[f64; 3]; 3],
    pub by_others: [[f64; UNKNOWNS]; 3],
}

impl Default for Eliminated {
    fn default() -> Self {
        Self { inverse: [[0.0; 3]; 3], by_others: [[0.0; UNKNOWNS]; 3] }
    }
}

/// Calls `of_element` for every element with a bubble of its own, in parallel. The results are in the order of [`BubbleMap::cell`].
pub(super) fn for_cells<T: Send>(
    bubbles: &BubbleMap,
    of_element: impl Fn(usize) -> T + Sync + Send,
) -> Vec<T> {
    let elements: Vec<_> = (0..bubbles.projected.len()).filter(|&e| bubbles.projected[e].is_some()).collect();
    elements.into_par_iter().map(of_element).collect()
}

/// Inverse of a symmetric positive definite matrix by the method of Gauss and Jordan, which then needs no pivoting.
fn invert<const N: usize>(mut matrix: [[f64; N]; N]) -> [[f64; N]; N] {
    let mut inverse: [[f64; N]; N] =
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }));
    for column in 0..N {
        let pivot = matrix[column][column];
        let (row, of_inverse) =
            (matrix[column].map(|value| value / pivot), inverse[column].map(|value| value / pivot));
        for other in 0..N {
            let factor = matrix[other][column];
            if other != column {
                matrix[other].iter_mut().zip(row).for_each(|(value, r)| *value -= factor * r);
                inverse[other].iter_mut().zip(of_inverse).for_each(|(value, r)| *value -= factor * r);
            }
        }
        (matrix[column], inverse[column]) = (row, of_inverse);
    }
    inverse
}

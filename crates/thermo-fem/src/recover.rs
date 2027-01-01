//! Smooth stress at the nodes from the stress inside the elements (book chapter "Thermo-elasticity", section "Stress recovery").

use std::collections::{BTreeMap, BTreeSet, HashSet};

use rayon::prelude::*;

use crate::element::quadrature::TET_4;
use crate::element::{ReferenceElement, TET_EDGES, Tet10};
use crate::mesh::{Elements, Mesh};

/// Stress at the nodes of one region.
///
/// Where regions of different materials meet, the stress along their interface jumps. Each region therefore has its own values there.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionStress {
    /// Indices of all nodes of the region, ascending.
    pub nodes: Vec<usize>,
    /// Stress in Pa at each of these nodes, in the order xx, yy, zz, yz, xz, xy.
    pub values: Vec<[f64; 6]>,
}

impl RegionStress {
    /// Stress at a node of the mesh, or `None` if it does not belong to the region.
    pub fn at(&self, node: usize) -> Option<[f64; 6]> {
        self.nodes.binary_search(&node).ok().and_then(|i| self.values.get(i).copied())
    }
}

/// The stress cannot be recovered.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum RecoveryError {
    /// The stress belongs to another mesh.
    #[error("expected the stress of {expected} elements, found {found}")]
    Size {
        /// Number of elements in the mesh.
        expected: usize,
        /// Number of elements with a stress.
        found: usize,
    },
    /// A value is infinite or not a number.
    #[error("the stress in element {0} is not finite")]
    NotFinite(u64),
}

/// Smallest number of elements in a patch for the full degree. Around a corner inside the body there are about 24. With 12, which are common in the middle of a surface, errors are larger by a
/// factor of up to 2.6 in quadratic elements, and linear elements are less accurate than the mean of the elements around the node.
const ENOUGH: usize = 16;

/// Number of elements from which a patch is not extended further if it does not determine the polynomial.
const TOO_MANY: usize = 200;

/// Largest sum of the absolute weights of all samples in a value at a node, which is the factor between an error in the elements and that at the node.
/// It is about 2 inside a body, 3 to 4 at its surface, below 7 at the corners of blocks, and up to 13 in bars with one cell in their section and in distorted curved layers. Linear extrapolation in a single element has 2.9. Unlike
/// the condition of the equations, it does not depend on the terms of the polynomial: in thin curved layers, some terms depend on others almost completely,
/// but the fit is still good.
const MAGNIFICATION: f64 = 15.0;

/// Weight of the elements of a patch that do not touch its corner. Without it, results at the surface of thin parts suffer, where most patches are extended:
/// with one layer of cells, the error could be larger than that of the stress in the elements.
const FURTHER: f64 = 0.2;

/// Stress at the nodes of every region, in the order of [`Mesh::regions`], from the stress at the points of the elements as
/// [`Elastostatics::stresses`](crate::elastic::Elastostatics::stresses) gives it.
///
/// A polynomial is fitted to the stress in the elements around each corner of an element, with elements of the same region only.
/// It is quadratic for Tet10 and linear for Tet4, and reproduces stress of this form exactly. In regions of few elements, the degree is lower.
///
/// At edges where the exact stress is infinite, such as re-entrant corners and the rim of a bonded interface, no value is meaningful. Within about four
/// elements from them, the values can be several times too large, because no polynomial follows such stress. Compare them with the stress in the elements there.
///
/// # Errors
/// If the stress belongs to another mesh or is not finite.
pub fn nodal_stress(mesh: &Mesh, stresses: &[[[f64; 6]; 4]]) -> Result<Vec<RegionStress>, RecoveryError> {
    let expected = mesh.elements().len();
    if stresses.len() != expected {
        return Err(RecoveryError::Size { expected, found: stresses.len() });
    }
    for (stress, tag) in stresses.iter().zip(mesh.element_tags()) {
        if stress.iter().flatten().any(|s| !s.is_finite()) {
            return Err(RecoveryError::NotFinite(*tag));
        }
    }
    Ok((0..mesh.regions().len()).map(|region| Region::new(mesh, region).recover(stresses)).collect())
}

/// The elements of one region and where they meet.
struct Region<'m> {
    mesh: &'m Mesh,
    /// Elements around every corner node, by node.
    around: BTreeMap<usize, Vec<usize>>,
}

impl<'m> Region<'m> {
    fn new(mesh: &'m Mesh, region: usize) -> Self {
        let mut around: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let elements = (0..mesh.elements().len()).filter(|&e| mesh.element_regions()[e] == region);
        for element in elements {
            for &corner in &mesh.elements().nodes(element)[..4] {
                around.entry(corner).or_default().push(element);
            }
        }
        Self { mesh, around }
    }

    fn recover(&self, stresses: &[[[f64; 6]; 4]]) -> RegionStress {
        let corners: Vec<_> = self.around.iter().collect();
        let fits: Vec<Vec<(usize, [f64; 6])>> =
            corners.par_iter().map(|&(&corner, elements)| self.fit(corner, elements, stresses)).collect();
        let mut sums: BTreeMap<usize, ([f64; 6], f64)> = BTreeMap::new();
        for (node, stress) in fits.into_iter().flatten() {
            let (sum, count) = sums.entry(node).or_default();
            sum.iter_mut().zip(stress).for_each(|(sum, s)| *sum += s);
            *count += 1.0;
        }
        let (nodes, values) =
            sums.into_iter().map(|(node, (sum, count))| (node, sum.map(|s| s / count))).unzip();
        RegionStress { nodes, values }
    }

    /// Fits the stress around a corner. Returns its values at the corner and in the middle of the edges that meet there.
    fn fit(&self, corner: usize, elements: &[usize], stresses: &[[[f64; 6]; 4]]) -> Vec<(usize, [f64; 6])> {
        let mut targets = vec![corner];
        for &element in elements {
            if let Elements::Tet10(all) = self.mesh.elements() {
                let nodes = &all[element];
                let edges = TET_EDGES.iter().enumerate();
                let touching = edges.filter(|(_, edge)| edge.iter().any(|&end| nodes[end] == corner));
                targets.extend(touching.map(|(i, _)| nodes[4 + i]));
            }
        }
        targets.sort_unstable();
        targets.dedup();
        let touching: Vec<(usize, f64)> = elements.iter().map(|&element| (element, 1.0)).collect();
        let places: Vec<_> = targets.iter().map(|&node| self.mesh.nodes()[node]).collect();

        let degrees: &[(Degree, usize)] = match self.mesh.elements() {
            Elements::Tet4(_) => &[(Degree::Linear, ENOUGH)],
            Elements::Tet10(_) => &[(Degree::Quadratic, ENOUGH), (Degree::Linear, 1)],
        };
        // Stress of the smallest patch with enough elements, for the case that no polynomial fits.
        let mut nearest = Vec::new();
        for &(degree, enough) in degrees {
            let mut patch = touching.clone();
            nearest.clear();
            loop {
                let next = self.next_layer(&patch);
                if patch.len() >= enough || next.is_empty() {
                    let (samples, extent) = self.samples(&patch, stresses);
                    if let Some(weights) = weights(degree, &samples, &extent, &places) {
                        let value = |weights: &Vec<f64>| combine(weights, &samples);
                        return targets.into_iter().zip(weights.iter().map(value)).collect();
                    }
                    if nearest.is_empty() {
                        nearest = samples;
                    }
                }
                if next.is_empty() || patch.len() >= TOO_MANY {
                    break;
                }
                patch.extend(next.into_iter().map(|element| (element, FURTHER)));
            }
        }
        let mean = combine(&vec![1.0 / nearest.len() as f64; nearest.len()], &nearest);
        targets.into_iter().map(|node| (node, mean)).collect()
    }

    /// All elements that share a corner with the patch and do not belong to it, ascending.
    fn next_layer(&self, patch: &[(usize, f64)]) -> Vec<usize> {
        let known: HashSet<usize> = patch.iter().map(|&(element, _)| element).collect();
        let neighbours =
            self.corners(patch).into_iter().filter_map(|corner| self.around.get(&corner)).flatten();
        let found: BTreeSet<usize> = neighbours.copied().filter(|element| !known.contains(element)).collect();
        found.into_iter().collect()
    }

    fn corners(&self, patch: &[(usize, f64)]) -> BTreeSet<usize> {
        patch.iter().flat_map(|&(element, _)| &self.mesh.elements().nodes(element)[..4]).copied().collect()
    }

    /// Stress at the points of a patch, and the positions of its corners.
    fn samples(&self, patch: &[(usize, f64)], stresses: &[[[f64; 6]; 4]]) -> (Vec<Sample>, Vec<[f64; 3]>) {
        let extent = self.corners(patch).into_iter().map(|corner| self.mesh.nodes()[corner]).collect();
        let at = |nodes: &[usize], shape: &[f64]| {
            let mut x = [0.0; 3];
            for (&node, shape) in nodes.iter().zip(shape) {
                x.iter_mut().zip(self.mesh.nodes()[node]).for_each(|(x, c)| *x += shape * c);
            }
            x
        };
        let samples = match self.mesh.elements() {
            Elements::Tet4(all) => {
                let of_element = |&(e, weight): &(usize, f64)| Sample {
                    x: at(&all[e], &[0.25; 4]),
                    stress: stresses[e][0],
                    weight,
                };
                patch.iter().map(of_element).collect()
            }
            Elements::Tet10(all) => {
                let shapes: Vec<_> = TET_4.points.iter().map(|point| Tet10::values(point.xi)).collect();
                let of_element = |&(e, weight): &(usize, f64)| {
                    let stress = stresses[e];
                    let sample = move |(p, shape): (usize, &[f64; 10])| Sample {
                        x: at(&all[e], shape),
                        stress: stress[p],
                        weight,
                    };
                    shapes.iter().enumerate().map(sample).collect::<Vec<_>>()
                };
                patch.iter().flat_map(of_element).collect()
            }
        };
        (samples, extent)
    }
}

struct Sample {
    /// Position in m.
    x: [f64; 3],
    stress: [f64; 6],
    weight: f64,
}

fn combine(weights: &[f64], samples: &[Sample]) -> [f64; 6] {
    std::array::from_fn(|s| weights.iter().zip(samples).map(|(w, sample)| w * sample.stress[s]).sum())
}

#[derive(Clone, Copy, PartialEq)]
enum Degree {
    Linear,
    Quadratic,
}

/// Weights of the samples in the values at `places` of the polynomial closest to them, or `None` if the samples do not determine it or the weights would magnify errors. `extent` are the
/// corners of the elements.
fn weights(
    degree: Degree,
    samples: &[Sample],
    extent: &[[f64; 3]],
    places: &[[f64; 3]],
) -> Option<Vec<Vec<f64>>> {
    /// Smallest part of a term that the terms before it may leave unexplained, relative to the largest such part, with rounding errors of 1e-16.
    const INDEPENDENT: f64 = 1e-7;
    let coordinates = Coordinates::new(extent)?;
    let terms = |x: [f64; 3]| -> Vec<f64> {
        let [x, y, z] = coordinates.of(x);
        match degree {
            Degree::Linear => vec![1.0, x, y, z],
            Degree::Quadratic => vec![1.0, x, y, z, x * x, y * y, z * z, y * z, x * z, x * y],
        }
    };
    let weighted = |sample: &Sample| terms(sample.x).into_iter().map(|term| sample.weight * term).collect();
    let rows: Vec<Vec<f64>> = samples.iter().map(weighted).collect();
    let count = rows.first()?.len();
    if rows.len() < count {
        return None;
    }
    // Orthogonal functions by the method of Gram and Schmidt, `term[j] = Σᵢ q[i] r[i][j]`.
    let mut q: Vec<Vec<f64>> = (0..count).map(|j| rows.iter().map(|row| row[j]).collect()).collect();
    let mut r = vec![vec![0.0; count]; count];
    for j in 0..count {
        let (done, rest) = q.split_at_mut(j);
        let column = &mut rest[0];
        // Once more, because rounding errors remain after the first time.
        for _ in 0..2 {
            for (i, q) in done.iter().enumerate() {
                let share = product(q, column);
                r[i][j] += share;
                column.iter_mut().zip(q).for_each(|(c, q)| *c -= share * q);
            }
        }
        r[j][j] = norm(column);
        let largest = (0..=j).map(|i| r[i][i]).fold(0.0, f64::max);
        if r[j][j] <= INDEPENDENT * largest {
            return None;
        }
        column.iter_mut().for_each(|c| *c /= r[j][j]);
    }
    let of_place = |&place: &[f64; 3]| {
        // Values of the orthogonal functions.
        let mut values = terms(place);
        for j in 0..count {
            let known: f64 = (0..j).map(|i| values[i] * r[i][j]).sum();
            values[j] = (values[j] - known) / r[j][j];
        }
        let of_sample = |(k, sample): (usize, &Sample)| {
            sample.weight * values.iter().zip(&q).map(|(value, q)| value * q[k]).sum::<f64>()
        };
        let weights: Vec<f64> = samples.iter().enumerate().map(of_sample).collect();
        (weights.iter().map(|w| w.abs()).sum::<f64>() <= MAGNIFICATION).then_some(weights)
    };
    places.iter().map(of_place).collect()
}

fn product(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn norm(a: &[f64]) -> f64 {
    product(a, a).sqrt()
}

/// Coordinates in which the corners of a patch have the mean 0 and the covariance 1. A fit in them does not depend on size, position, or stretching
/// of the patch in any direction. The points with a stress are no measure of the size: those of linear elements can lie almost in a plane.
struct Coordinates {
    centre: [f64; 3],
    size: f64,
    /// Lower triangle L of the covariance `L Lᵀ` in units of `size²`.
    lower: [[f64; 3]; 3],
}

impl Coordinates {
    /// `None` if the corners lie in a plane, apart from rounding.
    fn new(corners: &[[f64; 3]]) -> Option<Self> {
        let count = corners.len() as f64;
        let mut centre = [0.0; 3];
        for corner in corners {
            centre.iter_mut().zip(corner).for_each(|(c, x)| *c += x / count);
        }
        let offset = |corner: &[f64; 3]| [0, 1, 2].map(|i| corner[i] - centre[i]);
        let size = corners.iter().flat_map(offset).fold(0.0, |size: f64, x| size.max(x.abs()));
        let mut lower = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..=i {
                let pairs = corners.iter().map(offset).map(|x| (x[i] / size) * (x[j] / size) / count);
                let rest = pairs.sum::<f64>() - (0..j).map(|k| lower[i][k] * lower[j][k]).sum::<f64>();
                lower[i][j] = if i == j { rest.sqrt() } else { rest / lower[j][j] };
            }
            if !(lower[i][i] > 0.0 && lower[i][i].is_finite()) {
                return None;
            }
        }
        Some(Self { centre, size, lower })
    }

    fn of(&self, x: [f64; 3]) -> [f64; 3] {
        let mut scaled = [0.0; 3];
        for i in 0..3 {
            let known: f64 = (0..i).map(|k| self.lower[i][k] * scaled[k]).sum();
            scaled[i] = ((x[i] - self.centre[i]) / self.size - known) / self.lower[i][i];
        }
        scaled
    }
}

/// Equivalent stress of von Mises in Pa.
pub fn von_mises(stress: &[f64; 6]) -> f64 {
    let [xx, yy, zz, yz, xz, xy] = *stress;
    // `hypot` avoids squares outside the range of the numbers. Halves, because a difference can be twice as large as its parts.
    let normal = (xx / 2.0 - yy / 2.0).hypot(yy / 2.0 - zz / 2.0).hypot(zz / 2.0 - xx / 2.0);
    let shear = yz.hypot(xz).hypot(xy);
    (2.0_f64.sqrt() * normal).hypot(3.0_f64.sqrt() * shear)
}

/// Principal stresses in Pa, the largest first. Positive is tension. All are NaN if the stress is not finite.
pub fn principal_stresses(stress: &[f64; 6]) -> [f64; 3] {
    // `f64::max` would ignore it.
    if stress.iter().any(|s| !s.is_finite()) {
        return [f64::NAN; 3];
    }
    let size = stress.iter().fold(0.0, |size: f64, s| size.max(s.abs()));
    if size == 0.0 {
        return [0.0; 3];
    }
    let [xx, yy, zz, yz, xz, xy] = stress.map(|s| s / size);
    let mut a = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]];
    // Jacobi's method: rotations that remove one element after another. It is accurate also for equal values, and converges so fast
    // that the last sweeps change nothing.
    for _ in 0..8 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let ratio = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let tangent = ratio.signum() / (ratio.abs() + ratio.hypot(1.0));
            let cosine = 1.0 / tangent.hypot(1.0);
            let sine = tangent * cosine;
            let k = 3 - p - q;
            let (kp, kq) = (a[k][p], a[k][q]);
            a[p][p] -= tangent * a[p][q];
            a[q][q] += tangent * a[p][q];
            (a[p][q], a[q][p]) = (0.0, 0.0);
            a[k][p] = cosine * kp - sine * kq;
            a[k][q] = sine * kp + cosine * kq;
            (a[p][k], a[q][k]) = (a[k][p], a[k][q]);
        }
    }
    let mut values = [a[0][0], a[1][1], a[2][2]].map(|value| value * size);
    values.sort_by(|a, b| b.total_cmp(a));
    values
}

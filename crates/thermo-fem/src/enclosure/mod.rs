//! Surfaces that see each other through empty space, and the view factors between them (book chapter "Radiation between surfaces").

mod contact;
mod exchange;
mod geometry;
mod shadow;

use std::collections::{BTreeMap, HashMap};

use rayon::prelude::*;

use crate::element::{TET4_FACES, TET10_FACES};
use crate::integrate::length;
use crate::mesh::{Elements, Face, Mesh};
use contact::{Covered, covered};
pub(crate) use exchange::Exchange;
use geometry::{Polygon, Triangle, Vector, cross, exchange_area, minus};
use shadow::{Blocker, Blockers, Side, Work, visible_part};

/// Opaque surfaces that exchange radiation with each other through empty space. They are grey and reflect the same in all directions.
///
/// Every outer face of the mesh can block the view, so all surfaces that see each other belong to the enclosure.
///
/// ```
/// use thermo_fem::enclosure::Enclosure;
///
/// let housing = Enclosure::closed([("walls", 0.1), ("lens", 0.9)]);
/// assert!(!housing.is_open);
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct Enclosure {
    /// Emissivity `ε`, above 0 and up to 1, of every surface. The rest `1 - ε` is reflected.
    pub emissivities: BTreeMap<String, f64>,
    /// Whether radiation escapes to surroundings and comes from them, wherever a face does not see the surfaces.
    pub is_open: bool,
}

impl Enclosure {
    /// Surfaces that only see each other, with their emissivities.
    pub fn closed<Name: Into<String>>(emissivities: impl IntoIterator<Item = (Name, f64)>) -> Self {
        let emissivities = emissivities.into_iter().map(|(name, value)| (name.into(), value)).collect();
        Self { emissivities, is_open: false }
    }

    /// Surfaces that see each other and surroundings, with their emissivities. A load case gives the temperature of the surroundings under the name of the enclosure.
    pub fn open<Name: Into<String>>(emissivities: impl IntoIterator<Item = (Name, f64)>) -> Self {
        Self { is_open: true, ..Self::closed(emissivities) }
    }
}

/// The view factors of an enclosure cannot be calculated.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum EnclosureError {
    /// No surface is given.
    #[error("an enclosure needs at least one surface")]
    NoSurface,
    /// The mesh has no surface of this name.
    #[error("the mesh has no surface `{0}`")]
    UnknownSurface(String),
    /// Radiation needs a face at the outside of the body.
    #[error("surface `{surface}` lies inside the body, where nothing can radiate through empty space")]
    InnerSurface {
        /// Name of the surface.
        surface: String,
    },
    /// Two surfaces have a face in common, or one is given twice.
    #[error("surfaces `{}` and `{}` of the enclosure share a face", surfaces[0], surfaces[1])]
    SharedFace {
        /// Names of the surfaces.
        surfaces: [String; 2],
    },
    /// The view factors would need too much memory, which grows with the square of the number of faces.
    #[error(
        "the enclosure has {faces} faces, more than {limit}: use a coarser mesh there, or several enclosures"
    )]
    TooManyFaces {
        /// Number of faces.
        faces: usize,
        /// Largest number possible.
        limit: usize,
    },
}

/// Largest number of faces of an enclosure. Their view factors need 3.6 GB.
const MAX_FACES: usize = 30_000;

/// Lengths below this part of the size of an enclosure count as rounding errors.
const TOLERANCE: f64 = 1e-11;

/// How much of the radiation that leaves one face arrives at another one, for all faces of some surfaces.
///
/// The surfaces are opaque and radiate the same in all directions. All outer faces of the mesh can block the view, whether they belong to the surfaces or not. A curved face counts as
/// four flat triangles between its six nodes.
///
/// Where a part stands on a face, the covered area sees nothing. In an enclosure without an opening, the factors of a face and the covered share add up to 1, apart from the [error](Self::largest_deficit). They are not corrected.
#[derive(Debug, Clone)]
pub struct ViewFactors {
    /// Name and range of faces of every surface.
    surfaces: BTreeMap<String, std::ops::Range<usize>>,
    /// Area in m² of every face, that of its flat triangles.
    areas: Vec<f64>,
    /// `A_i F_ij` in m² for `j <= i`, row by row. It is the same from both sides.
    exchange: Vec<f64>,
    /// Area in m² of every face that other parts cover.
    covered: Vec<f64>,
    /// See [`largest_uncertainty`](Self::largest_uncertainty).
    uncertainty: f64,
}

impl ViewFactors {
    /// Calculates the factors between all faces of `surfaces`.
    ///
    /// Time and memory grow with the square of the number of faces: 10 000 need 0.4 GB. Curved faces take up to 16 times as long as flat ones.
    ///
    /// # Errors
    /// If a surface is unknown, given twice, shares a face with another one or lies inside the body, or if there are more than 30 000 faces.
    pub fn new(mesh: &Mesh, surfaces: &[&str]) -> Result<Self, EnclosureError> {
        if surfaces.is_empty() {
            return Err(EnclosureError::NoSurface);
        }
        let mut ranges = BTreeMap::new();
        let mut owners: BTreeMap<[usize; 2], &str> = BTreeMap::new();
        let mut faces = Vec::new();
        for &name in surfaces {
            let surface = mesh.surface(name).ok_or_else(|| EnclosureError::UnknownSurface(name.into()))?;
            let first = faces.len();
            for facet in surface.facets() {
                if facet.opposite.is_some() {
                    return Err(EnclosureError::InnerSurface { surface: name.into() });
                }
                if let Some(other) = owners.insert([facet.face.element, facet.face.local], name) {
                    return Err(EnclosureError::SharedFace { surfaces: [other.into(), name.into()] });
                }
                faces.push(facet.face);
            }
            ranges.insert(name.to_owned(), first..faces.len());
        }
        if faces.len() > MAX_FACES {
            return Err(EnclosureError::TooManyFaces { faces: faces.len(), limit: MAX_FACES });
        }

        // Rounding errors follow the distance from the origin.
        let nodes = || faces.iter().flat_map(|&face| mesh.face_nodes(face)).map(|node| mesh.nodes()[node]);
        let origin = nodes().next().unwrap_or_default();
        let largest = |x: Vector| x.iter().fold(0.0, |size: f64, x| size.max(x.abs()));
        let size = nodes().map(|x| largest(minus(x, origin))).fold(0.0, f64::max);
        let tolerance = TOLERANCE * size + 8.0 * f64::EPSILON * largest(origin);
        let shape = Shape { mesh, origin, tolerance };
        let mut triangles = Vec::new();
        // The triangles of a face start here.
        let mut first = vec![0];
        for &face in &faces {
            triangles.extend(shape.flat(face));
            first.push(triangles.len());
        }
        let outer = shape.outer(&faces, &first);
        let covered = triangles
            .par_iter()
            .enumerate()
            .map(|(i, triangle)| covered(i, triangle, &outer, tolerance))
            .collect::<Vec<_>>();
        let blockers = Blockers::new(shape.blockers(outer, &triangles));

        let mut exchange = vec![0.0; faces.len() * (faces.len() + 1) / 2];
        let mut rest = exchange.as_mut_slice();
        let mut rows = Vec::with_capacity(faces.len());
        for row in 0..faces.len() {
            let (own, later) = rest.split_at_mut(row + 1);
            rows.push(own);
            rest = later;
        }
        // What remains uncertain in every row, and by which other face.
        let uncertain: Vec<Vec<(usize, f64)>> = rows
            .into_par_iter()
            .enumerate()
            .with_max_len(1)
            .map_init(Work::default, |work, (row, values)| {
                let mut uncertain = Vec::new();
                for (column, value) in values.iter_mut().enumerate() {
                    let mut error = 0.0;
                    for i in first[row]..first[row + 1] {
                        for j in first[column]..first[column + 1] {
                            let [found, uncertain] =
                                between([i, j], &triangles, &covered, &blockers, tolerance, work);
                            *value += found;
                            error += uncertain;
                        }
                    }
                    if error > 0.0 {
                        uncertain.push((column, error));
                    }
                }
                uncertain
            })
            .collect();
        let of_faces = |of_triangles: &[f64]| -> Vec<f64> {
            first.windows(2).map(|ends| of_triangles[ends[0]..ends[1]].iter().sum()).collect()
        };
        let areas = of_faces(&triangles.iter().map(|triangle| triangle.area).collect::<Vec<_>>());
        let covered = of_faces(&covered.iter().map(|covered| covered.area).collect::<Vec<_>>());
        let mut errors = vec![0.0; faces.len()];
        for (row, all) in uncertain.iter().enumerate() {
            for &(column, error) in all {
                errors[row] += error;
                if row != column {
                    errors[column] += error;
                }
            }
        }
        let uncertainty = errors.iter().zip(&areas).map(|(error, area)| error / area).fold(0.0, f64::max);
        Ok(Self { surfaces: ranges, areas, exchange, covered, uncertainty })
    }

    /// Number of faces of all surfaces.
    pub fn face_count(&self) -> usize {
        self.areas.len()
    }

    /// Names of the surfaces.
    pub fn surfaces(&self) -> impl Iterator<Item = &str> {
        self.surfaces.keys().map(String::as_str)
    }

    /// Share of the radiation that leaves the surface `from` and arrives at the surface `to` without being reflected before, if `from` has the same temperature everywhere. Without a
    /// surface of one of the names, nothing.
    pub fn between(&self, from: &str, to: &str) -> Option<f64> {
        let (rows, columns) = (self.surfaces.get(from)?, self.surfaces.get(to)?);
        let pairs = rows.clone().flat_map(|i| columns.clone().map(move |j| self.exchange_area(i, j)));
        Some(pairs.sum::<f64>() / self.areas[rows.clone()].iter().sum::<f64>())
    }

    /// Share of the radiation that leaves the surface `from` and arrives at none of the surfaces. Area covered by other parts does not radiate. In an enclosure without an opening, this is the error of the sum of its factors.
    pub fn to_surroundings(&self, from: &str) -> Option<f64> {
        let rows = self.surfaces.get(from)?;
        let arriving: f64 = rows
            .clone()
            .flat_map(|i| (0..self.face_count()).map(move |j| (i, j)))
            .map(|(i, j)| self.exchange_area(i, j))
            .sum();
        let [area, covered] =
            [&self.areas, &self.covered].map(|areas| areas[rows.clone()].iter().sum::<f64>());
        Some((area - covered - arriving) / area)
    }

    /// Share of the surface `from` that lies on or inside another part. Nothing can be seen from there, so this share is missing in the sum of its factors. Without a surface of this name, nothing.
    ///
    /// It is exact for the flat triangles, whether parts lie on each other or cut into each other. Parts with a gap between them, however small, do not cover each other.
    pub fn covered(&self, from: &str) -> Option<f64> {
        let rows = self.surfaces.get(from)?;
        let [area, covered] =
            [&self.areas, &self.covered].map(|areas| areas[rows.clone()].iter().sum::<f64>());
        Some(covered / area)
    }

    /// Largest difference between 1 and the sum of the factors and the covered share of a face. In an enclosure without an opening, it shows how accurate the factors are.
    pub fn largest_deficit(&self) -> f64 {
        let deficit = |(i, area): (usize, &f64)| {
            let sum: f64 = (0..self.face_count()).map(|j| self.exchange_area(i, j)).sum();
            (1.0 - (sum + self.covered[i]) / area).abs()
        };
        self.areas.iter().enumerate().map(deficit).fold(0.0, f64::max)
    }

    /// Largest sum, over the other faces, of the errors of the factors of a face that the calculation could not reduce to 1e-5 per factor, as it estimates them. The actual errors mostly compensate each other.
    /// It is zero if all of them met this limit. Unlike the [deficit](Self::largest_deficit), it also says something about enclosures with an opening, but it does not include gaps and shadows at the edges of large faces that no point has seen.
    pub fn largest_uncertainty(&self) -> f64 {
        self.uncertainty
    }

    /// `A_i F_ij = A_j F_ji` in m².
    pub(crate) fn exchange_area(&self, i: usize, j: usize) -> f64 {
        let (row, column) = (i.max(j), i.min(j));
        self.exchange[row * (row + 1) / 2 + column]
    }
}

/// `A F` in m² between two flat triangles, and its error as far as it could not be reduced.
fn between<'b>(
    pair: [usize; 2],
    triangles: &[Triangle],
    covered: &[Covered],
    blockers: &'b Blockers,
    tolerance: f64,
    work: &mut Work<'b>,
) -> [f64; 2] {
    let [a, b] = pair.map(|index| &triangles[index]);
    if pair.iter().any(|&index| covered[index].area >= triangles[index].area) {
        return [0.0; 2];
    }
    let (Some(part_a), Some(part_b)) = (in_front(a, b, tolerance), in_front(b, a, tolerance)) else {
        return [0.0; 2];
    };
    let is_cut = [&part_a, &part_b].iter().zip([a, b]).any(|(part, whole)| part.corners() != whole.corners);
    let value = exchange_area([a, b], [&part_a, &part_b], is_cut);
    if value == 0.0 {
        return [0.0; 2];
    }
    let side = |index: usize, triangle, part| Side { index, triangle, part, covered: &covered[index] };
    let sides = [side(pair[0], a, &part_a), side(pair[1], b, &part_b)];
    visible_part(blockers, sides, value, tolerance, work)
}

/// The part of a triangle that is seen from the front of another one.
fn in_front(triangle: &Triangle, other: &Triangle, tolerance: f64) -> Option<Polygon> {
    let front = other.front();
    // Most pairs are decided by the distance of the centre.
    if front.height(triangle.centre) <= -triangle.radius {
        return None;
    }
    let [inside, _] = Polygon::new(&triangle.corners).cut(&front, tolerance);
    inside
}

/// A mesh as seen from a point close to the enclosure.
struct Shape<'m> {
    mesh: &'m Mesh,
    origin: Vector,
    tolerance: f64,
}

impl Shape<'_> {
    /// Flat triangles between the nodes of a face: one if its edges are straight, otherwise four.
    fn flat(&self, face: Face) -> Vec<Triangle> {
        let nodes: Vec<Vector> =
            self.mesh.face_nodes(face).map(|node| minus(self.mesh.nodes()[node], self.origin)).collect();
        // Nodes in the middle of the edges 0-1, 1-2 and 0-2.
        let is_straight = |(&middle, [from, to]): (&Vector, [usize; 2])| {
            let (way, edge) = (minus(middle, nodes[from]), minus(nodes[to], nodes[from]));
            length(cross(way, edge)) <= self.tolerance * length(edge)
        };
        let corners: &[[usize; 3]] = if nodes[3..].iter().zip([[0, 1], [1, 2], [0, 2]]).all(is_straight) {
            &[[0, 1, 2]]
        } else {
            &[[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]
        };
        corners.iter().map(|corners| Triangle::new(corners.map(|corner| nodes[corner]))).collect()
    }

    /// All outer faces of the mesh. The triangles of face `i` of the enclosure start at `first[i]`.
    fn outer(&self, faces: &[Face], first: &[usize]) -> Vec<Blocker> {
        let corners = match self.mesh.elements() {
            Elements::Tet4(_) => TET4_FACES,
            Elements::Tet10(_) => TET10_FACES.map(|[a, b, c, ..]| [a, b, c]),
        };
        let mut outer: HashMap<[usize; 3], Option<Face>> = HashMap::new();
        for element in 0..self.mesh.elements().len() {
            let nodes = self.mesh.elements().nodes(element);
            for (local, corners) in corners.iter().enumerate() {
                let mut key = corners.map(|corner| nodes[corner]);
                key.sort_unstable();
                // The second element at a face closes it.
                outer.entry(key).and_modify(|face| *face = None).or_insert(Some(Face { element, local }));
            }
        }
        let mut outer: Vec<Face> = outer.into_values().flatten().collect();
        outer.sort_unstable_by_key(|face| (face.element, face.local));

        let key = |face: &Face| (face.element, face.local);
        let indices: HashMap<_, _> = faces.iter().map(key).zip(first).collect();
        let flat = |face: &Face| {
            let first = indices.get(&key(face));
            let blocker = |(part, triangle)| Blocker { triangle, index: first.map(|&&first| first + part) };
            self.flat(*face).into_iter().enumerate().map(blocker).collect::<Vec<_>>()
        };
        outer.par_iter().flat_map_iter(flat).collect()
    }

    /// Those faces that can be between two of the `triangles`.
    fn blockers(&self, outer: Vec<Blocker>, triangles: &[Triangle]) -> Vec<Blocker> {
        // A wall that has all triangles on one side is between none of them.
        let is_between = |blocker: &Blocker| {
            let front = blocker.triangle.front();
            let mut sides = [false; 2];
            triangles.iter().flat_map(|triangle| triangle.corners).any(|x| {
                let height = front.height(x);
                sides[0] |= height > self.tolerance;
                sides[1] |= height < -self.tolerance;
                sides == [true; 2]
            })
        };
        outer.into_par_iter().filter(is_between).collect()
    }
}

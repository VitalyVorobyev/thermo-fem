//! View factors between surfaces that see each other through empty space (book chapter "Radiation between surfaces").

mod geometry;
mod shadow;

use std::collections::{BTreeMap, HashMap};

use rayon::prelude::*;

use crate::element::{TET4_FACES, TET10_FACES};
use crate::mesh::{Elements, Face, Mesh};
use geometry::{Polygon, Triangle, Vector, exchange_area};
use shadow::{Blocker, Blockers, Side, Work, visible_share};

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
/// The surfaces are opaque and radiate the same in all directions. All outer faces of the mesh can block the view, whether they belong to the surfaces or not. A face with six nodes counts as
/// four flat triangles between them.
///
/// The factors are not corrected: in an enclosure without an opening, those of a face add up to 1 only up to the [deficit](Self::largest_deficit).
#[derive(Debug, Clone)]
pub struct ViewFactors {
    /// Name and range of faces of every surface.
    surfaces: BTreeMap<String, std::ops::Range<usize>>,
    /// Area in m² of every face, that of its flat triangles.
    areas: Vec<f64>,
    /// `A_i F_ij` in m² for `j <= i`, row by row. It is the same from both sides.
    exchange: Vec<f64>,
}

impl ViewFactors {
    /// Calculates the factors between all faces of `surfaces`.
    ///
    /// Time and memory grow with the square of the number of faces: 10 000 need 0.4 GB.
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
        let origin = faces
            .first()
            .and_then(|&face| mesh.face_nodes(face).next())
            .map_or([0.0; 3], |node| mesh.nodes()[node]);
        let triangles: Vec<Vec<Triangle>> = faces.iter().map(|&face| flat(mesh, face, origin)).collect();
        let parts = triangles.first().map_or(1, Vec::len);
        let triangles = triangles.concat();
        let size = triangles
            .iter()
            .flat_map(|triangle| triangle.corners)
            .flatten()
            .fold(0.0, |size: f64, x| size.max(x.abs()));
        let distance = origin.iter().fold(0.0, |size: f64, x| size.max(x.abs()));
        let tolerance = TOLERANCE * size + 8.0 * f64::EPSILON * distance;
        let blockers = Blockers::new(blockers(mesh, origin, &faces, &triangles, tolerance));

        let mut exchange = vec![0.0; faces.len() * (faces.len() + 1) / 2];
        let mut rest = exchange.as_mut_slice();
        let mut rows = Vec::with_capacity(faces.len());
        for row in 0..faces.len() {
            let (own, later) = rest.split_at_mut(row + 1);
            rows.push(own);
            rest = later;
        }
        rows.into_par_iter().enumerate().with_max_len(1).for_each_init(
            Work::default,
            |work, (row, values)| {
                for (column, value) in values.iter_mut().enumerate() {
                    for i in row * parts..(row + 1) * parts {
                        for j in column * parts..(column + 1) * parts {
                            *value += between([i, j], &triangles, &blockers, tolerance, work);
                        }
                    }
                }
            },
        );
        let area = |face: &[Triangle]| face.iter().map(|triangle| triangle.area).sum();
        let areas = triangles.chunks(parts).map(area).collect();
        Ok(Self { surfaces: ranges, areas, exchange })
    }

    /// Number of faces of all surfaces.
    pub fn face_count(&self) -> usize {
        self.areas.len()
    }

    /// Share of the radiation that leaves the surface `from` and arrives at the surface `to` without being reflected before, if `from` has the same temperature everywhere. Without a
    /// surface of one of the names, nothing.
    pub fn between(&self, from: &str, to: &str) -> Option<f64> {
        let (rows, columns) = (self.surfaces.get(from)?, self.surfaces.get(to)?);
        let pairs = rows.clone().flat_map(|i| columns.clone().map(move |j| self.exchange_area(i, j)));
        Some(pairs.sum::<f64>() / self.areas[rows.clone()].iter().sum::<f64>())
    }

    /// Share of the radiation that leaves the surface `from` and arrives at none of the surfaces. In an enclosure without an opening, this is the error of the sum of its factors.
    pub fn to_surroundings(&self, from: &str) -> Option<f64> {
        let rows = self.surfaces.get(from)?;
        let arriving: f64 = rows
            .clone()
            .flat_map(|i| (0..self.face_count()).map(move |j| (i, j)))
            .map(|(i, j)| self.exchange_area(i, j))
            .sum();
        Some(1.0 - arriving / self.areas[rows.clone()].iter().sum::<f64>())
    }

    /// Largest difference between 1 and the sum of the factors of a face. In an enclosure without an opening, it shows how accurate the factors are.
    pub fn largest_deficit(&self) -> f64 {
        let deficit = |(i, area): (usize, &f64)| {
            let sum: f64 = (0..self.face_count()).map(|j| self.exchange_area(i, j)).sum();
            (1.0 - sum / area).abs()
        };
        self.areas.iter().enumerate().map(deficit).fold(0.0, f64::max)
    }

    /// `A_i F_ij = A_j F_ji` in m².
    fn exchange_area(&self, i: usize, j: usize) -> f64 {
        let (row, column) = (i.max(j), i.min(j));
        self.exchange[row * (row + 1) / 2 + column]
    }
}

/// `A F` in m² between two flat triangles.
fn between<'b>(
    pair: [usize; 2],
    triangles: &[Triangle],
    blockers: &'b Blockers,
    tolerance: f64,
    work: &mut Work<'b>,
) -> f64 {
    let [a, b] = pair.map(|index| &triangles[index]);
    let (Some(part_a), Some(part_b)) = (in_front(a, b, tolerance), in_front(b, a, tolerance)) else {
        return 0.0;
    };
    let is_cut = [&part_a, &part_b].iter().zip([a, b]).any(|(part, whole)| part.corners() != whole.corners);
    let value = exchange_area([a, b], [&part_a, &part_b], is_cut);
    if value == 0.0 {
        return 0.0;
    }
    let side = |index, triangle, part| Side { index, triangle, part };
    let sides = [side(pair[0], a, &part_a), side(pair[1], b, &part_b)];
    value * visible_share(blockers, sides, value, tolerance, work)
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

/// Flat triangles between the nodes of a face, relative to `origin`.
fn flat(mesh: &Mesh, face: Face, origin: Vector) -> Vec<Triangle> {
    let nodes: Vec<Vector> = mesh
        .face_nodes(face)
        .map(|node| std::array::from_fn(|i| mesh.nodes()[node][i] - origin[i]))
        .collect();
    let corners: &[[usize; 3]] =
        if nodes.len() == 3 { &[[0, 1, 2]] } else { &[[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]] };
    corners.iter().map(|corners| Triangle::new(corners.map(|corner| nodes[corner]))).collect()
}

/// All outer faces of the mesh that can be between two of the `triangles`, which are the flat parts of `faces`.
fn blockers(
    mesh: &Mesh,
    origin: Vector,
    faces: &[Face],
    triangles: &[Triangle],
    tolerance: f64,
) -> Vec<Blocker> {
    let corners = match mesh.elements() {
        Elements::Tet4(_) => TET4_FACES,
        Elements::Tet10(_) => TET10_FACES.map(|[a, b, c, ..]| [a, b, c]),
    };
    let mut outer: HashMap<[usize; 3], Option<Face>> = HashMap::new();
    for element in 0..mesh.elements().len() {
        let nodes = mesh.elements().nodes(element);
        for (local, corners) in corners.iter().enumerate() {
            let mut key = corners.map(|corner| nodes[corner]);
            key.sort_unstable();
            // The second element at a face closes it.
            outer.entry(key).and_modify(|face| *face = None).or_insert(Some(Face { element, local }));
        }
    }
    let mut outer: Vec<Face> = outer.into_values().flatten().collect();
    outer.sort_unstable_by_key(|face| (face.element, face.local));

    let parts = triangles.len() / faces.len();
    let indices: HashMap<(usize, usize), usize> =
        faces.iter().enumerate().map(|(index, face)| ((face.element, face.local), index * parts)).collect();
    let flat = |face: &Face| {
        let first = indices.get(&(face.element, face.local));
        let blocker = |(part, triangle)| Blocker { triangle, index: first.map(|first| first + part) };
        flat(mesh, *face, origin).into_iter().enumerate().map(blocker).collect::<Vec<_>>()
    };
    // A wall that has all triangles on one side is between none of them.
    let is_between = |blocker: &Blocker| {
        let front = blocker.triangle.front();
        let mut sides = [false; 2];
        triangles.iter().flat_map(|triangle| triangle.corners).any(|x| {
            let height = front.height(x);
            sides[0] |= height > tolerance;
            sides[1] |= height < -tolerance;
            sides == [true; 2]
        })
    };
    outer.par_iter().flat_map_iter(flat).filter(is_between).collect()
}

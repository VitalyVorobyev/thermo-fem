//! Seats on which parts slide without friction (book chapter "Joints that give way", section "Curved seats").
//!
//! The facets of a mesh approximate a curved seat, so a round one seems to hold a little the motions that it leaves free. Where the normals of facets differ at their common
//! corners, the surface is smooth, and the difference measures how far the normals of the mesh are in doubt.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::convert::Infallible;

use rayon::prelude::*;

use super::add;
use super::motion::{Groups, cross};
use crate::element::{ReferenceElement, TET4_FACES, Tri3, Tri6, map_surface};
use crate::integrate::{self, dot, face_array, length};
use crate::mesh::{Elements, Face, Facet, Mesh};

/// Cosine of the largest angle between the normals of facets that approximate one smooth surface, 55 degrees. At larger ones, they meet at an edge, such as those of a hexagon.
const SMOOTH: f64 = 0.574;

/// The same between a facet and a face beside the seats, 40 degrees. A conical hole often ends at a flat face, which says nothing about the cone.
const SMOOTH_BESIDE: f64 = 0.766;

/// Largest difference between unit normals that still belong to one plane. Coordinates may be rounded to a few decimals.
const PLANE: f64 = 1e-4;

/// Angles around a corner from which on it counts as surrounded by smooth facets, 300 degrees. At a border they add up to 180, at a corner of a face to 270.
const SURROUNDED: f64 = 5.2;

/// Number of facets from which on a smooth surface is judged on its own. Single facets of a round seat can seem to hold what the whole seat leaves free.
pub(super) const MANY: usize = 8;

/// Largest sine of the angle between a facet and the real surface that is assumed where the mesh does not show it.
const STEEPEST: f64 = 0.46;

/// Smallest ratio between the mean square of the displacement along the normals of the seat and that along the kinks between its facets, for which the seat holds a motion.
///
/// With these limits, a free motion passed in 3 of about 38 600 random shafts and balls on pads, with 10 to 40 facets around the axis.
fn least_hold(mesh: &Mesh) -> f64 {
    match mesh.elements() {
        Elements::Tet4(_) => 1.5,
        Elements::Tet10(_) => 3.0,
    }
}

/// Differences at the corners of a facet between the normal of the smooth surface and that of the facet.
type Kinks = [[f64; 3]; 3];

/// Shape of a seat at one of its facets.
#[derive(Clone)]
pub(super) enum Shape {
    /// Part of a flat face with this unit normal, up to its sign.
    Flat([f64; 3]),
    /// Part of a smooth surface.
    Curved(Curve),
}

/// A facet of a smooth surface.
#[derive(Clone)]
pub(super) struct Curve {
    /// Number of the surface.
    pub patch: usize,
    /// Whether smooth facets surround one of its corners.
    pub is_surrounded: bool,
    kinks: Kinks,
    /// Vectors by which the normal may be wrong, with the area in m² that they count for.
    doubts: Vec<([f64; 3], f64)>,
}

/// A facet as the mesh has it.
struct Found {
    normals: [[f64; 3]; 3],
    kinks: Kinks,
    /// For each corner, whether smooth facets surround it.
    is_surrounded: [bool; 3],
    /// See [`tilts`].
    tilts: Vec<[f64; 3]>,
}

/// An outer face at a corner.
struct Neighbour {
    normal: [f64; 3],
    angle: f64,
    /// Smallest cosine of the angle to a facet with which it forms one smooth surface.
    limit: f64,
    face: Face,
}

/// A direction in which a seat can hold a motion at a point, or in which its mesh leaves this in doubt.
pub(super) struct Direction {
    pub at: [f64; 3],
    pub along: [f64; 3],
    /// Area in m² that it counts for.
    pub weight: f64,
}

/// The shape of every facet of all seats.
pub(super) fn shapes(mesh: &Mesh, owners: &[usize], facets: &[Facet]) -> Vec<Shape> {
    let corners =
        |Face { element, local }| TET4_FACES[local].map(|i| owners[mesh.elements().nodes(element)[i]]);
    let sides = |facet: &Facet| [Some(facet.face), facet.opposite].into_iter().flatten();
    let on_seats: BTreeSet<usize> = facets.iter().flat_map(sides).flat_map(corners).collect();
    let seats: HashSet<_> = facets.iter().flat_map(sides).map(|face| (face.element, face.local)).collect();

    // The outer faces of the parts show the shape of a seat also where its other side ends.
    let mut faces: Vec<_> = (0..mesh.elements().len())
        .into_par_iter()
        .flat_map_iter(|element| (0..4).map(move |local| Face { element, local }))
        .filter(|&face| corners(face).iter().any(|corner| on_seats.contains(corner)))
        .map(|face| {
            let mut key = corners(face);
            key.sort_unstable();
            (key, face.element, face.local)
        })
        .collect();
    faces.par_sort_unstable();
    let mut around: BTreeMap<usize, Vec<Neighbour>> = BTreeMap::new();
    for same in faces.chunk_by(|a, b| a.0 == b.0) {
        let &[(_, element, local)] = same else { continue };
        let face = Face { element, local };
        let limit = if seats.contains(&(element, local)) { SMOOTH } else { SMOOTH_BESIDE };
        for ((corner, normal), angle) in
            corners(face).into_iter().zip(corner_normals(mesh, face)).zip(corner_angles(mesh, face))
        {
            if on_seats.contains(&corner) {
                around.entry(corner).or_default().push(Neighbour { normal, angle, limit, face });
            }
        }
    }

    // At each corner of a facet the nodes of both sides, with the sign that the outward normals there have for this facet.
    let nodes_at = |facet: &Facet, i: usize| {
        let second = mesh.opposite_nodes(*facet).and_then(|nodes| nodes.get(i).map(|&node| owners[node]));
        [(Some(corners(facet.face)[i]), 1.0), (second, -1.0)]
            .into_iter()
            .filter_map(|(corner, sign)| Some((corner?, sign)))
    };
    let of_facet = |facet: &Facet| {
        let normals = corner_normals(mesh, facet.face);
        let mut is_surrounded = [false; 3];
        // Nodes of the smooth facets around the corners.
        let mut beside = BTreeSet::new();
        let kinks: Kinks = std::array::from_fn(|i| {
            let own = normals[i];
            let mut mean = [0.0; 3];
            for (corner, sign) in nodes_at(facet, i) {
                let mut angles = 0.0;
                for Neighbour { normal, angle, limit, face } in around.get(&corner).into_iter().flatten() {
                    let normal = normal.map(|n| sign * n);
                    if dot(normal, own) >= *limit {
                        add(&mut mean, normal.map(|n| angle * n));
                        angles += angle;
                        beside.extend(mesh.face_nodes(*face).map(|node| owners[node]));
                    }
                }
                is_surrounded[i] |= angles > SURROUNDED;
            }
            let size = length(mean);
            if size > 0.0 { difference(mean.map(|m| m / size), own) } else { [0.0; 3] }
        });
        Found { normals, kinks, is_surrounded, tilts: tilts(mesh, facet.face, &beside) }
    };
    let found: Vec<_> = facets.par_iter().map(of_facet).collect();

    // Facets with `is_member` that meet at a corner, with normals there that `is_joined` accepts, get the same number.
    let connect = |is_member: &dyn Fn(usize) -> bool, is_joined: &dyn Fn([f64; 3], [f64; 3]) -> bool| {
        let mut groups = Groups::new(facets.len());
        let mut at_corner: BTreeMap<usize, Vec<(usize, [f64; 3])>> = BTreeMap::new();
        for (index, facet) in facets.iter().enumerate().filter(|(index, _)| is_member(*index)) {
            for (i, own) in found[index].normals.iter().enumerate() {
                for (corner, sign) in nodes_at(facet, i) {
                    let own = own.map(|n| sign * n);
                    let others = at_corner.entry(corner).or_default();
                    let joined = others.iter().filter(|(_, normal)| is_joined(*normal, own));
                    joined.for_each(|&(other, _)| groups.join(index, other));
                    others.push((index, own));
                }
            }
        }
        (0..facets.len()).map(|index| groups.find(index)).collect::<Vec<_>>()
    };
    let is_plane = |a: [f64; 3], b: [f64; 3]| length(difference(a, b)) < PLANE;
    let is_even = |index: usize| {
        let normals = found[index].normals;
        normals.iter().all(|&normal| is_plane(normal, normals[0]))
    };
    let faces = connect(&is_even, &is_plane);
    let mut flats: BTreeMap<usize, Flat> = BTreeMap::new();
    for (index, &first) in faces.iter().enumerate().filter(|(index, _)| is_even(*index)) {
        let normal = found[index].normals[0];
        let sign = if dot(normal, found[first].normals[0]) < 0.0 { -1.0 } else { 1.0 };
        let flat = flats.entry(first).or_default();
        flat.members.push((index, sign));
        add(&mut flat.normal, normal.map(|n| sign * n));
    }
    for flat in flats.values_mut() {
        let size = length(flat.normal);
        flat.normal = flat.normal.map(|n| n / size);
    }
    // A fine mesh of a gently curved seat looks flat from facet to facet, so each is compared with the whole face.
    let is_level = |flat: &Flat| {
        let of_member = |&(index, sign): &(usize, f64)| found[index].normals[0].map(|n: f64| sign * n);
        flat.members.iter().all(|member| is_plane(of_member(member), flat.normal))
    };
    let (flats, bent): (Vec<_>, Vec<_>) = flats.into_values().partition(is_level);
    let single =
        |(index, _): (usize, f64)| Flat { members: vec![(index, 1.0)], normal: found[index].normals[0] };
    let flats = flats.into_iter().chain(bent.into_iter().flat_map(|flat| flat.members).map(single));

    let patches = connect(&|_| true, &|a, b| dot(a, b) >= SMOOTH);
    let mut sizes = vec![0; facets.len()];
    patches.iter().for_each(|&patch| sizes[patch] += 1);
    let curve = |index: usize, doubts| {
        let Found { kinks, is_surrounded, .. } = &found[index];
        Shape::Curved(Curve {
            patch: patches[index],
            is_surrounded: is_surrounded.contains(&true),
            kinks: *kinks,
            doubts,
        })
    };

    // Facets that are curved themselves.
    let bent = |index: usize| {
        let Found { kinks, tilts, .. } = &found[index];
        let area = area(mesh, &facets[index]);
        let share = area / tilts.len().max(1) as f64;
        let tilts = tilts.iter().map(|&tilt| (tilt, share));
        curve(index, kinks.iter().map(|&kink| (kink, area)).chain(tilts).collect())
    };
    let mut shapes: Vec<Option<Shape>> =
        (0..facets.len()).map(|index| (!is_even(index)).then(|| bent(index))).collect();
    for Flat { members, normal } in flats {
        let kinks_of =
            |&(index, _): &(usize, f64)| found[index].kinks.into_iter().map(move |kink| (index, kink));
        let largest = members.iter().flat_map(kinks_of).map(|(_, kink)| length(kink)).fold(0.0, f64::max);
        let is_alone = sizes[patches[members[0].0]] == members.len();
        if is_alone && largest < PLANE {
            members.iter().for_each(|&(index, _)| shapes[index] = Some(Shape::Flat(normal)));
            continue;
        }
        // The face may be a chord of a round seat, however many facets it has. The kinks at its border count for all of it.
        let is_at_border = |(_, kink): &(usize, [f64; 3])| length(*kink) > 0.01 * largest;
        let kinks: Vec<_> = members.iter().flat_map(kinks_of).filter(is_at_border).collect();
        let whole: f64 = members.iter().map(|&(index, _)| area(mesh, &facets[index])).sum();
        let share = 3.0 * whole / kinks.len() as f64;
        let is_in_one_row = !members.iter().any(|&(index, _)| found[index].is_surrounded.contains(&true));
        let mut doubts = BTreeMap::<usize, Vec<_>>::new();
        for &(index, kink) in &kinks {
            let of_facet = doubts.entry(index).or_default();
            of_facet.push((kink, share));
            // A single row of facets does not show how the surface bends across it. This takes the same curvature as along it.
            if is_in_one_row {
                let size = length(kink);
                let along = kink.map(|k| k / size);
                let across = cross(normal, along);
                let width = |direction: [f64; 3]| {
                    let corners =
                        members.iter().flat_map(|&(index, _)| corner_positions(mesh, facets[index].face));
                    let at = corners.map(|x| dot(x, direction));
                    let (low, high) =
                        at.fold((f64::MAX, f64::MIN), |(low, high), at| (low.min(at), high.max(at)));
                    high - low
                };
                let size = (size * width(across) / width(along)).min(STEEPEST);
                of_facet.push((across.map(|a| size * a), share));
            }
        }
        for (index, _) in members {
            shapes[index] = Some(curve(index, doubts.remove(&index).unwrap_or_default()));
        }
    }
    shapes
        .into_iter()
        .zip(&found)
        .map(|(shape, found)| shape.unwrap_or(Shape::Flat(found.normals[0])))
        .collect()
}

/// Facets in one plane that are connected.
#[derive(Default)]
struct Flat {
    /// Indices, and the signs that turn the normals of all to the same side.
    members: Vec<(usize, f64)>,
    normal: [f64; 3],
}

/// The directions in which a curved facet holds motions, and those in which this is in doubt, weighted such that it holds a motion if the
/// sum of squares of its displacements along the former is larger than along the latter.
pub(super) fn directions(mesh: &Mesh, facet: &Facet, curve: &Curve) -> (Vec<Direction>, Vec<Direction>) {
    let (mut holds, mut doubts) = (Vec::new(), Vec::new());
    let face = facet.face;
    let whole = area(mesh, facet);
    let Ok(()) = integrate::over_facets(mesh, std::slice::from_ref(facet), |point, area| {
        let (at, weight) = (point.position, point.measure);
        let mut along = area.map(|a| a / weight);
        for (corner, kink) in TET4_FACES[face.local].into_iter().zip(curve.kinks) {
            add(&mut along, kink.map(|k| point.barycentric[corner] * k));
        }
        holds.push(Direction { at, along, weight });
        // At the same points as the hold: where the facet itself leaves a motion free, the kinks that are interpolated above cannot hold more than they leave in doubt.
        for &(along, area) in &curve.doubts {
            doubts.push(Direction { at, along, weight: least_hold(mesh) * area * weight / whole });
        }
        Ok::<_, Infallible>(())
    });
    (holds, doubts)
}

fn difference(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}

/// Area of a facet in m².
fn area(mesh: &Mesh, facet: &Facet) -> f64 {
    let mut sum = 0.0;
    let Ok(()) = integrate::over_facets(mesh, std::slice::from_ref(facet), |point, _| {
        sum += point.measure;
        Ok::<_, Infallible>(())
    });
    sum
}

/// Positions of the corners of an element face in m.
fn corner_positions(mesh: &Mesh, face: Face) -> [[f64; 3]; 3] {
    let nodes = mesh.elements().nodes(face.element);
    TET4_FACES[face.local].map(|corner| mesh.nodes()[nodes[corner]])
}

/// Outward unit normals of an element face at its corners.
fn corner_normals(mesh: &Mesh, face: Face) -> [[f64; 3]; 3] {
    fn run<E: ReferenceElement<2, N>, const N: usize>(mesh: &Mesh, face: Face) -> [[f64; 3]; 3] {
        let x = face_array::<N>(mesh, face).map(|node| mesh.nodes()[node]);
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].map(|xi| {
            let area = map_surface::<E, N>(&x, xi).area_vector;
            area.map(|a| a / length(area))
        })
    }
    match mesh.elements() {
        Elements::Tet4(_) => run::<Tri3, 3>(mesh, face),
        Elements::Tet10(_) => run::<Tri6, 6>(mesh, face),
    }
}

/// Angles of the triangle between the corners of an element face.
fn corner_angles(mesh: &Mesh, face: Face) -> [f64; 3] {
    let x = corner_positions(mesh, face);
    std::array::from_fn(|i| {
        let [a, b] = [1, 2].map(|j| std::array::from_fn(|k| x[(i + j) % 3][k] - x[i][k]));
        (dot(a, b) / (length(a) * length(b))).clamp(-1.0, 1.0).acos()
    })
}

/// By how much the normal of a quadratic facet is tilted at its nodes against a smooth surface through the nodes `beside` it.
///
/// In a regular mesh, all facets of a cone or a screw thread have the same error, so that they agree with each other at all nodes. But the nodes lie on the
/// real surface. Seen from the plane of the facet, its height is fitted by a cubic polynomial, the first that a facet does not contain. The tilt is the
/// gradient of the difference between this polynomial and its interpolation by the facet.
fn tilts(mesh: &Mesh, face: Face, beside: &BTreeSet<usize>) -> Vec<[f64; 3]> {
    const TERMS: usize = 10;
    // Keeps the polynomial small where the nodes do not determine it.
    const RIDGE: f64 = 1e-9;
    let Elements::Tet10(_) = mesh.elements() else { return Vec::new() };
    let x = face_array::<6>(mesh, face).map(|node| mesh.nodes()[node]);
    let [a, b] = [1, 2].map(|i| difference(x[i], x[0]));
    let normal = cross(a, b);
    let normal = normal.map(|n| n / length(normal));
    let first = a.map(|e| e / length(a));
    let axes = [first, cross(normal, first)];
    let places = beside.iter().map(|&node| difference(mesh.nodes()[node], x[0]));
    let scale = places.clone().map(length).fold(length(a), f64::max);
    let flat = |place: [f64; 3]| axes.map(|axis| dot(place, axis) / scale);

    let terms =
        |[a, b]: [f64; 2]| [1.0, a, b, a * a, a * b, b * b, a * a * a, a * a * b, a * b * b, b * b * b];
    let mut matrix = [[0.0; TERMS]; TERMS];
    let mut right = [0.0; TERMS];
    for place in places {
        let row = terms(flat(place));
        for (i, a) in row.iter().enumerate() {
            right[i] += a * dot(place, normal) / scale;
            matrix[i].iter_mut().zip(row).for_each(|(sum, b)| *sum += a * b);
        }
    }
    (0..TERMS).for_each(|i| matrix[i][i] += RIDGE * matrix[0][0]);
    // Elimination without pivots, as the matrix is positive definite.
    for i in 0..TERMS {
        for j in i + 1..TERMS {
            let factor = matrix[j][i] / matrix[i][i];
            (i..TERMS).for_each(|k| matrix[j][k] -= factor * matrix[i][k]);
            right[j] -= factor * right[i];
        }
    }
    for i in (0..TERMS).rev() {
        let known: f64 = (i + 1..TERMS).map(|k| matrix[i][k] * right[k]).sum();
        right[i] = (right[i] - known) / matrix[i][i];
    }
    let fit = right;

    let own = x.map(|node| flat(difference(node, x[0])));
    let height = |place: [f64; 2]| -> f64 { terms(place).iter().zip(&fit).map(|(a, b)| a * b).sum() };
    let slope = |[a, b]: [f64; 2]| {
        let by_a = [0.0, 1.0, 0.0, 2.0 * a, b, 0.0, 3.0 * a * a, 2.0 * a * b, b * b, 0.0];
        let by_b = [0.0, 0.0, 1.0, 0.0, a, 2.0 * b, 0.0, a * a, 2.0 * a * b, 3.0 * b * b];
        [by_a, by_b].map(|terms| terms.iter().zip(&fit).map(|(a, b)| a * b).sum::<f64>())
    };
    let heights = own.map(height);
    let at_node = |i: usize| {
        let gradients =
            <Tri6 as ReferenceElement<2, 6>>::gradients(<Tri6 as ReferenceElement<2, 6>>::NODES[i]);
        // Derivatives of the place and of the interpolated height by the reference coordinates.
        let mut by = [[0.0; 3]; 2];
        for ((gradient, place), height) in gradients.iter().zip(own).zip(heights) {
            for (by, slope) in by.iter_mut().zip(gradient) {
                by.iter_mut()
                    .zip([place[0], place[1], height])
                    .for_each(|(sum, value)| *sum += slope * value);
            }
        }
        let [[a, b, u], [c, d, v]] = by;
        let determinant = a * d - b * c;
        let interpolated = [(d * u - b * v) / determinant, (a * v - c * u) / determinant];
        let real = slope(own[i]);
        let tilt = [interpolated[0] - real[0], interpolated[1] - real[1]];
        std::array::from_fn(|k| tilt[0] * axes[0][k] + tilt[1] * axes[1][k])
    };
    (0..6).map(at_node).collect()
}

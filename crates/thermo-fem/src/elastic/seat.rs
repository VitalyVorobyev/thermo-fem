//! Seats on which parts slide without friction (book chapter "Joints that give way", section "Curved seats").
//!
//! The facets of a mesh approximate a curved seat, so a round one seems to hold a little the motions that it leaves free. Where the normals of facets differ at their common
//! corners, the surface is smooth, and the difference measures how far the normals of the mesh are in doubt.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::convert::Infallible;
use std::f64::consts::PI;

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
    /// The same differences as in `kinks` at the middles of the edges of a quadratic facet.
    middles: Vec<[f64; 3]>,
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
    // Corners, and for quadratic elements also the middles of the edges.
    let points = |face: Face| mesh.face_nodes(face).map(|node| owners[node]).collect::<Vec<_>>();
    let on_seats: BTreeSet<usize> = facets.iter().flat_map(sides).flat_map(points).collect();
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
    let mut around: BTreeMap<usize, Vec<([f64; 3], f64, f64)>> = BTreeMap::new();
    for same in faces.chunk_by(|a, b| a.0 == b.0) {
        let &[(_, element, local)] = same else { continue };
        let face = Face { element, local };
        let limit = if seats.contains(&(element, local)) { SMOOTH } else { SMOOTH_BESIDE };
        for ((point, normal), angle) in
            points(face).into_iter().zip(normals(mesh, face)).zip(angles(mesh, face))
        {
            if on_seats.contains(&point) {
                around.entry(point).or_default().push((normal, angle, limit));
            }
        }
    }

    // At each corner or middle of a facet the nodes of both sides, with the sign that the outward normals there have for this facet.
    let nodes_at = |facet: &Facet, i: usize| {
        let first = mesh.face_nodes(facet.face).nth(i).map(|node| owners[node]);
        let second = mesh.opposite_nodes(*facet).and_then(|nodes| nodes.get(i).map(|&node| owners[node]));
        [(first, 1.0), (second, -1.0)].into_iter().filter_map(|(node, sign)| Some((node?, sign)))
    };
    let of_facet = |facet: &Facet| {
        let normals = normals(mesh, facet.face);
        // The difference to the mean of the smooth facets around the point, and the largest sum of their angles on one side.
        let kink = |i: usize| {
            let own = normals[i];
            let (mut mean, mut largest) = ([0.0; 3], 0.0_f64);
            for (node, sign) in nodes_at(facet, i) {
                let mut angles = 0.0;
                for (normal, angle, limit) in around.get(&node).into_iter().flatten() {
                    let normal = normal.map(|n| sign * n);
                    if dot(normal, own) >= *limit {
                        add(&mut mean, normal.map(|n| angle * n));
                        angles += angle;
                    }
                }
                largest = largest.max(angles);
            }
            let size = length(mean);
            let kink = if size > 0.0 { difference(mean.map(|m| m / size), own) } else { [0.0; 3] };
            (kink, largest)
        };
        let corners = [0, 1, 2].map(kink);
        Found {
            normals: [normals[0], normals[1], normals[2]],
            kinks: corners.map(|(kink, _)| kink),
            is_surrounded: corners.map(|(_, angles)| angles > SURROUNDED),
            middles: (3..normals.len()).map(|i| kink(i).0).collect(),
        }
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

    // Facets that are curved themselves. Without neighbours around a corner, the angle between the corners tells how far the normal may be wrong: for
    // half an arc of the angle a, a parabola has an error of about a³ / 4 at its ends. This takes twice as much, for irregular facets.
    let bent = |index: usize| {
        let Found { normals, kinks, is_surrounded, middles } = &found[index];
        let area = area(mesh, &facets[index]);
        let centre = [0, 1, 2].map(|k| normals.iter().map(|n| n[k]).sum::<f64>() / 3.0);
        let at_border = |i: usize| {
            let bend = difference(normals[i], centre);
            bend.map(|b| 0.5 * dot(bend, bend) * b)
        };
        let border = (0..3).filter(|&i| !is_surrounded[i]).map(at_border);
        // In a regular mesh, facets can agree at their corners, although their normals are wrong in between.
        let all = kinks.iter().chain(middles).copied().chain(border).chain(missing_cubics(
            mesh,
            facets[index].face,
            normals,
        ));
        curve(index, all.map(|doubt| (doubt, area)).collect())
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

/// Outward unit normals of an element face at its nodes.
fn normals(mesh: &Mesh, face: Face) -> Vec<[f64; 3]> {
    fn run<E: ReferenceElement<2, N>, const N: usize>(mesh: &Mesh, face: Face) -> Vec<[f64; 3]> {
        let x = face_array::<N>(mesh, face).map(|node| mesh.nodes()[node]);
        let nodes = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]];
        let normal = |&xi: &[f64; 2]| {
            let area = map_surface::<E, N>(&x, xi).area_vector;
            area.map(|a| a / length(area))
        };
        nodes[..N].iter().map(normal).collect()
    }
    match mesh.elements() {
        Elements::Tet4(_) => run::<Tri3, 3>(mesh, face),
        Elements::Tet10(_) => run::<Tri6, 6>(mesh, face),
    }
}

/// By how much the normal of a quadratic facet can be wrong along each edge, because the edge has no cubic term. In a regular
/// mesh of a helical face, all facets have the same error, so that they agree with each other.
///
/// Along an edge `x(u)` with `u` from -1 to 1, interpolation leaves out `x‴ (u³ - u)/6`. This tilts the normal `n` along the edge by up to
/// `x‴·n / (3 |x′|)`. On the surface `x′·n = 0`, so that `x‴·n = -2 x″·n′ - x′·n″`. The first term is known here and gives the size.
fn missing_cubics(mesh: &Mesh, face: Face, normals: &[[f64; 3]; 3]) -> Vec<[f64; 3]> {
    let Elements::Tet10(_) = mesh.elements() else { return Vec::new() };
    let x = face_array::<6>(mesh, face).map(|node| mesh.nodes()[node]);
    let of_edge = |i: usize| {
        let j = (i + 1) % 3;
        let half = difference(x[j], x[i]).map(|d| 0.5 * d);
        let second: [f64; 3] = std::array::from_fn(|k| x[i][k] + x[j][k] - 2.0 * x[3 + i][k]);
        let turn = difference(normals[j], normals[i]).map(|d| 0.5 * d);
        let size = 2.0 * dot(second, turn) / (3.0 * dot(half, half));
        half.map(|h| size * h)
    };
    (0..3).map(of_edge).collect()
}

/// Angles of an element face at its corners, as a triangle, and at the middles of its edges.
fn angles(mesh: &Mesh, face: Face) -> [f64; 6] {
    let x = corner_positions(mesh, face);
    std::array::from_fn(|i| {
        if i >= 3 {
            return PI;
        }
        let [a, b] = [1, 2].map(|j| difference(x[(i + j) % 3], x[i]));
        (dot(a, b) / (length(a) * length(b))).clamp(-1.0, 1.0).acos()
    })
}

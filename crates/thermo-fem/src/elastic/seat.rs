//! Seats on which parts slide without friction (book chapter "Joints that give way", section "Curved seats").
//!
//! The facets of a mesh approximate a curved seat, so a round one seems to hold a little the motions that it leaves free. Where the normals of facets differ at their common
//! corners, the surface is smooth, and the difference measures how far the normals of the mesh are in doubt.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use rayon::prelude::*;

use super::add;
use super::motion::Groups;
use crate::element::{ReferenceElement, TET4_FACES, Tri3, Tri6, map_surface};
use crate::integrate::{self, dot, face_array, length};
use crate::mesh::{Elements, Face, Facet, Mesh};

/// Cosine of the largest angle between the normals of facets that approximate one smooth surface, 55 degrees. At larger ones, they meet at an edge, such as those of a hexagon.
const SMOOTH: f64 = 0.574;

/// The same between a facet and a face beside the seats, 40 degrees. A conical hole often ends at a flat face, which says nothing about the cone.
const SMOOTH_BESIDE: f64 = 0.766;

/// Largest difference between unit normals that still belong to one plane. Coordinates may be rounded to a few decimals.
const PLANE: f64 = 1e-4;

/// Smallest ratio between the mean square of the displacement along the normals of the seat and that along the kinks between its facets, for which the seat holds a motion.
///
/// Measured on meshes of balls, shafts, cones and pads, regular and irregular, with at least 8 facets around the axis: at most 0.73 for motions that are free with
/// linear elements and 1.74 with quadratic ones.
fn least_hold(mesh: &Mesh) -> f64 {
    match mesh.elements() {
        Elements::Tet4(_) => 1.0,
        Elements::Tet10(_) => 2.0,
    }
}

/// Differences at the corners of a facet between the normal of the smooth surface and that of the facet.
pub(super) type Kinks = [[f64; 3]; 3];

/// Shape of a seat at one of its facets.
#[derive(Clone)]
pub(super) enum Shape {
    /// Part of a flat face with this unit normal, up to its sign.
    Flat([f64; 3]),
    /// Part of the smooth surface with the number `patch`.
    Curved { patch: usize, kinks: Kinks },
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
    let mut around: BTreeMap<usize, Vec<([f64; 3], f64, f64)>> = BTreeMap::new();
    for same in faces.chunk_by(|a, b| a.0 == b.0) {
        let &[(_, element, local)] = same else { continue };
        let face = Face { element, local };
        let limit = if seats.contains(&(element, local)) { SMOOTH } else { SMOOTH_BESIDE };
        let (normals, angles) = (corner_normals(mesh, face), corner_angles(mesh, face));
        for ((corner, normal), angle) in corners(face).into_iter().zip(normals).zip(angles) {
            if on_seats.contains(&corner) {
                around.entry(corner).or_default().push((normal, angle, limit));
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
        let kinks: Kinks = std::array::from_fn(|i| {
            let own = normals[i];
            let mut mean = [0.0; 3];
            for (corner, sign) in nodes_at(facet, i) {
                for (normal, angle, limit) in around.get(&corner).into_iter().flatten() {
                    let normal = normal.map(|n| sign * n);
                    if dot(normal, own) >= *limit {
                        add(&mut mean, normal.map(|n| angle * n));
                    }
                }
            }
            let size = length(mean);
            if size > 0.0 { std::array::from_fn(|k| mean[k] / size - own[k]) } else { [0.0; 3] }
        });
        (normals, kinks)
    };
    let found: Vec<_> = facets.par_iter().map(of_facet).collect();

    // Facets that meet smoothly at a corner, among those with `is_member`, get the same number.
    let connect = |is_member: &dyn Fn(usize) -> bool| {
        let mut groups = Groups::new(facets.len());
        let mut at_corner: BTreeMap<usize, Vec<(usize, [f64; 3])>> = BTreeMap::new();
        for (index, facet) in facets.iter().enumerate().filter(|(index, _)| is_member(*index)) {
            for (i, own) in found[index].0.iter().enumerate() {
                for (corner, sign) in nodes_at(facet, i) {
                    let own = own.map(|n| sign * n);
                    let others = at_corner.entry(corner).or_default();
                    others
                        .iter()
                        .filter(|(_, normal)| dot(*normal, own) >= SMOOTH)
                        .for_each(|&(other, _)| groups.join(index, other));
                    others.push((index, own));
                }
            }
        }
        (0..facets.len()).map(|index| groups.find(index)).collect::<Vec<_>>()
    };
    let is_plane = |a: [f64; 3], b: [f64; 3]| length(std::array::from_fn(|k| a[k] - b[k])) < PLANE;
    let is_level = |index: usize| {
        let (normals, kinks) = &found[index];
        kinks.iter().all(|&kink| length(kink) < PLANE) && normals.iter().all(|&n| is_plane(n, normals[0]))
    };
    // A fine mesh of a gently curved seat looks flat at every facet, so the whole face has to be flat.
    let levels = connect(&is_level);
    let aligned = |normal: [f64; 3], first: usize| {
        let sign = if dot(normal, found[first].0[0]) < 0.0 { -1.0 } else { 1.0 };
        normal.map(|n| sign * n)
    };
    let mut means = vec![[0.0; 3]; facets.len()];
    for (index, &first) in levels.iter().enumerate() {
        add(&mut means[first], aligned(found[index].0[0], first));
    }
    for mean in means.iter_mut().filter(|mean| length(**mean) > 0.0) {
        let size = length(*mean);
        *mean = mean.map(|n| n / size);
    }
    let mut is_flat: Vec<_> = (0..facets.len()).map(is_level).collect();
    for (index, &first) in levels.iter().enumerate() {
        if !is_plane(aligned(found[index].0[0], first), means[first]) {
            is_flat[first] = false;
        }
    }
    let is_flat: Vec<_> = (0..facets.len()).map(|index| is_level(index) && is_flat[levels[index]]).collect();
    let patches = connect(&|index| !is_flat[index]);
    let shape = |index: usize| {
        if is_flat[index] {
            Shape::Flat(means[levels[index]])
        } else {
            Shape::Curved { patch: patches[index], kinks: found[index].1 }
        }
    };
    (0..facets.len()).map(shape).collect()
}

/// The directions in which a curved facet holds motions, and those in which this is in doubt, weighted such that it holds a motion if the
/// sum of squares of its displacements along the former is larger than along the latter.
pub(super) fn directions(mesh: &Mesh, facet: &Facet, kinks: &Kinks) -> (Vec<Direction>, Vec<Direction>) {
    let mut holds = Vec::new();
    let face = facet.face;
    let Ok(()) = integrate::over_facets(mesh, std::slice::from_ref(facet), |point, area| {
        let mut along = area.map(|a| a / point.measure);
        for (corner, kink) in TET4_FACES[face.local].into_iter().zip(kinks) {
            add(&mut along, kink.map(|k| point.barycentric[corner] * k));
        }
        holds.push(Direction { at: point.position, along, weight: point.measure });
        Ok::<_, std::convert::Infallible>(())
    });
    let area: f64 = holds.iter().map(|hold| hold.weight).sum();
    let nodes = mesh.elements().nodes(face.element);
    let doubt = |(corner, &along): (usize, &[f64; 3])| {
        let at = mesh.nodes()[nodes[corner]];
        Direction { at, along, weight: least_hold(mesh) * area }
    };
    let doubts = TET4_FACES[face.local].into_iter().zip(kinks).map(doubt).collect();
    (holds, doubts)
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
    let nodes = mesh.elements().nodes(face.element);
    let x = TET4_FACES[face.local].map(|corner| mesh.nodes()[nodes[corner]]);
    std::array::from_fn(|i| {
        let [a, b] = [1, 2].map(|j| std::array::from_fn(|k| x[(i + j) % 3][k] - x[i][k]));
        (dot(a, b) / (length(a) * length(b))).clamp(-1.0, 1.0).acos()
    })
}

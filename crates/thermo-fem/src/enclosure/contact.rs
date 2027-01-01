//! Parts of faces that other parts cover.

use std::f64::consts::PI;

use super::geometry::{Plane, Polygon, Triangle, cross, minus};
use crate::element::quadrature::TRI_7;
use crate::integrate::{dot, length};

/// Number of times that a triangle is divided into four where the surface of another part cuts through it.
const MAX_DIVISIONS: usize = 4;

/// Area in m² of a face of an enclosure that lies on or inside another part, so that nothing can be seen from there. `outer` are all outer faces of the mesh.
///
/// Where flat faces lie on each other, the result is exact. Where the facets of curved faces cut through each other, a few points decide.
pub(super) fn covered_area(triangle: &Triangle, outer: &[Triangle], tolerance: f64) -> f64 {
    let front = triangle.front();
    let [a, b, c] = triangle.corners;
    let sides = [[a, b], [b, c], [c, a]].map(|[from, to]| {
        let normal = cross(triangle.normal, minus(to, from));
        let size = length(normal);
        Plane::through(from, normal.map(|value| value / size))
    });
    let mut free = vec![Polygon::new(&triangle.corners)];
    let mut is_cut = false;
    for other in outer {
        if front.height(other.centre).abs() > other.radius + tolerance
            || length(minus(other.centre, triangle.centre)) > other.radius + triangle.radius
        {
            continue;
        }
        let heights = other.corners.map(|x| front.height(x));
        if heights.iter().all(|height| height.abs() <= tolerance) {
            if dot(other.normal, triangle.normal) < 0.0 {
                free = free.iter().flat_map(|part| outside(part, other, tolerance)).collect();
            }
            continue;
        }
        if heights.iter().all(|&height| height >= -tolerance)
            || heights.iter().all(|&height| height <= tolerance)
        {
            // Another part can also end at an edge that lies in the plane.
            let mut ends = other.corners.iter().zip(heights).filter(|(_, height)| height.abs() <= tolerance);
            if let (Some((&a, _)), Some((&b, _))) = (ends.next(), ends.next()) {
                is_cut |= passes_through(&sides, a, b, tolerance);
            }
            continue;
        }
        let above =
            sides.iter().try_fold(Polygon::new(&other.corners), |part, side| part.cut(side, tolerance)[0]);
        is_cut |= above.is_some_and(|part| {
            let height = || part.corners().iter().map(|&x| front.height(x));
            height().any(|height| height > tolerance) && height().any(|height| height < -tolerance)
        });
    }
    // Just in front of the face, so that the part it belongs to is not around the point.
    let is_covered = |x: [f64; 3]| {
        let x = std::array::from_fn(|i| x[i] + 10.0 * tolerance * triangle.normal[i]);
        outer.iter().map(|face| solid_angle(face, x)).sum::<f64>() > 2.0 * PI
    };
    let remaining = free.iter().flat_map(Polygon::triangles);
    let (mut area, mut hidden) = (0.0, 0.0);
    for part in remaining {
        area += part.area;
        hidden += if is_cut {
            hidden_area(&part, &is_covered, 0)
        } else if is_covered(part.centre) {
            part.area
        } else {
            0.0
        };
    }
    (triangle.area - area + hidden).clamp(0.0, triangle.area)
}

/// Whether the line from `a` to `b` has points inside all of the planes.
fn passes_through(planes: &[Plane; 3], a: [f64; 3], b: [f64; 3], tolerance: f64) -> bool {
    let (mut first, mut last) = (0.0_f64, 1.0_f64);
    for plane in planes {
        let [start, end] = [a, b].map(|x| plane.height(x) - tolerance);
        if start <= 0.0 && end <= 0.0 {
            return false;
        }
        let crossing = start / (start - end);
        if start < 0.0 {
            first = first.max(crossing);
        } else if end < 0.0 {
            last = last.min(crossing);
        }
    }
    first < last
}

fn hidden_area(triangle: &Triangle, is_covered: &impl Fn([f64; 3]) -> bool, division: usize) -> f64 {
    let hidden = TRI_7.points.iter().filter(|point| is_covered(triangle.at(point.xi)));
    let weight: f64 = hidden.map(|point| 2.0 * point.weight).sum();
    let is_uniform = weight == 0.0 || weight > 1.0 - 1e-9;
    if division == MAX_DIVISIONS || is_uniform && division > 1 {
        return weight.min(1.0) * triangle.area;
    }
    triangle.quarters().iter().map(|part| hidden_area(part, is_covered, division + 1)).sum()
}

/// Convex parts of `part` beside `other` in the same plane.
fn outside(part: &Polygon, other: &Triangle, tolerance: f64) -> Vec<Polygon> {
    let [a, b, c] = other.corners;
    let mut kept = Vec::new();
    let mut inside = *part;
    for [from, to] in [[a, b], [b, c], [c, a]] {
        if inside.is_full() {
            return inside
                .halves()
                .iter()
                .flat_map(|half| outside(half, other, tolerance))
                .chain(kept)
                .collect();
        }
        let normal = cross(other.normal, minus(to, from));
        let size = length(normal);
        let [covered, free] = inside.cut(&Plane::through(from, normal.map(|value| value / size)), tolerance);
        kept.extend(free);
        let Some(covered) = covered else { return kept };
        inside = covered;
    }
    kept
}

/// Angle from 0 to 4π at which a triangle is seen from `x`, positive from behind. All faces around a body add up to 4π inside and to 0 outside.
fn solid_angle(triangle: &Triangle, x: [f64; 3]) -> f64 {
    let [a, b, c] = triangle.corners.map(|corner| minus(corner, x));
    let [p, q, r] = [a, b, c].map(length);
    let volume = dot(a, cross(b, c));
    2.0 * volume.atan2(p * q * r + dot(a, b) * r + dot(b, c) * p + dot(c, a) * q)
}

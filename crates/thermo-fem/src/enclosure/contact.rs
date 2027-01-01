//! Parts of faces that other parts cover.

use std::f64::consts::PI;

use super::geometry::{Plane, Polygon, Triangle, cross, minus};
use crate::integrate::{dot, length};

/// Largest number of uncovered pieces of a triangle that are integrated one by one. Otherwise, the points of the whole triangle are distributed over them, which is less accurate.
const MAX_PIECES: usize = 32;

/// Part of a flat triangle that lies on or inside other parts, so that nothing can be seen from there.
pub(super) struct Covered {
    /// In m².
    pub area: f64,
    /// The rest of the triangle in convex pieces, if something is covered and these are only a few.
    pub free: Option<Vec<Polygon>>,
    /// Covered triangles, by the planes around them.
    areas: Vec<[Plane; 3]>,
}

impl Covered {
    pub fn is_empty(&self) -> bool {
        self.areas.is_empty()
    }

    /// Whether the point `x` of the triangle is covered.
    pub fn hides(&self, x: [f64; 3]) -> bool {
        self.areas.iter().any(|planes| planes.iter().all(|plane| plane.height(x) >= 0.0))
    }
}

/// Plane that has the line in it and what is to the left of it, seen against `normal`, on its inner side.
fn left_of([from, to]: [[f64; 3]; 2], normal: [f64; 3]) -> Plane {
    let across = cross(normal, minus(to, from));
    let size = length(across);
    Plane::through(from, across.map(|value| value / size))
}

/// Planes through the edges of a triangle that have it on their inner side.
fn sides(triangle: &Triangle) -> [Plane; 3] {
    let [a, b, c] = triangle.corners;
    [[a, b], [b, c], [c, a]].map(|edge| left_of(edge, triangle.normal))
}

/// Finds the part of a face of an enclosure that lies on or inside another part. `outer` are all outer faces of the mesh.
///
/// Other faces in the same plane are taken away. Along the lines where others pass through the plane or end in it, the rest is divided, so that every piece is covered completely or not at all. A point shows which.
pub(super) fn covered(triangle: &Triangle, outer: &[Triangle], tolerance: f64) -> Covered {
    let front = triangle.front();
    let mut free = vec![Polygon::new(&triangle.corners)];
    let (mut areas, mut lines) = (Vec::new(), Vec::new());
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
                areas.push(sides(other));
            }
        } else if let Some(line) = line_in_plane(other, heights, tolerance) {
            lines.push(line);
        }
    }
    for line in &lines {
        free = free.iter().flat_map(|piece| divided(*piece, line, triangle.normal, tolerance)).collect();
    }
    // Just in front of the face, so that the part it belongs to is not around the point.
    let is_covered = |x: [f64; 3]| {
        let x = std::array::from_fn(|i| x[i] + 10.0 * tolerance * triangle.normal[i]);
        outer.iter().map(|face| solid_angle(face, x)).sum::<f64>() > 2.0 * PI
    };
    free.retain(|piece| {
        let parts = piece.triangles();
        let largest = parts.iter().max_by(|a, b| a.area.total_cmp(&b.area));
        let is_free = largest.is_some_and(|part| !is_covered(part.centre));
        if !is_free {
            areas.extend(parts.iter().map(sides));
        }
        is_free
    });
    if areas.is_empty() {
        return Covered { area: 0.0, free: None, areas };
    }
    let rest: f64 = free.iter().flat_map(Polygon::triangles).map(|part| part.area).sum();
    let free = (free.len() <= MAX_PIECES).then_some(free);
    Covered { area: (triangle.area - rest).clamp(0.0, triangle.area), free, areas }
}

/// Where a triangle that does not lie in a plane meets it, if this is more than a point. `heights` are those of its corners.
fn line_in_plane(triangle: &Triangle, heights: [f64; 3], tolerance: f64) -> Option<[[f64; 3]; 2]> {
    let corners = triangle.corners;
    let mut ends = Vec::with_capacity(3);
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        if heights[i].abs() <= tolerance {
            ends.push(corners[i]);
        } else if heights[j].abs() > tolerance && heights[i] * heights[j] < 0.0 {
            let share = heights[i] / (heights[i] - heights[j]);
            ends.push(std::array::from_fn(|k| corners[i][k] + share * (corners[j][k] - corners[i][k])));
        }
    }
    let [a, b] = ends[..] else { return None };
    (length(minus(a, b)) > tolerance).then_some([a, b])
}

/// Divides a convex polygon along a line, if the line passes through it.
fn divided(piece: Polygon, line: &[[f64; 3]; 2], normal: [f64; 3], tolerance: f64) -> Vec<Polygon> {
    let edges: Vec<_> = piece.edges().filter(|[a, b]| length(minus(*a, *b)) > tolerance).collect();
    let planes: Vec<_> = edges.iter().map(|&edge| left_of(edge, normal)).collect();
    if !passes_through(&planes, line, tolerance) {
        return vec![piece];
    }
    if piece.is_full() {
        return piece.halves().iter().flat_map(|half| divided(*half, line, normal, tolerance)).collect();
    }
    piece.cut(&left_of(*line, normal), tolerance).into_iter().flatten().collect()
}

/// Whether the line from `a` to `b` has points inside all of the planes.
fn passes_through(planes: &[Plane], [a, b]: &[[f64; 3]; 2], tolerance: f64) -> bool {
    let (mut first, mut last) = (0.0_f64, 1.0_f64);
    for plane in planes {
        let [start, end] = [a, b].map(|&x| plane.height(x) - tolerance);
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

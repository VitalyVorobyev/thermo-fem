//! Parts of faces that other parts cover.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use super::geometry::{Plane, Polygon, Triangle, between, cross, minus};
use super::shadow::Blocker;
use crate::integrate::{dot, length};

/// Part of a flat triangle that lies on or inside other parts, so that nothing can be seen from there.
pub(super) struct Covered {
    /// In m².
    pub area: f64,
    /// The rest of the triangle in convex pieces, if something is covered.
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
        self.areas.iter().any(|sides| is_inside(sides, x))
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

/// Places of two faces that are this close to each other, in tolerances, are in contact. The points that show what is covered are only one tolerance in front of a face, so that they cannot be beyond a gap that counts as open.
pub(super) const CONTACT: f64 = 10.0;

/// Sine of the angle between two faces up to which the distance between them decides about contact. For larger angles, the distance reaches [`CONTACT`] so close to the line where they meet that it makes no difference.
const PARALLEL: f64 = 1e-3;

/// Another face that is nearly parallel to a triangle and in contact with it at least in places.
struct Neighbour<'t> {
    triangle: &'t Triangle,
    sides: [Plane; 3],
    plane: Plane,
    /// Whether the two look at each other. Otherwise, they look the same way.
    is_facing: bool,
    /// Whether the other one of two flush faces has the common area.
    is_first: bool,
}

impl<'t> Neighbour<'t> {
    /// Finds out whether the face `other` touches the `triangle`, and adds the lines at which this changes. If it touches it wherever they overlap, there are none, and `true` is returned.
    ///
    /// Only the distance between the two planes at a place counts. It is the same from both sides, apart from the square of the angle between them. If one face is covered there, so is the other one, however the coordinates
    /// are rounded. The distance of corners would not do: the plane of a small triangle can be far off at the corners of a large one.
    fn new(
        triangle: &Triangle,
        (other, is_first): (&'t Triangle, bool),
        [tolerance, contact]: [f64; 2],
        lines: &mut Vec<[[f64; 3]; 2]>,
    ) -> Option<(Self, bool)> {
        let sides = sides(other);
        let mut common = Polygon::new(&triangle.corners);
        for side in &sides {
            common = common.cut(side, tolerance)[0]?;
        }
        let plane = other.front();
        let is_facing = dot(other.normal, triangle.normal) < 0.0;
        let heights = || common.corners().iter().map(|&x| plane.height(x));
        let (low, high) =
            heights().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), h| (a.min(h), b.max(h)));
        // Behind a facing one is inside its part. Between two flush faces, contact ends on both sides.
        let is_open = low > contact || !is_facing && high < -contact;
        if is_open {
            return None;
        }
        let is_whole = high <= contact && (is_facing || low >= -contact);
        if !is_whole {
            let [a, b, c] = other.corners;
            lines.extend([[a, b], [b, c], [c, a]]);
            lines.extend(level(&common, &plane, contact));
            if !is_facing {
                lines.extend(level(&common, &plane, -contact));
            }
        }
        Some((Self { triangle: other, sides, plane, is_facing, is_first }, is_whole))
    }

    /// Distance in m by which the triangle is in front of this face at `x`, if they are in contact there.
    fn height(&self, x: [f64; 3], contact: f64) -> Option<f64> {
        let height = self.plane.height(x);
        (height.abs() <= contact && is_inside(&self.sides, x)).then_some(height)
    }
}

/// Where a polygon has the `height` above a plane.
fn level(polygon: &Polygon, plane: &Plane, height: f64) -> Option<[[f64; 3]; 2]> {
    let crossing = |[a, b]: [[f64; 3]; 2]| {
        let [from, to] = [a, b].map(|x| plane.height(x) - height);
        ((from < 0.0) != (to < 0.0)).then(|| between(a, b, from / (from - to)))
    };
    let mut ends = polygon.edges().filter_map(crossing);
    Some([ends.next()?, ends.next()?])
}

/// Finds the part of triangle `index` of an enclosure that lies on or inside another part. `outer` are all outer faces of the mesh.
///
/// Where faces of two parts lie in the same plane and look the same way, only the first one counts, so that the area does not radiate twice.
///
/// The triangle is divided along the outlines of others that touch it, and along the lines where others pass through it or end in it. So every piece is covered completely or not at all, and one point shows which.
pub(super) fn covered(index: usize, triangle: &Triangle, outer: &[Blocker], tolerance: f64) -> Covered {
    let front = triangle.front();
    let contact = CONTACT * tolerance;
    let (mut neighbours, mut lines) = (Vec::new(), Vec::new());
    // Those that touch wherever they overlap, facing and flush. Their common edges divide nothing.
    let mut whole = [Vec::new(), Vec::new()];
    for Blocker { triangle: other, index: of_other } in outer {
        if *of_other == Some(index)
            || front.height(other.centre).abs() > other.radius + contact
            || length(minus(other.centre, triangle.centre)) > other.radius + triangle.radius
        {
            continue;
        }
        if length(cross(other.normal, triangle.normal)) < PARALLEL {
            let other = (other, of_other.is_some_and(|other| other < index));
            if let Some((found, is_whole)) = Neighbour::new(triangle, other, [tolerance, contact], &mut lines)
            {
                if is_whole {
                    whole[usize::from(found.is_facing)].push(found.triangle);
                }
                neighbours.push(found);
            }
        } else if let Some(line) = line_in_plane(other, other.corners.map(|x| front.height(x)), contact) {
            lines.push(line);
        }
    }
    whole.iter().for_each(|others| lines.extend(outline(others)));
    let mut free = vec![Polygon::new(&triangle.corners)];
    for line in joined(lines, contact) {
        free = free.iter().flat_map(|piece| divided(*piece, &line, triangle.normal, tolerance)).collect();
    }
    let is_covered = |x: [f64; 3]| {
        // How far flush faces are in front of this one. Beyond them, no other part can be taken for theirs.
        let mut ahead = 0.0_f64;
        for neighbour in &neighbours {
            if let Some(height) = neighbour.height(x, contact) {
                if neighbour.is_facing || neighbour.is_first {
                    return true;
                }
                ahead = ahead.max(-height);
            }
        }
        // Just in front of the face, so that the part it belongs to is not around the point.
        let x = std::array::from_fn(|i| x[i] + (ahead + tolerance) * triangle.normal[i]);
        outer.iter().map(|face| solid_angle(&face.triangle, x)).sum::<f64>() > 2.0 * PI
    };
    let mut areas = Vec::new();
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
    Covered { area: (triangle.area - rest).clamp(0.0, triangle.area), free: Some(free), areas }
}

fn is_inside(sides: &[Plane; 3], x: [f64; 3]) -> bool {
    sides.iter().all(|plane| plane.height(x) >= 0.0)
}

/// Edges that only one of the triangles has. Those of a part have the same nodes on both sides of an edge, so the coordinates are equal.
fn outline(triangles: &[&Triangle]) -> Vec<[[f64; 3]; 2]> {
    let mut edges = BTreeMap::new();
    for triangle in triangles {
        let [a, b, c] = triangle.corners;
        for edge in [[a, b], [b, c], [c, a]] {
            let mut key = edge.map(|x| x.map(f64::to_bits));
            key.sort_unstable();
            edges.entry(key).and_modify(|edge| *edge = None).or_insert(Some(edge));
        }
    }
    edges.into_values().flatten().collect()
}

/// Joins lines that continue or repeat each other, so that the mesh of a part does not matter for the number of pieces.
fn joined(mut lines: Vec<[[f64; 3]; 2]>, tolerance: f64) -> Vec<[[f64; 3]; 2]> {
    let size = |[a, b]: &[[f64; 3]; 2]| length(minus(*b, *a));
    // The longest one gives the direction most accurately.
    lines.sort_by(|a, b| size(b).total_cmp(&size(a)));
    let mut all = Vec::new();
    while let Some(&[start, end]) = lines.first() {
        let along = minus(end, start).map(|v| v / size(&[start, end]));
        let is_near = |x: &[f64; 3]| length(cross(minus(*x, start), along)) <= tolerance;
        let (same, others): (Vec<_>, Vec<_>) = lines.iter().partition(|line| line.iter().all(is_near));
        lines = others;
        let place = |line: [[f64; 3]; 2]| {
            let [a, b] = line.map(|x| (dot(minus(x, start), along), x));
            if a.0 <= b.0 { [a, b] } else { [b, a] }
        };
        let mut same: Vec<_> = same.into_iter().map(place).collect();
        same.sort_by(|a, b| a[0].0.total_cmp(&b[0].0));
        let mut joined: Vec<[(f64, [f64; 3]); 2]> = Vec::new();
        for line in same {
            match joined.last_mut() {
                Some(last) if line[0].0 <= last[1].0 + tolerance => {
                    if line[1].0 > last[1].0 {
                        last[1] = line[1];
                    }
                }
                _ => joined.push(line),
            }
        }
        all.extend(joined.into_iter().map(|line| line.map(|(_, x)| x)));
    }
    all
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

/// Angle from 0 to 4π at which a triangle is seen from `x`, positive from behind. All faces around a body add up to 4π inside and to 0 outside.
fn solid_angle(triangle: &Triangle, x: [f64; 3]) -> f64 {
    let [a, b, c] = triangle.corners.map(|corner| minus(corner, x));
    let [p, q, r] = [a, b, c].map(length);
    let volume = dot(a, cross(b, c));
    2.0 * volume.atan2(p * q * r + dot(a, b) * r + dot(b, c) * p + dot(c, a) * q)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The number of pieces must follow the shape of a part that stands on a face, not its mesh.
    #[test]
    fn pieces_below_a_fine_part() {
        let floor = Triangle::new([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let (sin, cos) = 0.45_f64.sin_cos();
        for cells in [1, 3, 20] {
            let at = |i: usize, j: usize| {
                let [x, y] = [i, j].map(|i| 0.2 * i as f64 / cells as f64);
                [0.3 + cos * x - sin * y, 0.2 + sin * x + cos * y, 0.0]
            };
            let mut outer = vec![Blocker { triangle: floor, index: Some(0) }];
            for (i, j) in (0..cells).flat_map(|i| (0..cells).map(move |j| (i, j))) {
                let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                let below = [[a, c, b], [a, d, c]].map(Triangle::new);
                outer.extend(below.map(|triangle| Blocker { triangle, index: None }));
            }
            let covered = covered(0, &floor, &outer, 1e-11);
            assert!((covered.area - 0.04).abs() < 1e-12, "{}", covered.area);
            let pieces = covered.free.map_or(0, |free| free.len());
            assert!((1..=8).contains(&pieces), "{pieces} pieces with {cells} cells");
        }
    }
}

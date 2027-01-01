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

/// Largest distance, in contact distances, of faces that can belong to one stack. Every face of a stack is in contact with the next one, but not with all.
const STACK: f64 = 8.0;

/// Another face that is nearly parallel to a triangle and close to it.
///
/// Only the distance between the planes at a place counts for contact. It is the same from both sides, apart from the square of the angle between them, so both decide alike, however the coordinates are
/// rounded. The distance of corners would not do: the plane of a small triangle can be far off at the corners of a large one.
struct Neighbour<'t> {
    triangle: &'t Triangle,
    index: Option<usize>,
    sides: [Plane; 3],
    plane: Plane,
    /// Whether the two look at each other. Otherwise, they look the same way.
    is_facing: bool,
    /// Where the two overlap.
    common: Polygon,
    /// Lowest and highest position there.
    range: [f64; 2],
}

impl<'t> Neighbour<'t> {
    /// Nothing if the two do not overlap or are farther apart than `reach`.
    fn new(
        triangle: &Triangle,
        other: &'t Triangle,
        index: Option<usize>,
        tolerance: f64,
        reach: f64,
    ) -> Option<Self> {
        let sides = sides(other);
        let common = clipped(Polygon::new(&triangle.corners), &sides, tolerance)?;
        let is_facing = dot(other.normal, triangle.normal) < 0.0;
        let mut found =
            Self { triangle: other, index, sides, plane: other.front(), is_facing, common, range: [0.0; 2] };
        let positions = common.corners().iter().map(|&x| found.position(x));
        let [low, high] =
            positions.fold([f64::INFINITY, f64::NEG_INFINITY], |[a, b], p| [a.min(p), b.max(p)]);
        found.range = [low, high];
        (low <= reach && high >= -reach).then_some(found)
    }

    /// Distance in m by which this face is in front of the triangle at `x`.
    fn position(&self, x: [f64; 3]) -> f64 {
        let height = self.plane.height(x);
        if self.is_facing { height } else { -height }
    }
}

fn clipped(polygon: Polygon, sides: &[Plane; 3], tolerance: f64) -> Option<Polygon> {
    sides.iter().try_fold(polygon, |part, side| part.cut(side, tolerance)[0])
}

/// Where a linear function has the `value` in a polygon.
fn level(polygon: &Polygon, function: impl Fn([f64; 3]) -> f64, value: f64) -> Option<[[f64; 3]; 2]> {
    let crossing = |[a, b]: [[f64; 3]; 2]| {
        let [from, to] = [a, b].map(|x| function(x) - value);
        ((from < 0.0) != (to < 0.0)).then(|| between(a, b, from / (from - to)))
    };
    let mut ends = polygon.edges().filter_map(crossing);
    Some([ends.next()?, ends.next()?])
}

/// Adds the lines on a triangle at which it can change which of its neighbours are in contact with it or with each other.
fn divide_by_contact(
    neighbours: &[Neighbour<'_>],
    contact: f64,
    tolerance: f64,
    lines: &mut Vec<[[f64; 3]; 2]>,
) {
    // Neighbours that are everywhere behind the triangle, in contact or in front, each facing or flush. Common edges of such a group divide nothing.
    let mut groups: [[Vec<&Triangle>; 2]; 3] = Default::default();
    for neighbour in neighbours {
        let [low, high] = neighbour.range;
        let group = if high < -contact {
            0
        } else if low >= -contact && high <= contact {
            1
        } else if low > contact {
            2
        } else {
            let [a, b, c] = neighbour.triangle.corners;
            lines.extend([[a, b], [b, c], [c, a]]);
            for value in [-contact, contact] {
                lines.extend(level(&neighbour.common, |x| neighbour.position(x), value));
            }
            continue;
        };
        groups[group][usize::from(neighbour.is_facing)].push(neighbour.triangle);
    }
    groups.iter().flatten().for_each(|others| lines.extend(outline(others)));

    let low = neighbours.iter().map(|one| one.range[0]).fold(f64::INFINITY, f64::min);
    let high = neighbours.iter().map(|one| one.range[1]).fold(f64::NEG_INFINITY, f64::max);
    if high - low <= contact {
        return;
    }
    for (i, one) in neighbours.iter().enumerate() {
        let (centre, radius) = (one.triangle.centre, one.triangle.radius);
        let is_near = |other: &&Neighbour<'_>| {
            length(minus(other.triangle.centre, centre)) <= other.triangle.radius + radius
        };
        for other in neighbours[..i].iter().filter(is_near) {
            let [low, high] = [one.range[0] - other.range[1], one.range[1] - other.range[0]];
            for value in [-contact, contact].into_iter().filter(|value| low < *value && *value < high) {
                if let Some(common) = clipped(one.common, &other.sides, tolerance) {
                    lines.extend(level(&common, |x| one.position(x) - other.position(x), value));
                }
            }
        }
    }
}

/// Distance in m from a triangle, at its point `x`, to the outermost face of the stack that it belongs to there. Nothing if the triangle is covered by this stack.
///
/// A stack are faces of which each is in contact with the next one. All of them must decide alike, which single pairs would not ensure: the first and the last one may not be in contact. If some look at the
/// others, all are covered. Otherwise all look the same way, and of those in contact with the outermost one, the first in the enclosure has the area.
fn exposed(index: usize, neighbours: &[Neighbour<'_>], x: [f64; 3], contact: f64) -> Option<f64> {
    let here = neighbours.iter().filter(|other| is_inside(&other.sides, x));
    let mut here: Vec<_> = here.map(|other| (other.position(x), Some(other))).collect();
    here.push((0.0, None));
    here.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut stacks = here.chunk_by(|a, b| b.0 - a.0 <= contact);
    let stack = stacks.find(|stack| stack.iter().any(|(_, other)| other.is_none()))?;
    let (outermost, _) = *stack.last()?;
    let has_area = stack.iter().all(|&(position, other)| {
        other.is_none_or(|other| {
            let comes_first = outermost - position <= contact && other.index.is_some_and(|i| i < index);
            !other.is_facing && !comes_first
        })
    });
    (has_area && outermost <= contact).then_some(outermost)
}

/// Finds the part of triangle `index` of an enclosure that lies on or inside another part. `outer` are all outer faces of the mesh.
///
/// Where faces of several parts lie in the same plane and look the same way, only one counts, so that the area does not radiate twice.
///
/// The triangle is divided along the outlines of others that touch it, and along the lines where others pass through it or end in it. So every piece is covered completely or not at all, and one point shows which.
pub(super) fn covered(index: usize, triangle: &Triangle, outer: &[Blocker], tolerance: f64) -> Covered {
    let front = triangle.front();
    let contact = CONTACT * tolerance;
    let reach = STACK * contact;
    let (mut neighbours, mut lines) = (Vec::new(), Vec::new());
    for Blocker { triangle: other, index: of_other } in outer {
        if *of_other == Some(index)
            || front.height(other.centre).abs() > other.radius + reach
            || length(minus(other.centre, triangle.centre)) > other.radius + triangle.radius + reach
        {
            continue;
        }
        if length(cross(other.normal, triangle.normal)) < PARALLEL {
            neighbours.extend(Neighbour::new(triangle, other, *of_other, tolerance, reach));
        } else if let Some(line) = line_in_plane(other, other.corners.map(|x| front.height(x)), contact) {
            lines.push(line);
        }
    }
    divide_by_contact(&neighbours, contact, tolerance, &mut lines);
    let mut free = vec![Polygon::new(&triangle.corners)];
    for line in joined(lines, contact) {
        free = free.iter().flat_map(|piece| divided(*piece, &line, triangle.normal, tolerance)).collect();
    }
    let is_covered = |x: [f64; 3]| {
        let Some(outermost) = exposed(index, &neighbours, x, contact) else { return true };
        // Just in front of the stack, so that none of the parts it belongs to is around the point.
        let x = std::array::from_fn(|i| x[i] + (outermost + tolerance) * triangle.normal[i]);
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
    // A line that only touches a corner has no direction and divides nothing.
    lines.retain(|line| size(line) > tolerance);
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

    /// Two faces can be exactly at the limit of contact in a single corner of their overlap.
    #[test]
    fn lines_without_length() {
        let corner = [0.5, 0.5, 0.0];
        let [start, end] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        assert!(joined(vec![[corner; 2]], 1e-10).is_empty());
        assert_eq!(joined(vec![[corner; 2], [start, end], [corner; 2]], 1e-10), [[start, end]]);
    }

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

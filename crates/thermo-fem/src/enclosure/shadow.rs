//! Which part of a triangle can be seen from another one, past the faces of the bodies (book chapter "Radiation between surfaces").

use super::geometry::{Plane, Polygon, Triangle, Vector, cross, minus};
use crate::element::quadrature::{QuadraturePoint, TRI_3, TRI_7};
use crate::integrate::dot;

/// Faces that can block the view, in a tree of boxes.
pub(super) struct Blockers {
    faces: Vec<Blocker>,
    boxes: Vec<Bounds>,
}

#[derive(Clone, Copy)]
pub(super) struct Blocker {
    pub triangle: Triangle,
    /// Index among the triangles that exchange radiation, if it is one of them.
    pub index: Option<usize>,
}

struct Bounds {
    low: Vector,
    high: Vector,
    /// The faces inside, if it has no parts. Otherwise, its parts are the next box and the one at `second`.
    faces: std::ops::Range<usize>,
    second: Option<usize>,
}

/// Number of faces in a box without parts.
const LEAF: usize = 4;

impl Blockers {
    pub fn new(mut faces: Vec<Blocker>) -> Self {
        let mut boxes = Vec::new();
        if !faces.is_empty() {
            divide(&mut faces, 0, &mut boxes);
        }
        Self { faces, boxes }
    }

    /// Adds the faces to `found` that are not completely on the outer side of one of the planes.
    fn inside<'b>(&'b self, planes: &[Plane], tolerance: f64, found: &mut Vec<&'b Blocker>) {
        let mut next = 0;
        while let Some(here) = self.boxes.get(next) {
            let is_outside = planes.iter().any(|plane| {
                let farthest =
                    std::array::from_fn(|i| if plane.normal[i] > 0.0 { here.high[i] } else { here.low[i] });
                plane.height(farthest) <= tolerance
            });
            // The next box outside of this one follows its last part.
            next = if is_outside { here.after(&self.boxes, next) } else { next + 1 };
            if !is_outside && here.second.is_none() {
                found.extend(self.faces[here.faces.clone()].iter().filter(|face| {
                    let corners = &face.triangle.corners;
                    !planes.iter().any(|plane| corners.iter().all(|&x| plane.height(x) <= tolerance))
                }));
            }
        }
    }
}

impl Bounds {
    fn after(&self, boxes: &[Self], own: usize) -> usize {
        let mut last = own;
        while let Some(second) = boxes[last].second {
            last = second;
        }
        last + 1
    }
}

fn divide(faces: &mut [Blocker], first: usize, boxes: &mut Vec<Bounds>) {
    let corners = || faces.iter().flat_map(|face| face.triangle.corners);
    let low: Vector = std::array::from_fn(|i| corners().map(|x| x[i]).fold(f64::INFINITY, f64::min));
    let high: Vector = std::array::from_fn(|i| corners().map(|x| x[i]).fold(f64::NEG_INFINITY, f64::max));
    let own = boxes.len();
    boxes.push(Bounds { low, high, faces: first..first + faces.len(), second: None });
    if faces.len() <= LEAF {
        return;
    }
    let size = minus(high, low);
    let longest = (0..3).fold(0, |best, i| if size[i] > size[best] { i } else { best });
    let middle = faces.len() / 2;
    faces.select_nth_unstable_by(middle, |a, b| {
        a.triangle.centre[longest].total_cmp(&b.triangle.centre[longest])
    });
    let (left, right) = faces.split_at_mut(middle);
    divide(left, first, boxes);
    boxes[own].second = Some(boxes.len());
    divide(right, first + middle, boxes);
}

/// Planes that have both polygons on their inner side and touch both. Everything between the polygons is on the inner side as well.
fn hull([a, b]: [&Polygon; 2], tolerance: f64, planes: &mut Vec<Plane>) {
    for (from, to) in [(a, b), (b, a)] {
        for [start, end] in from.edges() {
            for &corner in to.corners() {
                let normal = cross(minus(end, start), minus(corner, start));
                let size = dot(normal, normal).sqrt();
                if size <= tolerance * tolerance {
                    continue;
                }
                let plane = Plane::through(start, normal.map(|value| value / size));
                let all = || from.corners().iter().chain(to.corners()).map(|&x| plane.height(x));
                if all().all(|height| height >= -tolerance) {
                    planes.push(plane);
                } else if all().all(|height| height <= tolerance) {
                    planes.push(plane.flipped());
                }
            }
        }
    }
}

/// Weights of a rule of degree 2 that uses only the centre and the three points closest to the corners of [`TRI_7`]. Its difference from the complete rule estimates the error.
///
/// With the corner points at the distance `b = (6 - √15)/21` from two sides, the second moment `(2b² + (1 - 2b)²)/3` of a point there and 1/9 of the centre add up to 1/6 for the share `49 / (4 (16 + 2√15))` of the
/// corner points.
const COARSER: [f64; 7] = {
    const SHARE: f64 = 0.515_877_081_724_072_9;
    let corners = 0.5 * SHARE / 3.0;
    [0.5 * (1.0 - SHARE), 0.0, 0.0, 0.0, corners, corners, corners]
};

/// Estimated error, as a share of the smaller area, above which the triangles are divided.
const ACCURACY: f64 = 1e-5;

/// Number of times that a triangle is divided into four, at most.
const MAX_DIVISIONS: usize = 3;

/// Number of blockers above which a few points decide whether anything can be seen at all, if the unobstructed `A F` is below [`SMALL`] times the smaller area. This saves most of the time for fine meshes.
const MANY: usize = 12;
const SMALL: f64 = 1e-2;

/// Buffers that are used again for every pair.
#[derive(Default)]
pub(super) struct Work<'b> {
    planes: Vec<Plane>,
    candidates: Vec<&'b Blocker>,
    visible: Vec<Polygon>,
    next: Vec<Polygon>,
}

/// One of two triangles, with the part in front of the other one.
#[derive(Clone, Copy)]
pub(super) struct Side<'t> {
    pub index: usize,
    pub triangle: &'t Triangle,
    pub part: &'t Polygon,
}

/// Share of `value`, the unobstructed `A F` in m² of two triangles, that no face blocks. All lengths below `tolerance` in m count as rounding errors.
pub(super) fn visible_share<'b>(
    blockers: &'b Blockers,
    sides: [Side<'_>; 2],
    value: f64,
    tolerance: f64,
    work: &mut Work<'b>,
) -> f64 {
    let Work { planes, candidates, visible, next } = work;
    planes.clear();
    candidates.clear();
    hull(sides.map(|side| side.part), tolerance, planes);
    planes.extend(sides.map(|side| side.triangle.front()));
    blockers.inside(planes, tolerance, candidates);
    candidates.retain(|face| !sides.iter().any(|side| face.index == Some(side.index)));
    if candidates.is_empty() {
        return 1.0;
    }

    // Visible and total radiation from parts of a triangle that are in front of the other one.
    let mut seen = |from: Side<'_>, to: Side<'_>, triangle: &Triangle, points: &[QuadraturePoint<2>]| {
        // With the rule and with the coarser one.
        let mut sums = [[0.0; 2]; 2];
        for (point, coarser) in points.iter().zip(COARSER) {
            let x = triangle.at(point.xi);
            if to.triangle.front().height(x) <= tolerance {
                continue;
            }
            let all = to.part.seen_from(x, from.triangle.normal);
            visible.clear();
            visible.push(*to.part);
            for face in candidates.iter() {
                subtract_shadow(&face.triangle, x, tolerance, visible, next);
                if visible.is_empty() {
                    break;
                }
            }
            let free: f64 = visible.iter().map(|part| part.seen_from(x, from.triangle.normal)).sum();
            for (sums, weight) in sums.iter_mut().zip([point.weight, coarser]) {
                sums[0] += triangle.area * weight * free;
                sums[1] += triangle.area * weight * all;
            }
        }
        sums
    };
    let add = |sum: [f64; 2], part: [f64; 2]| [sum[0] + part[0], sum[1] + part[1]];
    let mut shares = |parts: &[Vec<Triangle>; 2], points: &[QuadraturePoint<2>]| {
        [(sides[0], sides[1], &parts[0]), (sides[1], sides[0], &parts[1])].map(|(from, to, parts)| {
            let sums = parts.iter().map(|part| seen(from, to, part, points));
            sums.fold([[0.0; 2]; 2], |sum, part| [add(sum[0], part[0]), add(sum[1], part[1])])
                .map(|[free, all]| (all > 0.0).then(|| (free / all).clamp(0.0, 1.0)))
        })
    };

    let mut parts = sides.map(|side| side.part.triangles());
    let smaller = f64::min(sides[0].triangle.area, sides[1].triangle.area);
    if candidates.len() > MANY && value < SMALL * smaller {
        let few = shares(&parts, TRI_3.points);
        if few.iter().all(|few| few[0] == Some(0.0)) {
            return 0.0;
        }
    }
    for division in 0..=MAX_DIVISIONS {
        let found = shares(&parts, TRI_7.points);
        // Both sides agree by symmetry if the pair is its own mirror image, whatever the error. A part as thin as the rounding errors has no points.
        let all = || found.iter().flatten().flatten().copied();
        let [low, high] = [all().fold(1.0, f64::min), all().fold(0.0, f64::max)];
        if (high - low) * value <= ACCURACY * smaller || division == MAX_DIVISIONS {
            return match found.map(|[share, _]| share) {
                [Some(first), Some(second)] => f64::midpoint(first, second),
                [Some(share), None] | [None, Some(share)] => share,
                [None, None] => 1.0,
            };
        }
        parts = parts.map(|part| part.iter().flat_map(Triangle::quarters).collect());
    }
    1.0
}

/// Takes what `blocker` hides from `x` away from the `visible` parts. A face also hides what is behind it if it is seen from inside its body: where a part stands on a surface, its other faces hide everything from the points
/// that it covers.
fn subtract_shadow(
    blocker: &Triangle,
    x: Vector,
    tolerance: f64,
    visible: &mut Vec<Polygon>,
    next: &mut Vec<Polygon>,
) {
    let mut front = blocker.front();
    let height = front.height(x);
    if height.abs() <= tolerance {
        return;
    }
    // The shadow is behind the blocker and within the three planes through its edges and `x`. These expect its corners in counterclockwise order, seen from `x`.
    let [a, mut b, mut c] = blocker.corners;
    if height < 0.0 {
        front = front.flipped();
        std::mem::swap(&mut b, &mut c);
    }
    let side = |from: Vector, to: Vector| {
        let normal = cross(minus(to, x), minus(from, x));
        let size = dot(normal, normal).sqrt();
        Plane::through(x, normal.map(|value| value / size))
    };
    let planes = [front.flipped(), side(a, b), side(b, c), side(c, a)];
    // Most blockers do not touch most parts.
    let is_outside = |part: &Polygon| {
        planes.iter().any(|plane| part.corners().iter().all(|&x| plane.height(x) <= tolerance))
    };
    if visible.iter().all(is_outside) {
        return;
    }
    next.clear();
    for part in visible.iter() {
        if is_outside(part) {
            next.push(*part);
        } else {
            keep_outside(part, &planes, tolerance, next);
        }
    }
    std::mem::swap(visible, next);
}

/// Adds to `kept` what is outside of at least one of the planes, in convex parts.
fn keep_outside(part: &Polygon, planes: &[Plane], tolerance: f64, kept: &mut Vec<Polygon>) {
    let mut inside = *part;
    for (done, plane) in planes.iter().enumerate() {
        if inside.is_full() {
            return inside
                .halves()
                .iter()
                .for_each(|half| keep_outside(half, &planes[done..], tolerance, kept));
        }
        let [hidden, outside] = inside.cut(plane, tolerance);
        kept.extend(outside);
        let Some(hidden) = hidden else { return };
        inside = hidden;
    }
}

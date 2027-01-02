//! Which part of a triangle can be seen from another one, past the faces of the bodies (book chapter "Radiation between surfaces").

use super::contact::{CONTACT, Covered};
use super::geometry::{Plane, Polygon, Triangle, Vector, cross, exchange_area, minus};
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

/// Number of parts of a triangle above which it is not divided any more.
const MAX_PARTS: usize = 400;

/// Number of parts above which the result from one triangle counts if the other one is known to be inaccurate. Before, both must agree, because all points of one may miss a small shadow.
const ENOUGH_PARTS: usize = 10;

/// Number of blockers above which a few points decide whether anything can be seen at all, if the unobstructed `A F` is below [`SMALL`] times the smaller area. This saves most of the time for fine meshes. Not for triangles that are partly covered, where all of these points may be on the covered area.
const MANY: usize = 12;
const SMALL: f64 = 1e-2;

/// Largest number of uncovered pieces of a triangle that are integrated one by one. Otherwise, the points of the whole triangle are distributed over them.
const MAX_PIECES: usize = 32;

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
    pub covered: &'t Covered,
}

/// Part of a triangle with the radiation from there that reaches the other one and that would do so if nothing were between, by the rule and by the coarser one.
struct Part {
    triangle: Triangle,
    sums: [[f64; 2]; 2],
    /// Whether a point of [`PROBES`] contradicts the others, which see almost everything or almost nothing.
    is_missed: bool,
}

/// Points next to the corners and the edges of a triangle. Closer than a tenth of its height to an edge, [`TRI_7`] has none, and a shadow or a gap there would be missed.
const PROBES: [[f64; 2]; 6] =
    [[0.005, 0.005], [0.99, 0.005], [0.005, 0.99], [0.4975, 0.005], [0.4975, 0.4975], [0.005, 0.4975]];

/// Unobstructed `A F`, as a share of the smaller area, from which on they are used. Below, a missed strip matters little, and the points take most of the time.
const PROBED: f64 = 1e-3;

/// Share of what would reach the other triangle from a part that counts as its error if something is missed there.
const MISSED: f64 = 0.1;

/// Share of the radiation from a point below which a difference is rounding.
const ROUNDING: f64 = 1e-6;

/// If a point of [`PROBES`] sees, or does not see, so many times the share that the rule has found, the rule has missed something.
const CONTRADICTION: f64 = 10.0;

/// What one side sees, as `A F` in m².
struct Estimate {
    /// Nothing if the side has no points.
    found: Option<f64>,
    /// In m².
    error: f64,
}

/// The parts that one side is divided into.
struct Sampled(Vec<Part>);

impl Sampled {
    fn share(&self) -> Option<f64> {
        let [free, all] = self.0.iter().fold([0.0; 2], |sum, part| add(sum, part.sums[0]));
        (all > 0.0).then(|| (free / all).clamp(0.0, 1.0))
    }

    /// What the difference between both rules in a part changes in the share, in m². Where everything or nothing is hidden, this is zero, however inaccurate the sums are.
    fn error_of(part: &Part, share: f64) -> f64 {
        let [fine, coarse] = part.sums.map(|[free, all]| free - share * all);
        (fine - coarse).abs() + if part.is_missed { MISSED * part.sums[0][1] } else { 0.0 }
    }

    /// `value` is the exact `A F` with nothing between. If points are too far apart to notice where most of the radiation comes from, their sum misses it.
    fn estimate(&self, value: f64) -> Estimate {
        let Some(share) = self.share() else { return Estimate { found: None, error: value } };
        let all: f64 = self.0.iter().map(|part| part.sums[0][1]).sum();
        let errors: f64 = self.0.iter().map(|part| Self::error_of(part, share)).sum();
        let is_mixed = self.0.iter().any(|part| part.is_missed || part.sums[0][0] != share * part.sums[0][1]);
        Estimate {
            found: Some(share * value),
            error: errors + if is_mixed { (all - value).abs() } else { 0.0 },
        }
    }

    /// Divides the parts with the largest errors. Those of the sum without shadows count too, because shadows could be missed there.
    fn divide(&mut self, sample: impl FnMut(Triangle) -> Part) {
        let share = self.share().unwrap_or(0.0);
        let error =
            |part: &Part| Self::error_of(part, share) + 0.1 * (part.sums[0][1] - part.sums[1][1]).abs();
        let largest = self.0.iter().map(error).fold(0.0, f64::max);
        let (divided, mut kept): (Vec<_>, Vec<_>) =
            std::mem::take(&mut self.0).into_iter().partition(|part| error(part) >= 0.25 * largest);
        let quarters = divided.iter().flat_map(|part| part.triangle.quarters());
        kept.extend(quarters.map(sample));
        self.0 = kept;
    }
}

fn add(sum: [f64; 2], part: [f64; 2]) -> [f64; 2] {
    [sum[0] + part[0], sum[1] + part[1]]
}

/// Two triangles with the faces that can be between them.
struct View<'w, 't, 'b> {
    sides: [Side<'t>; 2],
    /// What is not covered of the part of each side.
    uncovered: [&'w [Polygon]; 2],
    candidates: &'w [&'b Blocker],
    visible: &'w mut Vec<Polygon>,
    next: &'w mut Vec<Polygon>,
    tolerance: f64,
}

impl View<'_, '_, '_> {
    /// Visible and total radiation from `x` on one triangle, if it is in front of the other one.
    fn seen_from(&mut self, side: usize, x: Vector) -> Option<[f64; 2]> {
        let (from, to) = (self.sides[side], self.sides[1 - side]);
        if to.triangle.front().height(x) <= self.tolerance {
            return None;
        }
        let all = to.part.seen_from(x, from.triangle.normal);
        // The part around the point can end in the plane of the other triangle. Then none of its faces is between them. In the same way, nothing is in front of area of the other triangle that is flush with another face.
        if from.covered.hides(x) {
            return Some([0.0, all]);
        }
        self.visible.clear();
        self.visible.extend(self.uncovered[1 - side]);
        for face in self.candidates {
            subtract_shadow(&face.triangle, x, self.tolerance, self.visible, self.next);
            if self.visible.is_empty() {
                break;
            }
        }
        let free: f64 = self.visible.iter().map(|part| part.seen_from(x, from.triangle.normal)).sum();
        Some([free, all])
    }

    /// The same in m² from a part of the triangle, with the rule and with the coarser one.
    fn sums(&mut self, side: usize, triangle: &Triangle, points: &[QuadraturePoint<2>]) -> [[f64; 2]; 2] {
        let mut sums = [[0.0; 2]; 2];
        for (point, coarser) in points.iter().zip(COARSER) {
            let Some(seen) = self.seen_from(side, triangle.at(point.xi)) else { continue };
            // The weights add up to 1/2, the area of the reference triangle.
            for (sums, weight) in sums.iter_mut().zip([point.weight, coarser]) {
                *sums = add(*sums, seen.map(|seen| 2.0 * triangle.area * weight * seen));
            }
        }
        sums
    }

    fn sample(&mut self, side: usize, triangle: Triangle, is_probed: bool) -> Part {
        let sums = self.sums(side, &triangle, TRI_7.points);
        let [free, all] = sums[0];
        // Share of what the points see that the others do not, or the other way round.
        let is_mostly_free = free > 0.5 * all;
        let rare = |[free, all]: [f64; 2]| if is_mostly_free { all - free } else { free };
        let expected = ROUNDING + CONTRADICTION * rare([free, all]) / all;
        let is_missed = is_probed
            && expected < 1.0
            && PROBES
                .iter()
                .filter_map(|&xi| self.seen_from(side, triangle.at(xi)))
                .any(|seen| rare(seen) > expected * seen[1]);
        Part { triangle, sums, is_missed }
    }
}

/// Part of `value`, the unobstructed `A F` in m² of two triangles, that no face blocks, and its error as far as it could not be reduced to [`ACCURACY`]. All lengths below `tolerance` in m count as rounding errors.
pub(super) fn visible_part<'b>(
    blockers: &'b Blockers,
    sides: [Side<'_>; 2],
    value: f64,
    tolerance: f64,
    work: &mut Work<'b>,
) -> [f64; 2] {
    let Work { planes, candidates, visible, next } = work;
    planes.clear();
    candidates.clear();
    hull(sides.map(|side| side.part), tolerance, planes);
    planes.extend(sides.map(|side| side.triangle.front()));
    blockers.inside(planes, tolerance, candidates);
    candidates.retain(|face| !sides.iter().any(|side| face.index == Some(side.index)));
    let is_covered = sides.iter().any(|side| !side.covered.is_empty());
    if candidates.is_empty() && !is_covered {
        return [value, 0.0];
    }

    let uncovered = [0, 1].map(|side| {
        let front = sides[1 - side].triangle.front();
        let pieces = sides[side].covered.free.as_ref()?;
        Some(pieces.iter().filter_map(|piece| piece.cut(&front, tolerance)[0]).collect::<Vec<_>>())
    });
    // Pieces of each side, and the unobstructed `A F` from there, which is exact. Covered area has no points, if there are only a few pieces.
    let [(first, from_first), (second, from_second)] = [0, 1].map(|side| {
        let (own, other) = (sides[side], sides[1 - side]);
        let Some(free) = uncovered[side].as_ref().filter(|free| free.len() <= MAX_PIECES) else {
            return (own.part.triangles(), value);
        };
        let values =
            free.iter().map(|piece| exchange_area([own.triangle, other.triangle], [piece, other.part], true));
        (free.iter().flat_map(Polygon::triangles).collect(), values.sum())
    });
    let uncovered =
        [0, 1].map(|side| uncovered[side].as_deref().unwrap_or(std::slice::from_ref(sides[side].part)));
    let mut view = View { sides, uncovered, candidates, visible, next, tolerance };
    let (whole, values) = ([first, second], [from_first, from_second]);
    if values.contains(&0.0) {
        return [0.0; 2];
    }
    let smaller = f64::min(sides[0].triangle.area, sides[1].triangle.area);
    if candidates.len() > MANY && !is_covered && value < SMALL * smaller {
        let mut few = |side: usize| {
            let parts = whole[side].iter().map(|part| view.sums(side, part, TRI_3.points)[0]);
            parts.fold([0.0; 2], add)
        };
        if [few(0), few(1)].iter().all(|[free, all]| *free == 0.0 && *all > 0.0) {
            return [0.0; 2];
        }
    }
    let is_probed = value > PROBED * smaller;
    let mut sampled = [0, 1].map(|side| {
        let parts = whole[side].iter().map(|&part| view.sample(side, part, is_probed));
        Sampled(parts.collect())
    });
    let accuracy = ACCURACY * smaller;
    loop {
        let estimates = [0, 1].map(|side| sampled[side].estimate(values[side]));
        // From a large triangle next to a small one, the few places that matter are hard to find. So one side is enough, if the other one agrees within its own error.
        let [first, second] = &estimates;
        let (best, other) = if first.error <= second.error { (first, second) } else { (second, first) };
        // A part as thin as the rounding errors has no points, nor do faces in contact. What is not covered remains.
        let Some(found) = best.found else { return [f64::min(values[0], values[1]), 0.0] };
        let difference = other.found.map_or(0.0, |other| (found - other).abs());
        let is_divided = sampled.iter().any(|parts| parts.0.len() > ENOUGH_PARTS);
        let allowed = if is_divided { other.error } else { 0.0 };
        let error = best.error.max(difference - allowed);
        if error <= accuracy {
            return [found, 0.0];
        }
        if sampled.iter().all(|parts| parts.0.is_empty() || parts.0.len() >= MAX_PARTS) {
            return [found, error];
        }
        for (side, parts) in sampled.iter_mut().enumerate().filter(|(_, parts)| parts.0.len() < MAX_PARTS) {
            parts.divide(|triangle| view.sample(side, triangle, is_probed));
        }
    }
}

/// Takes what `blocker` hides from `x` away from the `visible` parts. A face also hides what is behind it if it is seen from inside its body.
fn subtract_shadow(
    blocker: &Triangle,
    x: Vector,
    tolerance: f64,
    visible: &mut Vec<Polygon>,
    next: &mut Vec<Polygon>,
) {
    // Within this distance, a face does not hide another one, but covers it or is flush with it.
    let contact = CONTACT * tolerance;
    let mut front = blocker.front();
    let height = front.height(x);
    if height.abs() <= contact {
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
    let mut behind = front.flipped();
    behind.offset += contact;
    let planes = [behind, side(a, b), side(b, c), side(c, a)];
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

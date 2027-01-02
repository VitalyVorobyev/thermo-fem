//! Flat triangles, their convex parts, and the view factor of two of them that see each other completely (book chapter "Radiation between surfaces").

use std::f64::consts::PI;

use crate::element::quadrature::{QuadraturePoint, TRI_3, TRI_7};
use crate::integrate::{dot, length};

pub(super) type Vector = [f64; 3];

pub(super) fn minus(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}

pub(super) fn cross(a: Vector, b: Vector) -> Vector {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// `a + t (b - a)`.
pub(super) fn between(a: Vector, b: Vector, t: f64) -> Vector {
    std::array::from_fn(|i| a[i] + t * (b[i] - a[i]))
}

/// Half-space `normal · x >= offset`.
#[derive(Clone, Copy)]
pub(super) struct Plane {
    pub normal: Vector,
    pub offset: f64,
}

impl Plane {
    pub fn through(point: Vector, normal: Vector) -> Self {
        Self { normal, offset: dot(normal, point) }
    }

    /// Distance from the plane times the length of the normal, positive inside.
    pub fn height(&self, x: Vector) -> f64 {
        dot(self.normal, x) - self.offset
    }

    pub fn flipped(self) -> Self {
        Self { normal: self.normal.map(|value| -value), offset: -self.offset }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Triangle {
    pub corners: [Vector; 3],
    /// Unit vector out of the body.
    pub normal: Vector,
    pub centre: Vector,
    pub area: f64,
    /// Largest distance of a corner from the centre.
    pub radius: f64,
}

impl Triangle {
    pub fn new(corners: [Vector; 3]) -> Self {
        let [a, b, c] = corners;
        let twice = cross(minus(b, a), minus(c, a));
        let size = length(twice);
        let centre = std::array::from_fn(|i| (a[i] + b[i] + c[i]) / 3.0);
        let radius = corners.iter().map(|&x| length(minus(x, centre))).fold(0.0, f64::max);
        Self { corners, normal: twice.map(|value| value / size), centre, area: 0.5 * size, radius }
    }

    /// The side from which the triangle is seen.
    pub fn front(&self) -> Plane {
        Plane::through(self.centre, self.normal)
    }

    pub fn at(&self, xi: [f64; 2]) -> Vector {
        let [a, b, c] = self.corners;
        std::array::from_fn(|i| a[i] + xi[0] * (b[i] - a[i]) + xi[1] * (c[i] - a[i]))
    }

    /// Four triangles of equal size.
    pub fn quarters(&self) -> [Self; 4] {
        let [a, b, c] = self.corners;
        let [ab, bc, ca] = [between(a, b, 0.5), between(b, c, 0.5), between(c, a, 0.5)];
        [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]].map(Self::new)
    }
}

/// Largest number of corners of a [`Polygon`]. A triangle gets at most one more with every cut. It is cut at the plane of the other triangle, and then at most four times for each of
/// the blockers that cut it. Parts with more corners are [divided](Polygon::halves).
const MAX_CORNERS: usize = 8;

/// Convex polygon in a plane.
#[derive(Clone, Copy)]
pub(super) struct Polygon {
    corners: [Vector; MAX_CORNERS],
    count: usize,
}

impl Polygon {
    pub fn new(corners: &[Vector]) -> Self {
        let mut polygon = Self { corners: [[0.0; 3]; MAX_CORNERS], count: 0 };
        corners.iter().for_each(|&corner| polygon.push(corner));
        polygon
    }

    fn push(&mut self, corner: Vector) {
        if self.count < MAX_CORNERS {
            self.corners[self.count] = corner;
            self.count += 1;
        }
    }

    pub fn corners(&self) -> &[Vector] {
        &self.corners[..self.count]
    }

    /// Triangles that make up the polygon, without those that are only a line.
    pub fn triangles(&self) -> Vec<Triangle> {
        let corners = self.corners();
        let fan = corners.iter().zip(&corners[1..]).skip(1).map(|(&b, &c)| Triangle::new([corners[0], b, c]));
        fan.filter(|triangle| triangle.area > 0.0).collect()
    }

    pub fn edges(&self) -> impl Iterator<Item = [Vector; 2]> + '_ {
        let corners = self.corners();
        (0..corners.len()).map(|i| [corners[i], corners[(i + 1) % corners.len()]])
    }

    /// Whether another cut could need more corners than there is room for.
    pub fn is_full(&self) -> bool {
        self.count + 1 > MAX_CORNERS
    }

    pub fn halves(&self) -> [Self; 2] {
        let (corners, middle) = (self.corners(), self.count / 2);
        let mut second = Self::new(&corners[middle..]);
        second.push(corners[0]);
        [Self::new(&corners[..=middle]), second]
    }

    /// The parts inside and outside of the plane, if they are more than a line. Corners closer to the plane than `tolerance`, times the length of its normal, count as on it.
    pub fn cut(&self, plane: &Plane, tolerance: f64) -> [Option<Self>; 2] {
        let mut heights = [0.0; MAX_CORNERS];
        let (mut is_inside, mut is_outside) = (false, false);
        for (height, &corner) in heights.iter_mut().zip(self.corners()) {
            *height = plane.height(corner);
            if height.abs() <= tolerance {
                *height = 0.0;
            }
            is_inside |= *height > 0.0;
            is_outside |= *height < 0.0;
        }
        match (is_inside, is_outside) {
            (true, false) => return [Some(*self), None],
            (false, true) => return [None, Some(*self)],
            (false, false) => return [None, None],
            (true, true) => {}
        }
        // If the plane nearly coincides with the polygon, corners far from the line where they meet are close to the plane as well. Only the distance from the line counts then, or the area between them would belong to both parts.
        if heights[..self.count].iter().filter(|height| **height == 0.0).count() > 1 {
            let tolerance = tolerance * self.sine(plane);
            for (height, &corner) in heights.iter_mut().zip(self.corners()) {
                *height = plane.height(corner);
                if height.abs() <= tolerance {
                    *height = 0.0;
                }
            }
        }
        let mut parts = [Self::new(&[]), Self::new(&[])];
        for i in 0..self.count {
            let next = (i + 1) % self.count;
            let (a, b) = (heights[i], heights[next]);
            if a >= 0.0 {
                parts[0].push(self.corners[i]);
            }
            if a <= 0.0 {
                parts[1].push(self.corners[i]);
            }
            if a * b < 0.0 {
                let crossing = between(self.corners[i], self.corners[next], a / (a - b));
                parts.iter_mut().for_each(|part| part.push(crossing));
            }
        }
        parts.map(|part| (part.count >= 3).then_some(part))
    }

    /// Sine of the angle between the polygon and a plane, for a plane with a normal of unit length.
    fn sine(&self, plane: &Plane) -> f64 {
        let first = self.corners[0];
        let twice = self.edges().fold([0.0; 3], |sum, [a, b]| {
            let part = cross(minus(a, first), minus(b, first));
            std::array::from_fn(|i| sum[i] + part[i])
        });
        let size = length(twice);
        if size > 0.0 { length(cross(twice, plane.normal)) / size } else { 1.0 }
    }

    /// Share of the radiation from a small area at `x` with the unit normal `normal` that arrives here, if nothing is between: `1/(2π) Σ θ_k n · e_k`, where `θ_k` is the angle at which
    /// edge `k` is seen and `e_k` the unit normal of the plane through it and `x`. The polygon must be in front of `x`, and its sign depends on its orientation.
    pub fn seen_from(&self, x: Vector, normal: Vector) -> f64 {
        let sum: f64 = self
            .edges()
            .map(|[a, b]| {
                let (a, b) = (minus(a, x), minus(b, x));
                let across = cross(a, b);
                let size = length(across);
                if size == 0.0 { 0.0 } else { size.atan2(dot(a, b)) * dot(normal, across) / size }
            })
            .sum();
        -sum / (2.0 * PI)
    }
}

/// Ratio of the distance of the centres to the sum of the radii above which 3 x 3 points give `A F` within about 1e-5 of the smaller area, and the one for 7 x 7 points.
const FAR: [f64; 2] = [4.0, 2.0];

/// `A F` in m² from `a` to `b` or back, if nothing is between. `parts` are those in front of the other triangle.
pub(super) fn exchange_area([a, b]: [&Triangle; 2], parts: [&Polygon; 2], is_cut: bool) -> f64 {
    let ratio = length(minus(a.centre, b.centre)) / (a.radius + b.radius);
    let value = if is_cut || ratio <= FAR[1] {
        // The numerical integral runs along the edges of the smaller triangle, where the other factor is smoother.
        contours(if a.radius <= b.radius { parts } else { [parts[1], parts[0]] })
    } else if ratio > FAR[0] {
        areas([a, b], TRI_3.points)
    } else {
        areas([a, b], TRI_7.points)
    };
    value.max(0.0)
}

/// `∫∫ cos θ_a cos θ_b / (π r²) dA dA`.
fn areas([a, b]: [&Triangle; 2], points: &[QuadraturePoint<2>]) -> f64 {
    let mut sum = 0.0;
    for p in points {
        let x = a.at(p.xi);
        for q in points {
            let way = minus(b.at(q.xi), x);
            let square = dot(way, way);
            sum -= p.weight * q.weight * dot(way, a.normal) * dot(way, b.normal) / (square * square);
        }
    }
    // The weights add up to 1/2, the area of the reference triangle.
    4.0 * a.area * b.area * sum / PI
}

/// `1/(2π) ∮∮ ln r dx_a · dx_b`, with the inner integral in closed form.
fn contours(parts: [&Polygon; 2]) -> f64 {
    let mut sum = 0.0;
    for a in parts[0].edges() {
        for b in parts[1].edges() {
            let product = dot(minus(a[1], a[0]), minus(b[1], b[0]));
            if product != 0.0 {
                sum += product * mean_logarithm(a, b);
            }
        }
    }
    sum / (2.0 * PI)
}

/// Nodes and weights of Gauss's rules with 4 and 8 points on the interval from -1 to 1, one of each pair.
const GAUSS_4: [[f64; 2]; 2] =
    [[0.339_981_043_584_856_3, 0.652_145_154_862_546_1], [0.861_136_311_594_052_6, 0.347_854_845_137_453_9]];
const GAUSS_8: [[f64; 2]; 4] = [
    [0.183_434_642_495_649_8, 0.362_683_783_378_362],
    [0.525_532_409_916_329, 0.313_706_645_877_887_3],
    [0.796_666_477_413_626_7, 0.222_381_034_453_374_5],
    [0.960_289_856_497_536_2, 0.101_228_536_290_376_3],
];

/// Two edges lie on one line if the sine of their angle, and their distance divided by their length, are below this.
const ALIGNED: f64 = 1e-9;

/// Smallest part of an edge that is still divided next to a singular point. The part left contributes about the square of it.
const SMALLEST_PART: f64 = 1e-8;

/// Mean of `ln |x - y|` over `x` on the edge `a` and `y` on the edge `b`.
fn mean_logarithm(a: [Vector; 2], b: [Vector; 2]) -> f64 {
    let (along_a, along_b) = (minus(a[1], a[0]), minus(b[1], b[0]));
    let [size_a, size_b] = [along_a, along_b].map(length);
    let (e, f) = (along_a.map(|value| value / size_a), along_b.map(|value| value / size_b));
    let sine = length(cross(e, f));
    let aside = length(cross(minus(a[0], b[0]), f));
    if sine < ALIGNED && aside < ALIGNED * (size_a + size_b) {
        return mean_on_a_line(a.map(|x| dot(minus(x, b[0]), f)), size_b);
    }

    // The mean over `b` is an analytic function of the place on `a`. It is singular at the ends of `b` and where the lines meet, all seen in the complex plane, and the quadrature
    // converges with the distance from there.
    let place = |x: Vector| {
        let way = minus(x, a[0]);
        let along = dot(way, e);
        [along, (dot(way, way) - along * along).max(0.0).sqrt()]
    };
    let closest = if sine < ALIGNED {
        [0.0, f64::INFINITY]
    } else {
        let way = minus(b[0], a[0]);
        let normal = cross(e, f);
        [dot(cross(way, f), normal) / (sine * sine), dot(way, normal).abs() / (sine * sine)]
    };
    let singular = [place(b[0]), place(b[1]), closest];

    let mean_over_b = |s: f64| {
        let x = std::array::from_fn(|i| a[0][i] + s * e[i]);
        let way = minus(x, b[0]);
        let foot = dot(way, f);
        let h = length(cross(way, f));
        let part = |u: f64| {
            let square = u * u + h * h;
            let logarithm = if square > 0.0 { 0.5 * u * square.ln() } else { 0.0 };
            logarithm - u + if h > 0.0 { h * (u / h).atan() } else { 0.0 }
        };
        (part(size_b - foot) - part(-foot)) / size_b
    };
    let mut sum = 0.0;
    let mut open = vec![[0.0, size_a]];
    while let Some([from, to]) = open.pop() {
        let (middle, half) = (f64::midpoint(from, to), 0.5 * (to - from));
        let distance = singular
            .iter()
            .map(|&[at, aside]| ((at - middle).abs() - half).max(0.0).hypot(aside))
            .fold(f64::INFINITY, f64::min);
        if distance < half && half > SMALLEST_PART * size_a {
            open.extend([[from, middle], [middle, to]]);
            continue;
        }
        let rule: &[[f64; 2]] = if distance > 4.0 * half { &GAUSS_4 } else { &GAUSS_8 };
        for &[node, weight] in rule {
            sum += weight * half * (mean_over_b(middle - node * half) + mean_over_b(middle + node * half));
        }
    }
    sum / size_a
}

/// The same for edges on one line: `a` from `from` to `to`, and `b` from 0 to `size`.
fn mean_on_a_line([from, to]: [f64; 2], size: f64) -> f64 {
    // Its second derivative is ln |z|.
    let twice = |z: f64| if z == 0.0 { 0.0 } else { z * z * (0.5 * z.abs().ln() - 0.75) };
    (twice(to) - twice(from) - twice(to - size) + twice(from - size)) / ((to - from) * size)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plane that nearly coincides with a polygon divides it at a line, although more corners are within the tolerance of the plane than can be on a line.
    #[test]
    fn cut_by_a_nearly_coincident_plane() {
        const TOLERANCE: f64 = 1e-11;
        // The corners at x = 0.4 and 0.6 are close to the plane for small slopes, and those at 0 and 1 are not.
        let corners = [[0.0, 0.5], [0.4, 0.0], [0.6, 0.0], [1.0, 0.5], [0.6, 1.0], [0.4, 1.0]];
        let hexagon = Polygon::new(&corners.map(|[x, y]| [x, y, 0.0]));
        let area = |part: &Option<Polygon>| -> f64 {
            part.iter().flat_map(Polygon::triangles).map(|triangle| triangle.area).sum()
        };
        for slope in [1.0, 1e-6, 1e-9, 8e-11, 4e-11, 2.5e-11] {
            let plane = Plane { normal: [slope, 0.0, 1.0], offset: 0.5 * slope };
            for part in hexagon.cut(&plane, TOLERANCE) {
                // Half of the area, which is 0.6.
                assert!((area(&part) - 0.3).abs() < 1e-4, "{slope:e}: {}", area(&part));
            }
        }
    }
}

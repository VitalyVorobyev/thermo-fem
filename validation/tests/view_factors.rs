//! View factors between the faces of a mesh against closed forms and separate integrals.
//!
//! All errors of view factors are absolute, because a view factor is a share of the radiation that leaves a surface. Where a limit is
//! not far below the expected value, the comment tells which mistake the case detects.
//!
//! Where no closed form is given, the expected values come from a separate program. At a point, it clips every polygon against the shadows of all others and takes
//! the exact view factor of what remains from the integral around its boundary. It integrates over the source with adaptive cubature. It reproduces the closed forms
//! below within 1e-7. For nine of the values with shadows, ray casting with 4e7 rays agrees within 1.5 standard deviations, at most 7e-5. The digits in this file are good to about 1e-6.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::f64::consts::{PI, SQRT_2};

use thermo_fem::enclosure::{EnclosureError, ViewFactors};
use thermo_fem::mesh::{Mesh, MeshData, Triangles};
use validation::meshes::{
    Degree, add_outer_faces, add_part, ball, block, cylinder, divide, grid, hollow_sphere,
};
use validation::ties::{Affine, Vector, cross, cuboid, join, length, moved, part, tie, without};

/// Limit for view factors without anything between the surfaces. The meshes have exactly the shape for which the expected value holds, or differ by much less.
const OPEN: f64 = 1e-3;
/// Limit for view factors with shadows.
const SHADOWED: f64 = 1e-3;
/// Limit for the sum over a closed enclosure, for every single face.
const SUM: f64 = 1e-3;
/// Limit for `|A_i F_ij - A_j F_ji|` relative to `A_i F_ij`: rounding.
const RECIPROCITY: f64 = 1e-12;
/// Rounding of view factors that are 0 or 1.
const ROUNDING: f64 = 1e-12;

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];

fn mesh(data: MeshData) -> Mesh {
    Mesh::new(data).expect("valid mesh")
}

/// Area of the flat triangles between which radiation is exchanged: for quadratic elements, four per face.
fn flat_area(mesh: &Mesh, surface: &str) -> f64 {
    let area = |t: [usize; 3]| {
        let [a, b, c] = t.map(|n| mesh.nodes()[n]);
        let edge = |p: Vector| std::array::from_fn(|d| p[d] - a[d]);
        0.5 * length(cross(edge(b), edge(c)))
    };
    let facets = mesh.surface(surface).expect("existing surface").facets();
    let of_face = facets.iter().map(|facet| match *mesh.face_nodes(facet.face).collect::<Vec<_>>() {
        [a, b, c] => area([a, b, c]),
        [a, b, c, ab, bc, ac] => [[a, ab, ac], [ab, b, bc], [ac, bc, c], [ab, bc, ac]].map(area).iter().sum(),
        _ => unreachable!("triangles have three or six nodes"),
    });
    of_face.sum()
}

/// View factors between `surfaces`, after a check of what holds in every arrangement: all lie between 0 and 1, the share to the surroundings is what
/// remains without the covered area, and both directions of each pair belong to the same exchanged heat.
fn view_factors(mesh: &Mesh, surfaces: &[&str], case: &str) -> ViewFactors {
    let factors = ViewFactors::new(mesh, surfaces).unwrap_or_else(|error| panic!("{case}: {error}"));
    let faces: usize =
        surfaces.iter().map(|s| mesh.surface(s).expect("existing surface").facets().len()).sum();
    assert_eq!(factors.face_count(), faces, "{case}: faces");
    for from in surfaces {
        let shares: Vec<_> = surfaces.iter().map(|to| between(&factors, from, to)).collect();
        assert!(shares.iter().all(|f| (-ROUNDING..=1.0 + SUM).contains(f)), "{case}: from {from} {shares:?}");
        let rest = factors.to_surroundings(from).expect("given surface");
        assert!(
            (rest + covered(&factors, from) - (1.0 - shares.iter().sum::<f64>())).abs() < ROUNDING,
            "{case}: {from} to surroundings"
        );
        for (to, share) in surfaces.iter().zip(shares) {
            let there = flat_area(mesh, from) * share;
            let back = flat_area(mesh, to) * between(&factors, to, from);
            assert!(
                (there - back).abs() <= RECIPROCITY * there.max(back),
                "{case}: {from}, {to}: {there} {back}"
            );
        }
    }
    factors
}

fn between(factors: &ViewFactors, from: &str, to: &str) -> f64 {
    factors.between(from, to).unwrap_or_else(|| panic!("no view factor from {from} to {to}"))
}

fn covered(factors: &ViewFactors, surface: &str) -> f64 {
    factors.covered(surface).unwrap_or_else(|| panic!("no covered share of {surface}"))
}

fn check(case: &str, value: f64, expected: f64, limit: f64) {
    let error = value - expected;
    println!("{case}: {value:.7}, expected {expected:.7}, error {error:+.1e}");
    assert!(error.abs() <= limit, "{case}: {value} instead of {expected}, limit {limit:.0e}");
}

/// Every face of a closed enclosure sends everything to the enclosure.
fn check_closed(factors: &ViewFactors, case: &str) {
    println!("{case}: {} faces, largest deficit {:.1e}", factors.face_count(), factors.largest_deficit());
    assert!(factors.largest_deficit() <= SUM, "{case}: deficit {}", factors.largest_deficit());
}

/// View factor from the rectangle `from` to the parallel rectangle `to` at the distance `h`, with sides along the same axes. Both are given as
/// `[x0, x1, y0, y1]`.
///
/// This is the integral of `h² / (π r⁴)` over both areas, divided by the first one. The function in the sum has this integrand as its fourth mixed derivative. For
/// equal rectangles opposite each other, it is the configuration C-11 of Howell's catalogue.
fn parallel(from: [f64; 4], to: [f64; 4], h: f64) -> f64 {
    let corner = |u: f64, v: f64| {
        let [p, q] = [u, v].map(|w| w.hypot(h));
        u * q * (u / q).atan() + v * p * (v / p).atan() - 0.5 * h * h * (u * u + v * v + h * h).ln()
    };
    let mut sum = 0.0;
    for (i, j, k, l) in (0..16).map(|c| (c & 1, c >> 1 & 1, c >> 2 & 1, c >> 3)) {
        let sign = if (i + j + k + l) % 2 == 0 { 1.0 } else { -1.0 };
        sum += sign * corner(from[i] - to[k], from[2 + j] - to[2 + l]);
    }
    sum / (2.0 * PI * (from[1] - from[0]) * (from[3] - from[2]))
}

/// View factor from the rectangle `from`, `[x0, x1, y0, y1]` in the plane z = 0 and facing up, to `to`, `[y0, y1, z0, z1]` in the plane x = 0 and facing
/// towards positive x. No `x` and `z` is negative.
///
/// Derived like [`parallel`], from the integrand `x z / (π r⁴)`. For rectangles of the same width with a common edge, it is the configuration C-14.
fn perpendicular(from: [f64; 4], to: [f64; 4]) -> f64 {
    let corner = |r: f64, d: f64| {
        let square = r * r + d * d;
        // Both terms tend to zero at a common corner.
        if square == 0.0 {
            return 0.0;
        }
        let angle = if r == 0.0 { 0.0 } else { d * r * (d / r).atan() };
        angle - 0.25 * (r * r - d * d) * square.ln()
    };
    let mut sum = 0.0;
    for (i, j, k, l) in (0..16).map(|c| (c & 1, c >> 1 & 1, c >> 2 & 1, c >> 3)) {
        let sign = if (i + j + k + l) % 2 == 0 { 1.0 } else { -1.0 };
        sum += sign * corner(from[i].hypot(to[2 + l]), from[2 + j] - to[k]);
    }
    sum / (2.0 * PI * (from[1] - from[0]) * (from[3] - from[2]))
}

/// View factor from a disc of radius `from` to a coaxial one of radius `to` at the distance `h`: configuration C-41 of Howell's catalogue.
fn discs(from: f64, to: f64, h: f64) -> f64 {
    let x = 1.0 + (h * h + to * to) / (from * from);
    0.5 * (x - (x * x - 4.0 * (to / from).powi(2)).sqrt())
}

const UNIT: [f64; 4] = [0.0, 1.0, 0.0, 1.0];

/// Plate of thickness 0.1 with distorted elements. Its face `name_z1` lies at the height `z` if it faces up, or its face `name_z0` if not.
fn plate(degree: Degree, name: &str, [x0, x1, y0, y1]: [f64; 4], z: f64, up: bool, cells: usize) -> MeshData {
    let [low, high] = if up { [z - 0.1, z] } else { [z, z + 0.1] };
    cuboid(degree, name, [x0, y0, low], [x1, y1, high], [cells, cells, 1])
}

/// Two parallel plates `lower` and `upper` that face each other at the distance `h`, with other bodies between them.
fn facing(degree: Degree, sizes: [[f64; 4]; 2], h: f64, cells: [usize; 2], others: Vec<MeshData>) -> Mesh {
    let lower = plate(degree, "lower", sizes[0], 0.0, true, cells[0]);
    let upper = plate(degree, "upper", sizes[1], h, false, cells[1]);
    mesh(join([lower, upper].into_iter().chain(others)))
}

const FACING: [&str; 2] = ["lower_z1", "upper_z0"];

/// The closed forms above, with the values for a cube, whose six faces see everything.
#[test]
fn closed_forms_are_consistent() {
    let (opposite, adjacent) = (parallel(UNIT, UNIT, 1.0), perpendicular(UNIT, UNIT));
    assert!((opposite - 0.199_824_895_698).abs() < 1e-12, "{opposite}");
    assert!((adjacent - 0.200_043_776_075).abs() < 1e-12, "{adjacent}");
    assert!((opposite + 4.0 * adjacent - 1.0).abs() < 1e-12);
    // The smaller disc receives the same heat in both directions.
    assert!((discs(1.0, 1.5, 1.0) - 1.5_f64.powi(2) * discs(1.5, 1.0, 1.0)).abs() < 1e-12);
}

/// Parallel plates, down to two triangles per plate. Offset plates of different sizes detect a wrong mean over the faces, which have different areas
/// and see different shares. At a gap of 1/100 of the size, the view factor between two points varies by a factor of 10⁸ over a face.
#[test]
fn parallel_plates() {
    let offset = [[0.0, 2.0, 0.0, 1.0], [0.5, 1.5, 0.8, 2.0]];
    let wide = [0.0, 2.0, 0.0, 1.0];
    let cases = [
        ("cube", [UNIT; 2], 1.0),
        ("offset", offset, 0.7),
        ("wide", [wide; 2], 0.5),
        ("gap", [UNIT; 2], 0.01),
    ];
    for degree in DEGREES {
        for (name, sizes, h) in cases {
            for cells in [1, 3] {
                let case = format!("{name}, {degree:?}, {cells} cells");
                let mesh = facing(degree, sizes, h, [cells, cells + 1], vec![]);
                let factors = view_factors(&mesh, &FACING, &case);
                check(
                    &case,
                    between(&factors, "lower_z1", "upper_z0"),
                    parallel(sizes[0], sizes[1], h),
                    OPEN,
                );
            }
        }
    }
}

/// Two triangles opposite 800 that are 20 times smaller, at the distance of their size.
#[test]
fn faces_of_very_different_sizes() {
    let mesh = facing(Degree::Linear, [UNIT; 2], 0.05, [1, 20], vec![]);
    let factors = view_factors(&mesh, &FACING, "1:20");
    check("1:20", between(&factors, "lower_z1", "upper_z0"), parallel(UNIT, UNIT, 0.05), OPEN);
}

/// The single triangles of two plates with the gap 1/100. The diagonals of both squares lie opposite each other.
#[test]
fn single_triangles_at_a_small_gap() {
    let lower = part(block(Degree::Linear, [1.0, 1.0, 0.1], [1; 3], 0.0), "lower");
    let upper = part(
        moved(block(Degree::Linear, [1.0, 1.0, 0.1], [1; 3], 0.0), |[x, y, z]| [x, y, z + 0.11]),
        "upper",
    );
    let mut data = join([lower, upper]);
    for (whole, name) in [("lower_z1", "from"), ("upper_z0", "opposite")] {
        add_part(&mut data, whole, name, |[x, y, _]| x > y);
    }
    add_part(&mut data, "upper_z0", "beside", |[x, y, _]| x < y);
    let factors = view_factors(&mesh(data), &["from", "opposite", "beside"], "single triangles");
    check("opposite", between(&factors, "from", "opposite"), 0.967_199_5, OPEN);
    check("beside", between(&factors, "from", "beside"), 0.013_217_1, OPEN);
}

/// Body with a floor of the length `depth` and a wall of the height `height` along their common edge, both 1 wide, and with `cells` along each side.
fn corner(degree: Degree, depth: f64, height: f64, cells: usize) -> MeshData {
    let planes = |low: f64, size: f64| -> Vec<f64> {
        let inside = (0..=cells).map(|i| size * i as f64 / cells as f64);
        (low < 0.0).then_some(low).into_iter().chain(inside).collect()
    };
    let (x, y, z) = (planes(-0.1, depth), planes(0.0, 1.0), planes(-0.1, height));
    let mut data = without(&grid(degree, [&x, &y, &z]), |x| x[0] > 0.0 && x[2] > 0.0);
    add_outer_faces(&mut data, "floor", |x| x[2] == 0.0);
    add_outer_faces(&mut data, "wall", |x| x[0] == 0.0);
    data
}

/// A floor and a wall with a common edge (configuration C-14 for the same width). The integrand for two points is not bounded there, which breaks simple quadrature.
#[test]
fn perpendicular_plates() {
    for degree in DEGREES {
        for (depth, height) in [(1.0, 1.0), (1.5, 0.5)] {
            for cells in [1, 3] {
                let case = format!("corner {depth} x {height}, {degree:?}, {cells} cells");
                let factors =
                    view_factors(&mesh(corner(degree, depth, height, cells)), &["floor", "wall"], &case);
                let expected = perpendicular([0.0, depth, 0.0, 1.0], [0.0, 1.0, 0.0, height]);
                check(&case, between(&factors, "floor", "wall"), expected, OPEN);
            }
        }
    }
}

/// A wall, as a separate body, that continues below the plane of the floor. It counts only as far as it lies above, also where that plane cuts through a face.
#[test]
fn wall_partly_below_the_floor() {
    for degree in DEGREES {
        for (floor, wall) in
            [([0.2, 1.2, 0.0, 1.0], [0.0, 1.0, -0.5, 0.5]), ([0.5, 1.5, 0.0, 1.0], [-0.5, 0.5, -0.4, 1.0])]
        {
            let expected = perpendicular(floor, [wall[0], wall[1], 0.0, wall[3]]);
            for cells in [1, 3] {
                let case = format!("wall {wall:?}, {degree:?}, {cells} cells");
                let body = cuboid(
                    degree,
                    "wall",
                    [-0.1, wall[0], wall[2]],
                    [0.0, wall[1], wall[3]],
                    [1, cells, cells],
                );
                let mesh = mesh(join([plate(degree, "floor", floor, 0.0, true, cells), body]));
                let factors = view_factors(&mesh, &["floor_z1", "wall_x1"], &case);
                check(&case, between(&factors, "floor_z1", "wall_x1"), expected, OPEN);
            }
        }
    }
}

/// A floor and a wall side by side, each mostly behind the plane of the other one. They see each other only from strips of 0.1 out of 2, and a cube of 0.003 with many faces is in the way. It hides 0.692 % of the radiation according to
/// separate ray casting, with a standard error of 0.003 %. Points spread over the whole faces miss the strips, and the result would be 0 or half as large.
#[test]
fn narrow_strips_behind_a_small_part() {
    let strips = perpendicular([0.0, 0.1, 0.0, 1.0], [1.05, 2.05, 0.0, 0.1]);
    for degree in DEGREES {
        let floor = plate(degree, "floor", [-1.9, 0.1, 0.0, 1.0], 0.0, true, 1);
        let wall = cuboid(degree, "wall", [-0.1, 1.05, -1.9], [0.0, 2.05, 0.1], [1; 3]);
        let low = [0.02, 1.02, 0.02];
        let cube = cuboid(degree, "cube", low, low.map(|x| x + 0.003), [4; 3]);
        let factors = view_factors(&mesh(join([floor, wall, cube])), &["floor_z1", "wall_x1"], "strips");
        // The part of the floor behind the wall sees nothing of it.
        let (value, expected) =
            (between(&factors, "floor_z1", "wall_x1"), strips * 0.1 / 2.0 * (1.0 - 0.006_92));
        println!("strips, {degree:?}: {value:.4e}, expected {expected:.4e}, ratio {:.4}", value / expected);
        assert!((value / expected - 1.0).abs() < 2e-3, "{value} instead of {expected}");
    }
}

/// A thin plate with many faces reaches by 0.05 into the space between two coarse squares. A few points on these miss it, and the result would be that without the plate.
///
/// It hides 0.0012462: the integral of `1 / (π r⁴)` over all lines between both squares that cross the middle plane there, calculated separately with Gauss's rule. Over the whole plane, the same program gives the closed form
/// 0.1998249.
#[test]
fn edge_of_a_fine_part() {
    for degree in DEGREES {
        let fine = cuboid(degree, "fine", [-0.2, -0.1, 0.5 - 5e-7], [0.05, 1.1, 0.5 + 5e-7], [5, 12, 1]);
        let mesh = facing(degree, [UNIT; 2], 1.0, [1; 2], vec![fine]);
        let factors = view_factors(&mesh, &FACING, "edge");
        let expected = parallel(UNIT, UNIT, 1.0) - 0.001_246_2;
        check(&format!("edge, {degree:?}"), between(&factors, FACING[0], FACING[1]), expected, 1e-4);
    }
}

/// Faces that cannot see each other have the view factor zero, not only a small one: in one plane, back to back, and on the sides of one body that
/// look away from each other.
#[test]
fn faces_that_look_away_see_nothing() {
    for degree in DEGREES {
        // Touches the lower plate along a part of an edge.
        let beside = plate(degree, "beside", [1.0, 2.0, -0.3, 0.9], 0.0, true, 2);
        // The faces `upper_z0` and `lower_z1` look at each other, `upper_z1` and `lower_z0` away from each other.
        let mesh = facing(degree, [UNIT; 2], 0.5, [2, 3], vec![beside]);
        let surfaces = ["lower_z0", "lower_z1", "upper_z0", "upper_z1", "beside_z1"];
        let factors = view_factors(&mesh, &surfaces, "look away");
        for (a, b) in [
            ("lower_z1", "beside_z1"),
            ("lower_z1", "lower_z0"),
            ("lower_z0", "upper_z1"),
            ("lower_z1", "upper_z1"),
            ("lower_z0", "upper_z0"),
        ] {
            assert_eq!([between(&factors, a, b), between(&factors, b, a)], [0.0; 2], "{degree:?}: {a}, {b}");
        }
        for surface in surfaces {
            assert_eq!(between(&factors, surface, surface), 0.0, "{degree:?}: {surface} is flat");
        }
        assert!(between(&factors, "upper_z0", "beside_z1") > 0.05, "seen at an angle");
    }
}

/// Nothing that leaves a convex body returns to it, also from curved quadratic faces.
#[test]
fn convex_bodies_do_not_see_themselves() {
    for degree in DEGREES {
        let factors = view_factors(&mesh(ball(degree, 1)), &["sphere"], "ball");
        assert!(between(&factors, "sphere", "sphere").abs() < ROUNDING, "{degree:?}");
        assert!((factors.to_surroundings("sphere").expect("given surface") - 1.0).abs() < ROUNDING);
        assert!((factors.largest_deficit() - 1.0).abs() < ROUNDING, "{degree:?}: everything leaves");
    }
}

/// Coaxial discs. The polygons have the area of the circles, and the view factor of these polygons differs from that of the circles by 7e-6. Corners on the
/// circles would use up the limit: 2.4e-3 with 24 sectors, and below it only from 48 (5.9e-4).
#[test]
fn coaxial_discs() {
    for degree in DEGREES {
        let lower = part(cylinder(degree, &[0.5, 1.0], &[-0.1, 0.0], 24), "lower");
        let upper = part(cylinder(degree, &[0.75, 1.5], &[1.0, 1.1], 24), "upper");
        let factors = view_factors(&mesh(join([lower, upper])), &["lower_top", "upper_bottom"], "discs");
        let value = between(&factors, "lower_top", "upper_bottom");
        check(&format!("discs, {degree:?}"), value, discs(1.0, 1.5, 1.0), OPEN);
    }
}

/// Concentric spheres with the radii 0.5 and 1 (configuration C-135 of Howell's catalogue). A convex body in a cavity sends everything to it, and by reciprocity gets the
/// share `A₁ / A₂` of what the cavity sends. This holds for polyhedra too, so there is no error from flat triangles. With the same triangles on both spheres, the
/// share is exactly `(r₁ / r₂)²`.
#[test]
fn concentric_spheres() {
    for degree in DEGREES {
        for levels in [[1, 1], [2, 2], [1, 2], [2, 1]] {
            let case = format!("spheres, {degree:?}, {levels:?}");
            let inner = part(moved(ball(degree, levels[0]), |x| x.map(|v| 0.5 * v)), "inner");
            let outer = part(hollow_sphere(degree, [1.0, 1.3], levels[1]), "outer");
            let mesh = mesh(join([inner, outer]));
            let factors = view_factors(&mesh, &["inner_sphere", "outer_bottom"], &case);
            let share = flat_area(&mesh, "inner_sphere") / flat_area(&mesh, "outer_bottom");
            if levels[0] == levels[1] {
                assert!((share - 0.25).abs() < 1e-12, "{case}: similar polyhedra");
            }
            check(&case, between(&factors, "inner_sphere", "outer_bottom"), 1.0, OPEN);
            check(&case, between(&factors, "outer_bottom", "inner_sphere"), share, OPEN);
            check(&case, between(&factors, "outer_bottom", "outer_bottom"), 1.0 - share, OPEN);
            check_closed(&factors, &case);
        }
    }
}

/// The eight faces of the smallest spherical cavity of quadratic elements are concave, and each sees itself. They form the same polyhedron as the 32 linear faces
/// of the next finer mesh. Without the view of a face to itself, every sum would be wrong by 0.05. On a true sphere, all of these values are 1/8.
#[test]
fn concave_faces_see_themselves() {
    let expected = [("+++", 0.050_539_7), ("-++", 0.135_201_5), ("--+", 0.136_055_9), ("---", 0.135_688_1)];
    for (degree, level) in [(Degree::Quadratic, 0), (Degree::Linear, 1)] {
        let mut data = hollow_sphere(degree, [1.0, 2.0], level);
        let octants: Vec<String> =
            (0..8).map(|i| (0..3).map(|d| if i >> d & 1 == 0 { '+' } else { '-' }).collect()).collect();
        for octant in &octants {
            add_part(&mut data, "bottom", octant, |x| {
                octant.chars().zip(x).all(|(sign, v)| (sign == '+') == (v > 0.0))
            });
        }
        let names: Vec<_> = octants.iter().map(String::as_str).collect();
        let case = format!("cavity, {degree:?}");
        let factors = view_factors(&mesh(data), &names, &case);
        check_closed(&factors, &case);
        for (to, expected) in expected {
            check(&format!("{case} to {to}"), between(&factors, "+++", to), expected, OPEN);
        }
    }
}

/// Square plates at the distance 1 with a smaller one of 0.5 x 0.5 at 0.75 from the lower one. Seen from any point of the lower plate, the shadow of a thin
/// blocking plate just fits on the upper plate, so the view factor is the one without it less that to the blocking plate. Without a shadow it would be 0.1998.
///
/// Every part has a thickness. A plate of 1e-6 has the closed form of a thin one; for 0.05 the sides cast a shadow too, which takes off another 1.5e-3.
#[test]
fn plate_between_plates() {
    let middle = [0.25, 0.75, 0.25, 0.75];
    let closed_form = parallel(UNIT, UNIT, 1.0) - parallel(UNIT, middle, 0.75);
    assert!((closed_form - 0.115_620_602).abs() < 1e-9, "{closed_form}");
    for degree in DEGREES {
        for (thickness, expected) in [(1e-6, closed_form), (0.05, 0.114_108_1)] {
            for cells in [2, 4] {
                let case = format!("blocked by {thickness}, {degree:?}, {cells} cells");
                let blocker =
                    cuboid(degree, "blocker", [0.25, 0.25, 0.75], [0.75, 0.75, 0.75 + thickness], [2, 2, 1]);
                let mesh = facing(degree, [UNIT; 2], 1.0, [cells, cells + 1], vec![blocker]);
                let factors = view_factors(&mesh, &FACING, &case);
                let value = between(&factors, "lower_z1", "upper_z0");
                check(&case, value, expected, SHADOWED);

                // A face casts its shadow whether it takes part in the exchange or not.
                let all = ["lower_z1", "blocker_z0", "upper_z0"];
                let with_blocker = view_factors(&mesh, &all, &case);
                check(&case, between(&with_blocker, "lower_z1", "upper_z0"), value, ROUNDING);
                let to_blocker = between(&with_blocker, "lower_z1", "blocker_z0");
                check(&format!("{case}, to the blocker"), to_blocker, parallel(UNIT, middle, 0.75), OPEN);
            }
        }
    }
}

/// A plate that is a little larger than both others hides them from each other completely. Rays through the edges between its triangles must not pass.
#[test]
fn hidden_plate() {
    for (degree, thickness) in [(Degree::Linear, 1e-6), (Degree::Quadratic, 1e-6), (Degree::Linear, 0.1)] {
        let (low, high) = ([-0.1, -0.1, 0.5], [1.1, 1.1, 0.5 + thickness]);
        let blocker = cuboid(degree, "blocker", low, high, [4, 4, 1]);
        let mesh = facing(degree, [UNIT; 2], 1.0, [4, 4], vec![blocker]);
        let value = between(&view_factors(&mesh, &FACING, "hidden"), "lower_z1", "upper_z0");
        assert!(value.abs() < 1e-9, "{degree:?}, {thickness}: {value}");
    }
}

/// Two plates whose shadows overlap. Taking off both shadows in full would give 0.0017 instead of 0.0453.
#[test]
fn overlapping_shadows() {
    for degree in DEGREES {
        let others = vec![
            cuboid(degree, "first", [0.1, 0.2, 0.3], [0.6, 0.8, 0.35], [2, 2, 1]),
            cuboid(degree, "second", [0.4, 0.1, 0.6], [0.9, 0.7, 0.65], [2, 2, 1]),
        ];
        let mesh = facing(degree, [UNIT; 2], 1.0, [3, 4], others);
        let factors = view_factors(&mesh, &FACING, "overlapping");
        let case = format!("overlapping shadows, {degree:?}");
        check(&case, between(&factors, "lower_z1", "upper_z0"), 0.045_297_5, SHADOWED);
    }
}

/// A box that stands on the lower plate covers a quarter of it, with faces that do not match. Covered points see nothing but the box, so the mean over the whole
/// plate is 3/4 of that over the free part, which is 0.1084227. A tie between both changes nothing. If covered points saw through the box, it would be 0.1384.
#[test]
fn box_on_a_plate() {
    for degree in DEGREES {
        for (cells, is_tied) in [(3, false), (4, false), (4, true)] {
            let case = format!("standing box, {degree:?}, {cells} cells, tied: {is_tied}");
            let standing = cuboid(degree, "box", [0.25, 0.25, 0.0], [0.75, 0.75, 0.5], [2, 2, 2]);
            let lower = plate(degree, "lower", UNIT, 0.0, true, cells);
            let upper = plate(degree, "upper", UNIT, 1.0, false, cells);
            let ties = if is_tied { vec![tie("foot", "box_z0", "lower_z1")] } else { vec![] };
            let mesh = Mesh::with_ties(join([lower, upper, standing]), &ties).expect("valid mesh");
            let factors = view_factors(&mesh, &["lower_z1", "upper_z0", "box_x0", "box_z1"], &case);
            for (from, to, expected, limit) in [
                ("lower_z1", "upper_z0", 0.081_317_0, SHADOWED),
                ("box_x0", "lower_z1", 0.181_034_4, SHADOWED),
                ("box_z1", "upper_z0", 0.517_653_1, OPEN),
                ("box_x0", "upper_z0", 0.018_868_1, OPEN),
            ] {
                check(&format!("{case}, {from} to {to}"), between(&factors, from, to), expected, limit);
            }
            assert!((covered(&factors, "lower_z1") - 0.25).abs() < ROUNDING, "{case}: covered plate");
            assert!(covered(&factors, "box_x0").abs() < ROUNDING, "{case}: free side");
        }
    }
}

/// The same box, turned and sunk by 0.1 into the plate. Its sides cut through the faces of the plate, and a fifth of each is inside. All faces are flat, so the covered areas are exact.
#[test]
fn box_sunk_into_a_plate() {
    for degree in DEGREES {
        let case = format!("sunk box, {degree:?}");
        let (sin, cos) = 0.3_f64.sin_cos();
        let turned = |[x, y, z]: Vector| [0.5 + cos * x - sin * y, 0.5 + sin * x + cos * y, z];
        let standing = cuboid(degree, "box", [-0.25, -0.25, -0.1], [0.25, 0.25, 0.4], [2, 2, 2]);
        let lower = cuboid(degree, "lower", [0.0, 0.0, -0.2], [1.0, 1.0, 0.0], [3, 3, 1]);
        let mesh = mesh(join([lower, moved(standing, turned)]));
        let factors = view_factors(&mesh, &["lower_z1", "box_x0", "box_z0", "box_z1"], &case);
        check(&case, covered(&factors, "lower_z1"), 0.25, 1e-9);
        check(&case, covered(&factors, "box_x0"), 0.2, 1e-9);
        check(&case, covered(&factors, "box_z0"), 1.0, ROUNDING);
        check(&case, covered(&factors, "box_z1"), 0.0, ROUNDING);
    }
}

/// This box has a row of nodes exactly in the plane of the plate. Its faces only touch the plane there, and none cuts through it.
#[test]
fn box_with_edges_in_the_plane_of_a_plate() {
    for degree in DEGREES {
        for cells in [1, 3, 8] {
            let case = format!("box with edges in the plane, {degree:?}, {cells} cells");
            let standing = grid(degree, [&[0.22, 0.72], &[0.27, 0.77], &[-0.1, 0.0, 0.4]]);
            let lower = cuboid(degree, "lower", [0.0, 0.0, -0.2], [1.0, 1.0, 0.0], [cells, cells, 1]);
            let mesh = mesh(join([lower, part(standing, "box")]));
            let factors = view_factors(&mesh, &["lower_z1", "box_x0"], &case);
            check(&case, covered(&factors, "lower_z1"), 0.25, 1e-9);
            check(&case, covered(&factors, "box_x0"), 0.2, 1e-9);
        }
    }
}

/// A spacer between two plates touches both. It blocks the view between the areas that it covers, although none of its sides is between them. In a second arrangement, it ends inside both plates.
///
/// The expected values come from a separate program. A ray between the plates passes the spacer exactly if its projection onto the plates passes the square, so the visible part is a polygon. Ray casting gives the same, with standard errors of 3e-5.
#[test]
fn spacer_between_plates() {
    for (width, expected) in [(0.5, 0.361_31), (0.9, 0.021_61), (1.2, 0.0)] {
        for (degree, cells) in [(Degree::Linear, 1), (Degree::Linear, 3), (Degree::Quadratic, 2)] {
            for depth in [0.0, 0.03] {
                let case = format!("spacer of {width}, {degree:?}, {cells} cells, {depth} deep");
                let [low, high] = [0.5 - 0.5 * width, 0.5 + 0.5 * width];
                let spacer =
                    cuboid(degree, "spacer", [low, low, -depth], [high, high, 0.2 + depth], [2, 2, 1]);
                let lower = cuboid(degree, "lower", [0.0, 0.0, -0.1], [1.0, 1.0, 0.0], [cells, cells, 1]);
                let upper = cuboid(degree, "upper", [0.0, 0.0, 0.2], [1.0, 1.0, 0.3], [cells, cells, 1]);
                let mesh = mesh(join([lower, upper, spacer]));
                let factors = view_factors(&mesh, &["lower_z1", "upper_z0", "spacer_x0"], &case);
                check(&case, covered(&factors, "lower_z1"), f64::min(width * width, 1.0), 1e-9);
                check(&case, between(&factors, "lower_z1", "upper_z0"), expected, SHADOWED);
            }
        }
    }
}

/// A shield between two plates leaves only a strip of 0.03 open at their edges. In large faces, no point of the integration rule is so close to an edge, and what passes there is easily missed. The expected values come from separate
/// ray casting with 8e7 rays and have a standard error of 3e-5.
#[test]
fn gaps_beside_a_shield() {
    for (distance, expected) in [(0.1, 0.030_47), (0.02, 0.081_93)] {
        for cells in [1, 2, 8] {
            let case = format!("shield, distance {distance}, {cells} cells");
            let [low, high] = [0.5 * distance - 0.0005, 0.5 * distance + 0.0005];
            let shield = cuboid(Degree::Linear, "shield", [0.03, 0.03, low], [0.97, 0.97, high], [1; 3]);
            let mesh = facing(Degree::Linear, [UNIT; 2], distance, [cells; 2], vec![shield]);
            let factors = view_factors(&mesh, &FACING, &case);
            check(&case, between(&factors, "lower_z1", "upper_z0"), expected, 2e-4);
        }
    }
}

/// Room of 1 x 1 x `height` with walls of 0.2 and their surfaces `room_x0` to `room_z1`.
fn room(height: f64, cells: usize) -> MeshData {
    let size = [1.0, 1.0, height];
    let planes = size.map(|size| {
        let inside = (0..=cells).map(|i| size * i as f64 / cells as f64);
        [-0.2].into_iter().chain(inside).chain([size + 0.2]).collect::<Vec<_>>()
    });
    let is_inside = |x: Vector| x.iter().zip(size).all(|(x, size)| (-1e-9..size + 1e-9).contains(x));
    let mut room = without(&grid(Degree::Linear, [&planes[0], &planes[1], &planes[2]]), is_inside);
    for (d, axis) in ["x", "y", "z"].into_iter().enumerate() {
        for (side, at) in [(0, 0.0), (1, size[d])] {
            let select = |x: Vector| is_inside(x) && (x[d] - at).abs() < 1e-9;
            add_outer_faces(&mut room, &format!("{axis}{side}"), select);
        }
    }
    part(room, "room")
}

/// Names of the six sides of a cuboid.
fn sides(name: &str) -> impl Iterator<Item = String> {
    ["x0", "x1", "y0", "y1", "z0", "z1"].into_iter().map(move |side| format!("{name}_{side}"))
}

/// Three flush faces with steps between them. The first and the last one can be too far apart for contact, although both are in contact with the one between them.
#[test]
fn stacked_flush_faces() {
    let steps = [0.0, 4e-11, 8e-11, 1.6e-10, 2.4e-10, -8e-11, -1.6e-10];
    for (first, second) in steps.iter().flat_map(|&first| steps.map(|second| (first, second))) {
        let case = format!("steps {first:e} and {second:e}");
        let inserts = [[[0.3, 0.3, -0.1], [0.6, 0.7, first]], [[0.35, 0.25, -0.1], [0.7, 0.6, second]]];
        let factors = furnished(&inserts, 1, &case);
        // Of the three faces, as much is covered as lies in others: 0.12 and 0.1225 m² of the plate and the 0.075 m² that the inserts have in common, which two of the three lose.
        let common = covered(&factors, "room_z0")
            + 0.12 * covered(&factors, "box0_z1")
            + 0.1225 * covered(&factors, "box1_z1");
        check(&case, common, 0.12 + 0.1225, 1e-8);
    }
}

/// View factors of all sides of a unit room and of the cuboids `boxes` in it, given by two corners. What the room should lose is lost nowhere: every face sends everything to the enclosure.
fn furnished(boxes: &[[Vector; 2]], cells: usize, case: &str) -> ViewFactors {
    let factors = furnished_with_noise(boxes, cells, 0.0, 0, case);
    check_closed(&factors, case);
    factors
}

/// The same with every coordinate of every part changed by up to `noise`, as if it were rounded. `seed` selects the random numbers.
fn furnished_with_noise(
    boxes: &[[Vector; 2]],
    cells: usize,
    noise: f64,
    seed: u64,
    case: &str,
) -> ViewFactors {
    let names: Vec<String> = (0..boxes.len()).map(|i| format!("box{i}")).collect();
    let parts = names
        .iter()
        .zip(boxes)
        .map(|(name, [low, high])| cuboid(Degree::Linear, name, *low, *high, [2, 2, 2]));
    let mut data = join(parts.chain([room(1.0, cells)]));
    let mut state = seed;
    for coordinate in data.nodes.iter_mut().flatten() {
        // Multiplier of Knuth's MMIX generator, whose upper bits are random enough.
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        *coordinate += noise * ((state >> 11) as f64 / (1_u64 << 52) as f64 - 1.0);
    }
    let all: Vec<String> = names.iter().map(String::as_str).chain(["room"]).flat_map(sides).collect();
    let all: Vec<&str> = all.iter().map(String::as_str).collect();
    view_factors(&mesh(data), &all, case)
}

/// Parts that touch, with coordinates that are rounded. Whether a gap still counts as contact depends on the digits, but both faces must agree, or the radiation from one of them is lost.
#[test]
fn rounded_coordinates() {
    check_rounded(&[1e-11, 5e-11, 3e-10], 1);
}

#[test]
#[ignore = "slow: more digits and random numbers"]
fn rounded_coordinates_in_many_cases() {
    check_rounded(&[1e-13, 1e-12, 1e-11, 3e-11, 5e-11, 1e-10, 3e-10, 1e-9, 1e-7], 3);
}

fn check_rounded(noises: &[f64], seeds: u64) {
    let on_the_floor = [[0.3, 0.3, 0.0], [0.6, 0.7, 0.3]];
    let arrangements: [(&str, &[[Vector; 2]]); 7] = [
        ("box", &[on_the_floor]),
        ("column", &[[[0.3, 0.3, 0.0], [0.6, 0.7, 1.0]]]),
        ("stack", &[on_the_floor, [[0.35, 0.4, 0.3], [0.7, 0.65, 0.5]]]),
        ("insert", &[[[0.3, 0.3, -0.1], [0.6, 0.7, 0.0]]]),
        ("overlapping", &[[[0.2, 0.2, 0.0], [0.6, 0.6, 0.3]], [[0.5, 0.3, 0.1], [0.8, 0.5, 0.3]]]),
        ("three in a plane", &[[[0.3, 0.3, -0.1], [0.6, 0.7, 0.0]], [[0.35, 0.25, -0.1], [0.7, 0.6, 0.0]]]),
        ("at a wall", &[[[0.8, 0.6, 0.1], [1.0, 1.1, 0.6]], [[0.9, 0.4, 0.5], [1.0, 0.9, 1.0]]]),
    ];
    let mut failed = Vec::new();
    for (name, boxes) in arrangements {
        for &noise in noises {
            for seed in 0..seeds {
                let case = format!("{name}, rounded to {noise:e}, seed {seed}");
                let factors = furnished_with_noise(boxes, 1, noise, seed, &case);
                let deficit = factors.largest_deficit();
                if deficit > SUM {
                    println!("{case}: deficit {deficit:.1e}");
                    failed.push(case);
                }
            }
        }
    }
    assert!(failed.is_empty(), "{} cases: {failed:?}", failed.len());
}

/// A box above the floor with a gap from far below to far above the rounding of coordinates. Through a gap that counts as open, the floor sees the box where it would else be covered.
#[test]
fn smallest_gaps() {
    for cells in [1, 3] {
        for gap in [0.0, 1e-12, 5e-12, 9e-12, 1.1e-11, 2e-11, 9e-11, 1.1e-10, 2e-10, 1e-9, 1e-6] {
            let case = format!("gap of {gap:e}, {cells} cells");
            let lying = [[0.3, 0.3, gap], [0.6, 0.7, 0.3]];
            let factors = furnished(&[lying], cells, &case);
            let below = covered(&factors, "room_z0") + between(&factors, "room_z0", "box0_z0");
            check(&case, below, 0.12, 1e-6);
            // Another one through floor and ceiling cuts into a box that ends at a gap below the ceiling.
            let through = [[0.1, 0.1, -0.05], [0.5, 0.9, 1.05]];
            furnished(&[through, [[0.47, 0.2, -0.05], [0.8, 0.8, 1.0 - gap]]], cells, &case);
        }
    }
}

/// Parts that are sunk into others until their faces are flush, exactly or with a small step up or down. The common area radiates once.
#[test]
fn flush_faces() {
    let steps = [0.0, 2e-11, -2e-11, 8e-11, -8e-11, 2e-10, -2e-10];
    for (cells, step) in [1, 3].into_iter().flat_map(|cells| steps.map(|step| (cells, step))) {
        let case = format!("flush, {cells} cells, step of {step:e}");
        let factors = furnished(&[[[0.3, 0.3, -0.1], [0.6, 0.7, step]]], cells, &case);
        let common = covered(&factors, "room_z0") + 0.12 * covered(&factors, "box0_z1");
        check(&case, common, 0.12, 1e-9);
        let overlapping = [[[0.2, 0.2, 0.0], [0.6, 0.6, 0.3]], [[0.5, 0.3, 0.1], [0.8, 0.5, 0.3 + step]]];
        let factors = furnished(&overlapping, cells, &case);
        let common = 0.16 * covered(&factors, "box0_z1") + 0.06 * covered(&factors, "box1_z1");
        check(&case, common, 0.02, 1e-9);
    }
}

/// A chip of 0.01 x 0.01 x 0.003 and another part beside it on the floor of a unit room, which is a single cell wide. From the whole floor, hardly any point sees where the exchange takes place. The expected values come
/// from separate ray casting with 8e7 rays and have a standard error of 4e-5 and 6e-5.
#[test]
fn chip_on_a_coarse_floor() {
    const S: f64 = 0.01;
    let chip = cuboid(Degree::Linear, "chip", [0.41, 0.43, 0.0], [0.41 + S, 0.43 + S, 0.3 * S], [2, 2, 1]);
    let beside = ([0.41 + 1.5 * S, 0.43 - 0.5 * S, 0.0], [0.41 + 2.0 * S, 0.43 + 1.5 * S, 2.0 * S]);
    let beside = cuboid(Degree::Linear, "part", beside.0, beside.1, [1, 2, 2]);
    for cells in [1, 4] {
        let case = format!("chip, {cells} cells");
        let names: Vec<String> = ["room", "chip", "part"].into_iter().flat_map(sides).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let mesh = mesh(join([room(1.0, cells), chip.clone(), beside.clone()]));
        let factors = view_factors(&mesh, &names, &case);
        check(&case, between(&factors, "chip_x1", "room_z0"), 0.369_66, 2e-4);
        check(&case, between(&factors, "part_x0", "room_z0"), 0.405_90, 3e-4);
        assert!((covered(&factors, "chip_z0") - 1.0).abs() < ROUNDING, "{case}: covered chip");
        check_closed(&factors, &case);
    }
}

/// Eight thin fins stand on the floor of a room whose walls are one cell wide. Every wall sees the others between the fins.
#[test]
fn fins_in_a_coarse_room() {
    let names: Vec<String> = (0..8).map(|i| format!("fin{i}")).collect();
    let fin = |(i, name): (usize, &String)| {
        let x = 0.06 + 0.115 * i as f64;
        cuboid(Degree::Linear, name, [x, 0.1, 0.0], [x + 0.01, 0.9, 0.4], [1, 1, 1])
    };
    let mesh = mesh(join(names.iter().enumerate().map(fin).chain([room(0.5, 1)])));
    let all: Vec<String> = names.iter().map(String::as_str).chain(["room"]).flat_map(sides).collect();
    let all: Vec<&str> = all.iter().map(String::as_str).collect();
    let factors = view_factors(&mesh, &all, "fins");
    let feet = 8.0 * 0.01 * 0.8;
    assert!((covered(&factors, "room_z0") - feet).abs() < ROUNDING, "feet of the fins");
    assert!(factors.largest_uncertainty() > 0.0, "the limit for the error is too strict for these faces");
    check_closed(&factors, "fins");
}

/// A slit of 0.1 x 1 in a plate halfway between a unit square and a square of 3 x 3, which takes everything that passes. For a thin plate, this is the view
/// factor to the opening, 0.0479. A plate as thick as the slit is wide lets only 0.0264 through. Single rays between the centres of faces miss the slit.
#[test]
fn slit_between_plates() {
    let opening = parallel(UNIT, [0.45, 0.55, 0.0, 1.0], 0.5);
    for degree in DEGREES {
        for (thickness, expected) in [(1e-6, opening), (0.1, 0.026_416_0)] {
            let case = format!("slit, {degree:?}, thickness {thickness}");
            let planes = [
                vec![-0.6, 0.0, 0.45, 0.55, 1.0, 1.6],
                vec![-0.6, 0.0, 0.5, 1.0, 1.6],
                vec![0.5, 0.5 + thickness],
            ];
            let is_open = |x: Vector| (0.45..0.55).contains(&x[0]) && (0.0..1.0).contains(&x[1]);
            let blocker = part(without(&grid(degree, [&planes[0], &planes[1], &planes[2]]), is_open), "slit");
            let sizes = [UNIT, [-1.0, 2.0, -1.0, 2.0]];
            let mesh = facing(degree, sizes, 1.0, [3, 4], vec![blocker]);
            let factors = view_factors(&mesh, &FACING, &case);
            check(&case, between(&factors, "lower_z1", "upper_z0"), expected, SHADOWED);
        }
    }
}

/// Coaxial discs of radius 1 and 1.5 at the distance 1.5 with one of radius 0.5 at 1 from the smaller one. Its shadow lies within the larger disc, at most 1.25 from the
/// axis, so the closed form is the difference of two pairs of discs. Without the shadow it would be 0.445. A thickness of 0.01 takes off another 2.8e-4.
#[test]
fn disc_between_discs() {
    let expected = discs(1.0, 1.5, 1.5) - discs(1.0, 0.5, 1.0);
    assert!((expected - 0.327_896_104).abs() < 1e-9, "{expected}");
    for degree in DEGREES {
        let lower = part(cylinder(degree, &[0.5, 1.0], &[-0.1, 0.0], 24), "lower");
        let upper = part(cylinder(degree, &[0.75, 1.5], &[1.5, 1.6], 24), "upper");
        let blocker = part(cylinder(degree, &[0.5], &[1.0, 1.01], 24), "blocker");
        let mesh = mesh(join([lower, upper, blocker]));
        let factors = view_factors(&mesh, &["lower_top", "upper_bottom"], "disc between discs");
        let value = between(&factors, "lower_top", "upper_bottom");
        check(&format!("disc between discs, {degree:?}"), value, expected, SHADOWED);
    }
}

/// Rings from 0.5 to 1 at the distance 1 around a cylinder that joins both discs (configuration C-53 of Howell's catalogue, 0.2035908). With 24 sectors,
/// the polygons have 0.2031241. Without the cylinder in the way it would be 0.2539.
#[test]
fn rings_around_a_cylinder() {
    for degree in DEGREES {
        // Centroids of elements lie at most 0.38 from the axis in the core, and at least 0.62 outside.
        let is_gap = |x: Vector| x[0].hypot(x[1]) > 0.5 && x[2] > 0.0 && x[2] < 1.0;
        let mut data = without(&cylinder(degree, &[0.5, 1.0], &[-0.1, 0.0, 0.5, 1.0, 1.1], 24), is_gap);
        add_outer_faces(&mut data, "lower", |x| x[2] == 0.0);
        add_outer_faces(&mut data, "upper", |x| x[2] == 1.0);
        add_outer_faces(&mut data, "core", |x| x[0].hypot(x[1]) < 0.6 && (0.0..=1.0).contains(&x[2]));
        let factors = view_factors(&mesh(data), &["lower", "upper", "core"], "rings");
        check(&format!("rings, {degree:?}"), between(&factors, "lower", "upper"), 0.203_590_8, SHADOWED);
        // To the cylinder nothing is in the way but the cylinder itself, whose far side faces away.
        check("ring to cylinder", between(&factors, "lower", "core"), 0.218_060_0, SHADOWED);
    }
}

/// Cavity with the given planes in a block. Cells whose centre `is_solid` accepts stay. Every surface is the part of the boundary that lies in a plane
/// `(name, axis, position)`, and the walls are thick enough that none of these planes contains a face on the outside.
fn cavity(
    degree: Degree,
    planes: [&[f64]; 3],
    surfaces: &[(&str, usize, f64)],
    is_solid: impl Fn(Vector) -> bool,
) -> MeshData {
    let is_inside = |x: Vector| (0..3).all(|d| x[d] > planes[d][1] && x[d] < planes[d][planes[d].len() - 2]);
    let mut data = without(&grid(degree, planes), |x| is_inside(x) && !is_solid(x));
    for &(name, axis, position) in surfaces {
        add_outer_faces(&mut data, name, |x| x[axis] == position);
    }
    data
}

const CUBE: [(&str, usize, f64); 6] =
    [("x0", 0, 0.0), ("x1", 0, 1.0), ("y0", 1, 0.0), ("y1", 1, 1.0), ("z0", 2, 0.0), ("z1", 2, 1.0)];

/// The twelve triangles of an empty cube, one by one. Those of neighbouring walls have a common edge or only a common corner, and the closed form for
/// whole walls would hide an exchange between both.
#[test]
fn triangles_with_common_edges_and_corners() {
    let planes: &[f64] = &[-0.2, 0.0, 1.0, 1.2];
    let mut data = cavity(Degree::Linear, [planes; 3], &CUBE, |_| false);
    // Each wall is divided along the line on which its two coordinates are equal. `a` is where the first coordinate is larger.
    let mut names = Vec::new();
    for (wall, axis, _) in CUBE {
        let (u, v) = ([1, 0, 0][axis], [2, 2, 1][axis]);
        for (half, is_first) in [("a", true), ("b", false)] {
            let name = format!("{wall}{half}");
            add_part(&mut data, wall, &name, |x| (x[u] > x[v]) == is_first);
            names.push(name);
        }
    }
    let names: Vec<_> = names.iter().map(String::as_str).collect();
    let factors = view_factors(&mesh(data), &names, "triangles");
    assert_eq!(factors.face_count(), 12);
    check_closed(&factors, "triangles");
    for (from, to, expected) in [
        ("z0b", "x0a", 0.211_324_9), // common edge, the legs of both triangles
        ("z0a", "x0a", 0.056_337_5), // common corner
        ("z0b", "x0b", 0.056_337_5),
        ("z0a", "x0b", 0.076_087_6), // common corner, both pointed there
        ("z0a", "z1a", 0.115_049_2),
        ("z0a", "z1b", 0.084_775_7),
    ] {
        check(&format!("{from} to {to}"), between(&factors, from, to), expected, OPEN);
    }
}

/// Room in the shape of an L: 2 x 2 without the quarter from (1, 1) to (2, 2), of height 1.
fn l_shaped_room(degree: Degree) -> MeshData {
    let planes: [&[f64]; 3] = [
        &[-0.2, 0.0, 0.5, 1.0, 1.5, 2.0, 2.2],
        &[-0.2, 0.0, 0.5, 1.0, 1.5, 2.0, 2.2],
        &[-0.2, 0.0, 0.5, 1.0, 1.2],
    ];
    let surfaces = [
        ("south", 1, 0.0),
        ("east", 0, 2.0),
        ("inner_y", 1, 1.0),
        ("inner_x", 0, 1.0),
        ("north", 1, 2.0),
        ("west", 0, 0.0),
        ("floor", 2, 0.0),
        ("ceiling", 2, 1.0),
    ];
    cavity(degree, planes, &surfaces, |x| x[0] > 1.0 && x[1] > 1.0)
}

const L_SURFACES: [&str; 8] = ["south", "east", "inner_y", "inner_x", "north", "west", "floor", "ceiling"];

/// Expected values for the [L-shaped room](l_shaped_room). The walls `east` and `north` at both ends only meet in the line of sight through the corner.
const L_EXPECTED: [(&str, &str, f64); 10] = [
    ("south", "north", 0.046_310_8),
    ("south", "west", 0.149_299_8),
    ("south", "inner_x", 0.016_404_4),
    ("east", "west", 0.092_621_6),
    ("east", "south", 0.232_852_6),
    ("east", "inner_y", 0.200_043_8),
    ("east", "north", 0.0),
    ("inner_x", "west", 0.285_875_4),
    ("floor", "ceiling", 0.329_001_4),
    ("floor", "south", 0.176_207_0),
];

/// Faces see round the corner only in part. The sums test every single face, and view factors that are too
/// large for one wall and too small for another.
#[test]
fn room_with_a_corner() {
    for degree in DEGREES {
        let case = format!("L-shaped room, {degree:?}");
        let factors = view_factors(&mesh(l_shaped_room(degree)), &L_SURFACES, &case);
        check_closed(&factors, &case);
        for (from, to, expected) in L_EXPECTED {
            check(&format!("{case}, {from} to {to}"), between(&factors, from, to), expected, SHADOWED);
        }
        assert!(between(&factors, "east", "north") < SUM, "{case}: nothing passes the corner");
    }
}

/// A box of 0.3 x 0.4 x 0.5 in a cube, nearer to some walls. Everything from the box reaches the walls, so that they send the share `A₁ / A₂ = 0.94 / 6` to the
/// box. The sums of single faces detect every shadow that is missing or too large.
#[test]
fn box_in_a_shifted_box() {
    let planes: [&[f64]; 3] = [
        &[-0.2, 0.0, 0.2, 0.5, 1.0, 1.2],
        &[-0.2, 0.0, 0.3, 0.7, 1.0, 1.2],
        &[-0.2, 0.0, 0.1, 0.6, 1.0, 1.2],
    ];
    let is_box =
        |[x, y, z]: Vector| (0.2..0.5).contains(&x) && (0.3..0.7).contains(&y) && (0.1..0.6).contains(&z);
    for degree in DEGREES {
        let case = format!("box in a box, {degree:?}");
        let mut data = cavity(degree, planes, &CUBE, is_box);
        let on_box = |x: Vector| (0..3).all(|d| (planes[d][2]..=planes[d][3]).contains(&x[d]));
        add_outer_faces(&mut data, "box", on_box);
        let walls = CUBE.map(|(name, ..)| name);
        let surfaces: Vec<_> = walls.into_iter().chain(["box"]).collect();
        let mesh = mesh(data);
        let factors = view_factors(&mesh, &surfaces, &case);
        check_closed(&factors, &case);
        let to_walls: f64 = walls.iter().map(|wall| between(&factors, "box", wall)).sum();
        check(&format!("{case}, box to walls"), to_walls, 1.0, OPEN);
        let to_box: f64 = walls.iter().map(|wall| between(&factors, wall, "box") / 6.0).sum();
        check(&format!("{case}, walls to box"), to_box, 0.94 / 6.0, OPEN);
        for (from, to, expected) in [
            ("x0", "x1", 0.109_740_4),
            ("x0", "z1", 0.183_167_0),
            ("y0", "y1", 0.124_928_3),
            ("z0", "z1", 0.126_577_1),
        ] {
            check(&format!("{case}, {from} to {to}"), between(&factors, from, to), expected, SHADOWED);
        }
    }
}

/// View factors do not depend on position, orientation and size. Faces that share planes and edges stay so only up to rounding when turned, and 1000
/// sizes away from the origin coordinates have three digits less. Lengths of 1 mm detect limits in m.
#[test]
fn position_orientation_and_size_do_not_matter() {
    let turn = Affine::tilt([0.0; 2], [0.5, 0.7]);
    let scaled = |factor: f64| Affine { matrix: turn.matrix.map(|row| row.map(|v| factor * v)), ..turn };
    let places = [
        ("turned", turn),
        ("small", scaled(1e-3)),
        ("large", scaled(1e3)),
        ("far away", Affine { shift: [2000.0, -1700.0, 1300.0], ..turn }),
        ("small and far away", Affine { shift: [2.0, -1.7, 1.3], ..scaled(1e-3) }),
    ];
    let blocker = cuboid(Degree::Linear, "blocker", [0.25, 0.25, 0.75], [0.75, 0.75, 0.76], [2, 2, 1]);
    let plates = join([
        plate(Degree::Linear, "lower", UNIT, 0.0, true, 3),
        plate(Degree::Linear, "upper", UNIT, 1.0, false, 4),
        blocker,
    ]);
    let room = l_shaped_room(Degree::Linear);
    for (name, place) in places {
        let factors = view_factors(&mesh(moved(room.clone(), |x| place.point(x))), &L_SURFACES, name);
        check_closed(&factors, name);
        for (from, to, expected) in L_EXPECTED {
            check(&format!("{name}: {from} to {to}"), between(&factors, from, to), expected, SHADOWED);
        }
        let factors = view_factors(&mesh(moved(plates.clone(), |x| place.point(x))), &FACING, name);
        check(&format!("{name}: plates"), between(&factors, "lower_z1", "upper_z0"), 0.115_298_6, SHADOWED);
    }
}

/// Radiation leaves outwards from the element, whatever the order of the nodes of a surface triangle.
#[test]
fn order_of_nodes_has_no_meaning() {
    let mut data = join([
        plate(Degree::Linear, "lower", UNIT, 0.0, true, 2),
        plate(Degree::Linear, "upper", UNIT, 1.0, false, 2),
    ]);
    for (_, triangles) in &mut data.surfaces {
        if let Triangles::Tri3(all) = triangles {
            all.iter_mut().step_by(2).for_each(|t| t.swap(1, 2));
        }
    }
    let factors = view_factors(&mesh(data), &FACING, "swapped nodes");
    check("swapped nodes", between(&factors, "lower_z1", "upper_z0"), parallel(UNIT, UNIT, 1.0), OPEN);
}

/// Wrong requests give errors that name the surfaces.
#[test]
fn errors() {
    let data = block(Degree::Linear, [1.0; 3], [2; 3], 0.0);
    let mut data = divide(data, ["left", "right"], "joint", |x| x[0] > 0.5);
    add_part(&mut data, "z1", "half", |x| x[0] < 0.5);
    let mesh = mesh(data);
    let error = |surfaces: &[&str]| ViewFactors::new(&mesh, surfaces).err();
    assert!(matches!(error(&[]), Some(EnclosureError::NoSurface)));
    assert!(matches!(error(&["z1", "lid"]), Some(EnclosureError::UnknownSurface(name)) if name == "lid"));
    assert!(
        matches!(error(&["z1", "joint"]), Some(EnclosureError::InnerSurface { surface }) if surface == "joint")
    );
    let Some(EnclosureError::SharedFace { mut surfaces }) = error(&["x0", "z1", "half"]) else {
        panic!("a face in two surfaces would count twice");
    };
    surfaces.sort_unstable();
    assert_eq!(surfaces, ["half", "z1"]);

    assert!(
        matches!(error(&["x0", "x0"]), Some(EnclosureError::SharedFace { surfaces }) if surfaces == ["x0", "x0"])
    );
    let fine = plate(Degree::Linear, "fine", UNIT, 0.0, true, 123);
    let found = ViewFactors::new(&self::mesh(fine), &["fine_z1"]).err();
    assert!(
        matches!(found, Some(EnclosureError::TooManyFaces { faces: 30_258, limit: 30_000 })),
        "{found:?}"
    );

    let factors = ViewFactors::new(&mesh, &["x0", "x1"]).expect("two outer surfaces");
    assert_eq!(
        [factors.between("x0", "z1"), factors.between("z1", "x0")],
        [None; 2],
        "not part of the exchange"
    );
    assert_eq!(factors.to_surroundings("z1"), None);
}

/// Mid-side nodes of a straight edge and the sphere must agree with the corners of the finer mesh, or the comparison of both degrees means nothing.
#[test]
fn quadratic_cavity_is_the_finer_linear_one() {
    let [coarse, fine] = [(Degree::Quadratic, 0), (Degree::Linear, 1)]
        .map(|(degree, level)| mesh(hollow_sphere(degree, [1.0, 2.0], level)));
    let [a, b] = [&coarse, &fine].map(|mesh| flat_area(mesh, "bottom"));
    assert!((a - b).abs() < 1e-12 * a, "{a} {b}");
    // Three triangles at the corners with the sides 2 - √2 (twice, squared) and 1, and the equilateral one between them.
    let corner = 0.5 * ((2.0 - SQRT_2) - 0.25_f64).sqrt();
    assert!((a - 8.0 * (3.0 * corner + 0.25 * 3.0_f64.sqrt())).abs() < 1e-12 * a, "{a}");
}

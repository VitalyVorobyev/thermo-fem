//! Parts whose meshes do not match, tied at their common surfaces, against exact solutions of elasticity.
//!
//! Errors of the displacement are relative to the largest displacement, those of the stress to the largest stress in the same part, and those of forces to this stress times the
//! area of the tie.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, PI};

use thermo_fem::elastic::{
    Displacement, ElasticError, ElasticLoads, ElasticModel, Elastostatics, Formulation, RigidMotion, Support,
    VectorValue,
};
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Elasticity, Expansion};
use thermo_fem::mesh::{Mesh, MeshData, MeshError, TiedSurfaces, Triangles};
use thermo_fem::thermal::Value;
use validation::elastic_ties::{
    Alone, Bonded, BondedRings, Column, Confined, Expanding, Layered, Points, Rigid, Setup, Solved, Wavy,
    assert_bond, assert_bonded, assert_equations, hold_at, imbalance, l2_errors, normal_of, reactions,
    solve_bonded, tied,
};
use validation::elasticity::{
    IDENTITY, Material, SOLVER_PRECISION, Vector, add_node, along, cross, difference, length, material_axes,
    named, scaled, sum,
};
use validation::exact::{Condition, Ring, orders, short, under_pressure};
use validation::meshes::{
    Degree, add_faces, add_part, distorted_grid, divide, grid, hollow_cylinder, mapped,
};
use validation::ties::{
    Affine, Frame, HEIGHTS, Mounted, SECTION, alone, both_ways, chip_in_one_piece, cuboid,
    for_all_directions, join, moved, part, ratio, separate, shells, stacked, stacked_smoothly, tie, tilted,
    without,
};

use Condition::{Along, Fixed, Pressure, Traction};
use Formulation::{NearlyIncompressible, Standard};

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];
const X: Vector = IDENTITY[0];
const Y: Vector = IDENTITY[1];
const Z: Vector = IDENTITY[2];

/// Metal and a nearly incompressible material with a seventh of its stiffness.
fn metal() -> Material {
    Material::isotropic(70e9, 0.3)
}

fn rubber() -> Material {
    Material::isotropic(10e9, 0.4999)
}

/// Errors of stress and forces that rounding can cause: 1e-12 K/G with `K/G = 2 (1 + ν) / (3 (1 - 2 ν))` if a part is nearly incompressible, see `docs/VERIFICATION.md`.
fn precision(materials: &[Material]) -> f64 {
    let ratio = |material: &Material| {
        let poisson = material.constants.poisson.into_iter().fold(0.0, f64::max);
        2.0 * (1.0 + poisson) / (3.0 * (1.0 - 2.0 * poisson))
    };
    SOLVER_PRECISION.max(1e-12 * materials.iter().map(ratio).fold(0.0, f64::max))
}

/// Materials and formulations of the lower and the upper part: two ordinary materials, one of them orthotropic, and nearly incompressible elements on either side and on both.
fn pairs(degree: Degree) -> Vec<(&'static str, [Material; 2], [Formulation; 2])> {
    let orthotropic = Material::orthotropic(material_axes());
    let mut pairs = vec![("standard", [metal(), orthotropic], [Standard; 2])];
    if degree == Degree::Quadratic {
        pairs.extend([
            ("bubbles below", [rubber(), metal()], [NearlyIncompressible, Standard]),
            ("bubbles above", [metal(), rubber()], [Standard, NearlyIncompressible]),
            ("bubbles on both sides", [rubber(), metal()], [NearlyIncompressible; 2]),
        ]);
    }
    pairs
}

// Fields that the elements contain.

#[test]
fn layered_fields_satisfy_their_equations() {
    let (place, frame) = tilted();
    for (name, materials, _) in pairs(Degree::Quadratic) {
        println!("{name}");
        let field = Layered::new(Degree::Quadratic, frame, materials);
        let warming = [40.0, 300.0, -500.0, 700.0];
        for field in [field, field.free(), field.heated([12e-6, 23e-6], warming)] {
            for (part, s) in [(0, -0.02), (1, 0.015)] {
                let points = [[0.01, 0.02, s], [0.05, 0.01, 0.5 * s]].map(|x| place.point(x));
                assert_equations(&field, part, &points, 1e-4);
            }
            for x in [[0.0, 0.0, 0.0], [0.05, 0.01, 0.0], [0.03, 0.05, 0.0]] {
                assert_bond(&field, [0, 1], place.point(x), frame.axes[2]);
            }
        }
    }
}

/// How the surfaces of a [`stacked`] body are held or loaded with the values of a field. The names of the surfaces are those of their part and face.
fn condition(set: &str, mesh: &Mesh, frame: &Frame, surface: &str) -> Condition {
    let normal = || Along(vec![normal_of(mesh, surface)]);
    let (part, face) = surface.split_once('_').expect("name of a part");
    let is_side = face.starts_with(['x', 'y']);
    match set {
        "all held" => Fixed,
        // Node sets hold the body instead.
        "only loads" => Traction,
        // Two or three planes of symmetry meet in an edge and a corner of each part.
        "corner" if ["x0", "y0"].contains(&face) || surface == "lower_z0" => normal(),
        "corner" => Traction,
        // Neither part is held without the other: the lower one could move along the edge of its two planes, and the upper one in the plane of its top.
        "together" if ["lower_x0", "lower_y0", "upper_z1"].contains(&surface) => normal(),
        "together" => Traction,
        _ if surface == "lower_z0" => Fixed,
        "ends held" if surface == "upper_z1" => Fixed,
        "lower sides held" if part == "lower" && is_side => Fixed,
        "upper sides held" if part == "upper" && is_side => Fixed,
        "symmetry plane" if face == "x0" => normal(),
        "symmetry plane" if surface == "upper_z1" => Pressure,
        "oblique" if face == "x0" => Along(vec![[1.0, 2.0, 2.0]]),
        "oblique" if face == "y1" => Along(vec![[2.0, -1.0, 0.5], [0.0, 1.0, 1.0]]),
        // The edge of the interface can slide along it, or only at right angles to it.
        "slides along" if is_side => Along(vec![frame.axes[2]]),
        "slides across" if is_side => Along(vec![frame.axes[0], frame.axes[1]]),
        // Directions on both sides of the tie differ.
        "different" if part == "lower" && is_side => normal(),
        "different" if face == "x0" => Along(vec![[1.0, -2.0, 0.5]]),
        _ => Traction,
    }
}

/// Patch test across a tilted interface whose meshes have `cells`, with distorted elements. Either side is the dependent one. `selected` chooses among the [`pairs`].
///
/// The traction through the tie is known by hand: it is linear, so its resultant is the area of the parallelogram times the value at its centre.
fn check_patch(degree: Degree, cells: [[usize; 3]; 2], sets: &[&str], selected: impl Fn(&str) -> bool) {
    let (place, frame) = tilted();
    let [a, b] = [[SECTION[0], 0.0, 0.0], [0.0, SECTION[1], 0.0]].map(|v| place.direction(v));
    let area = length(cross(a, b));
    let centre = place.point([0.5 * SECTION[0], 0.5 * SECTION[1], 0.0]);
    let warming = if degree == Degree::Linear { [60.0, 0.0, 0.0, 0.0] } else { [40.0, 300.0, -500.0, 700.0] };
    for (name, materials, formulations) in pairs(degree).into_iter().filter(|(name, ..)| selected(name)) {
        let field = Layered::new(degree, frame, materials);
        for ties in both_ways("lower_z1", "upper_z0") {
            let mut data = stacked(degree, SECTION, HEIGHTS, cells, &place);
            let [x, y, z] = [SECTION[0], SECTION[1], -HEIGHTS[0]];
            let corners = [[0.0, 0.0, z], [x, 0.0, z], [0.0, y, z]].map(|x| place.point(x));
            let points = hold_at(&mut data, corners);
            let mesh = tied(data, std::slice::from_ref(&ties));
            for &set in sets {
                let only_points = set == "only loads";
                let points = if only_points { points.clone() } else { Points::new() };
                let setup = Setup { formulations: &formulations, points, ..Default::default() };
                // One field has thermal expansion, different on both sides.
                let field = if set == "symmetry plane" || only_points {
                    field.heated([12e-6, 23e-6], warming)
                } else {
                    field
                };
                let solved = solve_bonded(&mesh, &field, &setup, |surface| {
                    Some(condition(set, &mesh, &frame, surface))
                });
                let case = format!("{degree:?}, {name}, {cells:?}, {} depends, {set}", ties.dependent);
                let precision = precision(&materials);
                assert_bonded(&mesh, &field, &solved, precision, &case);

                let sign = if ties.dependent == "lower_z1" { 1.0 } else { -1.0 };
                let expected = scaled(sign * area, field.traction(centre));
                let error = length(difference(solved.found.forces.ties["tie"], expected)) / length(expected);
                assert!(error <= precision, "{case}: force through the tie wrong by {error:e}");
                // Supports that only prevent rigid motions carry nothing if the loads are in balance.
                for (point, _) in setup.points {
                    let force = length(solved.found.forces.supports[point]) / length(expected);
                    assert!(force <= precision, "{case}: {force:e} at {point}");
                }
            }
        }
    }
}

const PATCH: [&str; 4] = ["all held", "ends held", "lower sides held", "only loads"];
const SUPPORTS: [&str; 7] =
    ["symmetry plane", "corner", "together", "oblique", "slides along", "slides across", "different"];

/// See [`Layered`] and [`check_patch`].
#[test]
fn linear_elements_reproduce_a_uniform_stress() {
    for (m, n) in [(3, 9), (9, 3), (4, 6)] {
        check_patch(Degree::Linear, ratio(m, n), &PATCH, |_| true);
        check_patch(Degree::Linear, ratio(m, n), &["upper sides held"], |_| true);
    }
}

/// See [`Layered`] and [`check_patch`].
#[test]
fn quadratic_elements_reproduce_a_linear_stress() {
    check_patch(Degree::Quadratic, ratio(4, 6), &PATCH, |name| name == "standard");
}

/// See [`quadratic_elements_reproduce_a_linear_stress`].
#[test]
#[ignore = "slow: meshes with cells 1:3"]
fn quadratic_elements_reproduce_a_linear_stress_between_very_different_meshes() {
    for (m, n) in [(3, 9), (9, 3)] {
        check_patch(Degree::Quadratic, ratio(m, n), &PATCH, |name| name == "standard");
        check_patch(Degree::Quadratic, ratio(m, n), &["upper sides held"], |name| name == "standard");
    }
}

/// Nearly incompressible elements have further unknowns at the centres of the faces of the interface, which the constraint must contain. With them on one side only, the jump contains functions that
/// the other side does not have.
#[test]
fn nearly_incompressible_elements_reproduce_a_linear_stress() {
    check_patch(Degree::Quadratic, ratio(3, 4), &["all held", "only loads"], |name| name != "standard");
}

/// See [`nearly_incompressible_elements_reproduce_a_linear_stress`].
#[test]
#[ignore = "slow: meshes with cells 1:3"]
fn nearly_incompressible_elements_reproduce_a_linear_stress_between_very_different_meshes() {
    for (m, n) in [(3, 9), (9, 3), (4, 6)] {
        check_patch(Degree::Quadratic, ratio(m, n), &["all held", "only loads"], |name| name != "standard");
    }
}

/// Supports hold nodes at the edge of both tied surfaces along some directions, and the tie determines the others. See [`condition`].
#[test]
fn supports_may_cut_a_tie_between_linear_elements() {
    for (m, n) in [(3, 5), (5, 3)] {
        check_patch(Degree::Linear, ratio(m, n), &SUPPORTS, |_| true);
    }
}

/// See [`supports_may_cut_a_tie_between_linear_elements`].
#[test]
fn supports_may_cut_a_tie_between_quadratic_elements() {
    check_patch(Degree::Quadratic, ratio(3, 4), &SUPPORTS, |name| name == "standard");
}

/// See [`supports_may_cut_a_tie_between_linear_elements`].
#[test]
#[ignore = "slow: supports with unknowns at faces"]
fn supports_may_cut_a_tie_between_nearly_incompressible_elements() {
    check_patch(Degree::Quadratic, ratio(3, 4), &SUPPORTS, |name| name == "bubbles on both sides");
}

/// Three layers in tension. See [`Column`]: with E = 100, 150 and 200 GPa and ν = 0.2, 0.3 and 0.4, `ν/E` is 2e-12 in all of them. Under 80 MPa, layers of 10, 15 and 20 mm become longer by 8 µm each, 24 µm in total, and 24 kN
/// pass each tie of 20 × 15 mm².
///
/// Planes of symmetry hold the faces `x0` and `y0` of all layers and the bottom at zero displacement. They meet in a corner, and cut both ties.
#[test]
fn layers_in_series_become_longer() {
    let planes = [0.0, 0.01, 0.025, 0.045];
    let names = ["a", "b", "c"];
    let cells = [[3, 3, 2], [4, 5, 2], [3, 4, 3]];
    let field =
        Column { planes: planes.to_vec(), young: vec![100e9, 150e9, 200e9], across: 2e-12, stress: 80e6 };
    for degree in DEGREES {
        let layer = |i: usize| {
            cuboid(degree, names[i], [0.0, 0.0, planes[i]], [0.02, 0.015, planes[i + 1]], cells[i])
        };
        let data = join([layer(0), layer(1), layer(2)]);
        for_all_directions(&[["a_z1", "b_z0"], ["b_z1", "c_z0"]], |ties, directions| {
            let mesh = tied(data.clone(), ties);
            let solved = solve_bonded(&mesh, &field, &Setup::default(), |surface| match surface {
                "a_z0" => Some(Along(vec![Z])),
                "c_z1" => Some(Traction),
                _ if surface.ends_with("x0") => Some(Along(vec![X])),
                _ if surface.ends_with("y0") => Some(Along(vec![Y])),
                _ => None,
            });
            let case = format!("{degree:?}, three layers, {directions}");
            assert_bonded(&mesh, &field, &solved, SOLVER_PRECISION, &case);
            let top = mesh.surface("c_z1").expect("top").facets()[0].face;
            for node in mesh.face_nodes(top) {
                let rise = solved.found.values[node][2];
                assert!((rise - 24e-6).abs() <= SOLVER_PRECISION * 24e-6, "{case}: {rise} m");
            }
            for tie in mesh.ties() {
                let pull = if tie.dependent().ends_with("z1") { 24e3 } else { -24e3 };
                let error = difference(solved.found.forces.ties[tie.name()], [0.0, 0.0, pull]);
                assert!(length(error) <= SOLVER_PRECISION * 24e3, "{case}: {error:?} N");
            }
        });
    }
}

/// Two warm layers between rigid walls, see [`Confined`]. All walls slide, and hold the edge of the interface at zero.
#[test]
fn confined_layers_expand_upwards() {
    let planes = vec![-HEIGHTS[0], 0.0, HEIGHTS[1]];
    for degree in DEGREES {
        for (name, materials, formulations) in pairs(degree) {
            // The formula is for isotropic materials.
            let materials = if name == "standard" {
                vec![metal(), Material::isotropic(3e9, 0.4)]
            } else {
                materials.to_vec()
            };
            let precision = precision(&materials);
            let field =
                Confined { planes: planes.clone(), materials, expansions: vec![12e-6, 50e-6], warming: 60.0 };
            for part in [0, 1] {
                assert_equations(&field, part, &[[0.01, 0.02, -0.01], [0.03, 0.01, 0.01]], 1e-4);
            }
            assert_bond(&field, [0, 1], [0.01, 0.02, 0.0], Z);
            for ties in both_ways("lower_z1", "upper_z0") {
                let data = stacked(degree, SECTION, HEIGHTS, ratio(3, 4), &Affine::IDENTITY);
                let mesh = tied(data, std::slice::from_ref(&ties));
                let setup = Setup { formulations: &formulations, ..Default::default() };
                let solved = solve_bonded(&mesh, &field, &setup, |surface| {
                    (surface != "upper_z1").then(|| Along(vec![normal_of(&mesh, surface)]))
                });
                let case = format!("{degree:?}, {name}, confined, {} depends", ties.dependent);
                assert_bonded(&mesh, &field, &solved, precision, &case);
            }
        }
    }
}

/// Three parts that meet at one edge, with a tie between each two: `a` lies below the plane x = 30 mm, and above it `b` and `c` meet at y = 20 mm. Their field is that of [`Layered`] with this plane. Above it, one smooth field
/// continues through `b` and `c`, so that the plane between them also passes a traction that the elements contain.
///
/// A node on the common edge belongs to two ties on each part, but only one of them can determine it. Either side of each tie is the dependent one, also in a circle: `a` on `b`, `b` on `c` and `c` on `a`.
#[test]
fn three_parts_meet_at_an_edge() {
    const PAIRS: [[&str; 2]; 3] = [["a_low", "b_x0"], ["a_high", "c_x0"], ["b_y1", "c_y0"]];
    let place = Affine { shift: [0.1, 0.0, -0.1], ..Affine::tilt([0.2, 0.3], [0.4, -0.6]) };
    let [along, up] = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|v| place.direction(v));
    let frame = Frame::new(place.point([0.03, 0.02, 0.0]), along, up);
    for degree in DEGREES {
        // The face of `a` is divided at y = 20 mm, so its elements are not distorted.
        let y = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05];
        let mut a = grid(degree, [&[0.0, 0.015, 0.03], &y, &[0.0, 0.012, 0.027, 0.04]]);
        add_part(&mut a, "x1", "low", |x| x[1] < 0.02);
        add_part(&mut a, "x1", "high", |x| x[1] > 0.02);
        a.surfaces.retain(|(name, _)| name != "x1");
        let b = cuboid(degree, "b", [0.03, 0.0, 0.0], [0.06, 0.02, 0.04], [3, 3, 4]);
        let c = cuboid(degree, "c", [0.03, 0.02, 0.0], [0.06, 0.05, 0.04], [3, 3, 5]);
        let data = moved(join([part(a, "a"), b, c]), |x| place.point(x));
        let materials = [metal(), Material::orthotropic(material_axes())];
        let field = Layered::new(degree, frame, materials).with_sides(&[0, 1, 1]);
        let mut number = 0;
        for_all_directions(&PAIRS, |ties, directions| {
            // Quadratic elements take longer: both circles, with `a` on `b` (5 and 6) and with `b` on `a` (11 and 12), and two other choices.
            number += 1;
            if degree == Degree::Quadratic && ![1, 5, 6, 11, 12, 16].contains(&number) {
                return;
            }
            let mesh = tied(data.clone(), ties);
            // Only `a` is held, and the other two hang on it and on each other.
            let solved = solve_bonded(&mesh, &field, &Setup::default(), |surface| {
                Some(if surface == "a_x0" { Fixed } else { Traction })
            });
            let case = format!("{degree:?}, three parts, {directions}");
            assert_bonded(&mesh, &field, &solved, SOLVER_PRECISION, &case);
        });
    }
}

// Surfaces of different size.

/// Plate of 60 x 50 x 10 mm with a turned chip of 24 x 18 x 8 mm, whose edges run across the faces of the plate.
const MOUNTED: Mounted =
    Mounted { plate: [0.06, 0.05, 0.01], chip: [0.024, 0.018, 0.008], centre: [0.032, 0.024], angle: 0.35 };

/// Fields of [`Layered`] without traction on the plane of the interface. The exposed part of the plate is free, and for these fields it may be, so they are exact although the surfaces differ in size.
///
/// The constraint holds for these fields with any multipliers, because both sides have the same displacement at every point. So this also holds if the larger surface is the dependent one. Its vertices beside the
/// chip must stay free, and the integrals over the partly covered faces must end at the edges of the chip: on both sides the same points.
#[test]
fn chip_on_a_larger_plate_follows_its_displacement() {
    let frame = Frame::new([0.0; 3], X, Y);
    for degree in DEGREES {
        for (name, materials, formulations) in pairs(degree) {
            let field = Layered::new(degree, frame, materials).free();
            for (cells, ties) in [
                ([[6, 5, 1], [5, 4, 2]], tie("tie", "chip_z0", "plate_z1")),
                ([[13, 11, 2], [4, 3, 1]], tie("tie", "plate_z1", "chip_z0")),
            ] {
                if name != "standard" && cells[0][0] > 10 {
                    continue;
                }
                let mesh = tied(MOUNTED.mesh(degree, cells), std::slice::from_ref(&ties));
                let setup = Setup { formulations: &formulations, ..Default::default() };
                let solved = solve_bonded(&mesh, &field, &setup, |surface| {
                    Some(if surface == "plate_z0" { Fixed } else { Traction })
                });
                let case = format!("{degree:?}, {name}, chip, {cells:?}, {} depends", ties.dependent);
                assert_bonded(&mesh, &field, &solved, precision(&materials), &case);
            }
        }
    }
}

// Motions of the whole assembly.

/// Radii and height of two [`shells`] in m.
const RADII: [f64; 3] = [0.06, 0.1, 0.15];
const HEIGHT: f64 = 0.04;

/// Shells like those of [`shells`], of which the outer one covers only the middle of the inner one.
fn short_shells(degree: Degree) -> MeshData {
    let inside = part(hollow_cylinder(degree, [RADII[0], RADII[1]], HEIGHT, [1, 4, 5]), "inside");
    let outside = part(hollow_cylinder(degree, [RADII[1], RADII[2]], 0.5 * HEIGHT, [1, 6, 3]), "outside");
    join([inside, moved(outside, |[x, y, z]| [x, y, z + 0.27 * HEIGHT])])
}

/// An assembly of two parts: name, mesh, the surfaces that are tied, and for each part a surface far from the tie.
type Assembly = (&'static str, MeshData, [&'static str; 2], [&'static str; 2]);

/// With flat and curved interfaces, and with surfaces that cover each other entirely or in part.
fn assemblies(degree: Degree) -> [Assembly; 4] {
    let ends = ["inside_inner", "outside_outer"];
    let touching = ["inside_outer", "outside_inner"];
    let curved = shells(degree, RADII, HEIGHT, [[1, 4, 2], [1, 6, 3]]);
    [
        (
            "flat",
            stacked(degree, SECTION, HEIGHTS, [[3, 3, 2], [5, 5, 2]], &tilted().0),
            ["lower_z1", "upper_z0"],
            ["lower_z0", "upper_z1"],
        ),
        ("curved", curved, touching, ends),
        ("short", short_shells(degree), touching, ends),
        (
            "chip",
            MOUNTED.mesh(degree, [[12, 10, 2], [4, 3, 1]]),
            ["plate_z1", "chip_z0"],
            ["plate_z0", "chip_z1"],
        ),
    ]
}

/// The six motions with displacements of about 1 mm, three of them rotations by 0.01 rad around axes through a point outside the body.
fn motions() -> [Rigid; 6] {
    let centre = [0.05, -0.1, 0.08];
    std::array::from_fn(|i| {
        let (axis, zero) = (IDENTITY[i % 3], [0.0; 3]);
        if i < 3 {
            Rigid { shift: scaled(1e-3, axis), turn: zero, centre }
        } else {
            Rigid { shift: zero, turn: scaled(0.01, axis), centre }
        }
    })
}

/// A rigid motion `u = a + ω × (x - x₀)` that is prescribed at one end moves the other part along without stress. It satisfies the condition of the tie if
/// `∫ λ (x_d - x_i) dA = 0`, so that curved surfaces whose triangles differ have to be fitted first. The stress is compared with E times the angle of the rotations.
///
/// `also` are further surfaces that are held, which meet the edge of the interface.
fn check_motions(
    degree: Degree,
    (name, data, [first, second], ends): Assembly,
    formulations: [Formulation; 2],
    also: &[&'static str],
) {
    let materials = [0, 1].map(|i| if formulations[i] == NearlyIncompressible { rubber() } else { metal() });
    let precision = precision(&materials);
    for ties in both_ways(first, second) {
        let mesh = tied(data.clone(), std::slice::from_ref(&ties));
        let area = mesh.area(mesh.surface(&ties.dependent).expect("surface"));
        for end in ends {
            let held: Vec<_> = also.iter().copied().chain([end]).collect();
            let model = ElasticModel {
                elasticities: (0..2)
                    .map(|i| (mesh.regions()[i].name().to_owned(), materials[i].elasticity()))
                    .collect(),
                formulations: (0..2)
                    .map(|i| (mesh.regions()[i].name().to_owned(), formulations[i]))
                    .collect(),
                supports: named(held.iter().map(|&name| (name, Support::fixed()))),
                ..Default::default()
            };
            let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
            let mut worst = [0.0_f64; 3];
            for (i, motion) in motions().into_iter().enumerate() {
                let field = |x: Vector| motion.at(x);
                let displacements = named(held.iter().map(|&name| (name, VectorValue::Function(&field))));
                let found = problem
                    .solve(&ElasticLoads { displacements, ..Default::default() })
                    .expect("valid loads");
                let (mut error, mut size) = (0.0_f64, 0.0_f64);
                for (&x, &u) in mesh.nodes().iter().zip(&found.values) {
                    error = error.max(length(difference(u, motion.at(x))));
                    size = size.max(length(motion.at(x)));
                }
                let stresses = problem.stresses(&found, None).expect("a value per node");
                let stress = mesh
                    .element_regions()
                    .iter()
                    .zip(&stresses)
                    .flat_map(|(&part, points)| {
                        let scale = materials[part].constants.young[0] * 0.01;
                        points.iter().flatten().map(move |s| s.abs() / scale)
                    })
                    .fold(0.0, f64::max);
                let scale = metal().constants.young[0] * 0.01 * area;
                let supports = found.forces.supports.values().copied().map(length).fold(0.0, f64::max);
                let force = length(found.forces.ties["tie"]).max(supports) / scale;
                let errors = [error / size, stress, force];
                let case = format!(
                    "{degree:?}, {name}, {formulations:?}, {} depends, {held:?} held, motion {i}",
                    ties.dependent
                );
                assert!(errors[0] <= precision, "{case}: displacement error {:e}", errors[0]);
                assert!(errors[1] <= precision, "{case}: stress of {:e} E ω", errors[1]);
                assert!(errors[2] <= precision, "{case}: force of {:e} E ω A", errors[2]);
                worst = std::array::from_fn(|i| worst[i].max(errors[i]));
            }
            println!(
                "{degree:?}, {name}, {formulations:?}, {} depends, {held:?} held: {}",
                ties.dependent,
                short(&worst)
            );
        }
    }
}

/// See [`check_motions`].
#[test]
fn rigid_motions_cause_no_stress() {
    for degree in DEGREES {
        for assembly in assemblies(degree) {
            check_motions(degree, assembly, [Standard; 2], &[]);
        }
    }
}

/// If the surface of a coarse plate depends on that of a smaller chip, few vertices lie where the chip covers their surroundings. One vertex holds the displacement of the chip, but not its rotations, and two hold it
/// like a hinge. The library must either refuse this or move the chip along without stress. It may not solve a problem with a loose chip.
#[test]
fn a_coarse_tie_is_refused_or_holds() {
    let materials = [metal(), metal()];
    for degree in DEGREES {
        for plate in [[3, 2, 1], [4, 3, 1], [5, 4, 1], [6, 5, 1], [7, 6, 1], [9, 7, 1]] {
            let case = format!("{degree:?}, plate {plate:?}");
            let data = MOUNTED.mesh(degree, [plate, [4, 3, 1]]);
            let mesh = match Mesh::with_ties(data, &[tie("glue", "plate_z1", "chip_z0")]) {
                Ok(mesh) => mesh,
                Err(error) => {
                    println!("{case}: {error}");
                    assert_eq!(error, MeshError::TieTooCoarse("glue".into()), "{case}");
                    continue;
                }
            };
            let model = ElasticModel {
                elasticities: named([
                    ("plate", materials[0].elasticity()),
                    ("chip", materials[1].elasticity()),
                ]),
                supports: named([("plate_z0", Support::fixed())]),
                ..Default::default()
            };
            let problem = match Elastostatics::new(&mesh, &model, &SparseCholesky) {
                Ok(problem) => problem,
                Err(ElasticError::Free { regions, motions, .. }) => {
                    println!("{case}: {} free motions", motions.len());
                    assert_eq!(regions, ["chip"], "{case}");
                    continue;
                }
                Err(ElasticError::Tie(MeshError::TieTooCoarse(_))) => {
                    println!("{case}: held by edges alone");
                    continue;
                }
                Err(error) => panic!("{case}: {error}"),
            };
            for motion in motions() {
                let field = |x: Vector| motion.at(x);
                let displacements = named([("plate_z0", VectorValue::Function(&field))]);
                let found = problem
                    .solve(&ElasticLoads { displacements, ..Default::default() })
                    .expect("valid loads");
                let errors = mesh
                    .nodes()
                    .iter()
                    .zip(&found.values)
                    .map(|(&x, &u)| length(difference(u, motion.at(x))));
                let error = errors.fold(0.0, f64::max) / 1e-3;
                assert!(error <= SOLVER_PRECISION, "{case}: {error:e}");
            }
            println!("{case}: holds");
        }
    }
}

/// Shear on a chip of 1.2 to 2.4 mm on a plate with faces of 1 mm. If the plate depends, few of its vertices have a condition. Those of edges would hold the chip too, but not stiffly: displacements came out up to twice as large as they should. So the mesh is refused, or its result has to agree with the one for the
/// chip as the dependent side, which has many faces in the contact. Meshes as coarse as this differ by up to 10 % in any case.
#[test]
fn a_contact_is_not_held_by_edges_alone() {
    let mut accepted = 0;
    for (width, offset) in [
        (0.0012, 0.0004),
        (0.0018, 0.0004),
        (0.0018, 0.0008),
        (0.0015, 0.0),
        (0.0024, 0.0008),
        (0.003, 0.0004),
    ] {
        let low = 0.002 + offset;
        let plate =
            part(grid(Degree::Quadratic, [&MILLIMETRES, &MILLIMETRES, &[-0.002, -0.001, 0.0]]), "plate");
        let even = |n: usize| (0..=n).map(|i| low + width * i as f64 / n as f64).collect::<Vec<_>>();
        let chip = part(grid(Degree::Quadratic, [&even(3), &even(3), &[0.0, 0.0005, 0.001]]), "chip");
        let data = join([plate, chip]);
        let shear = |ties: &TiedSurfaces| {
            let mesh =
                Mesh::with_ties(data.clone(), std::slice::from_ref(ties)).map_err(ElasticError::Tie)?;
            let model = ElasticModel {
                elasticities: named(["plate", "chip"].map(|name| (name, metal().elasticity()))),
                supports: named([("plate_z0", Support::fixed())]),
                ..Default::default()
            };
            let problem = Elastostatics::new(&mesh, &model, &SparseCholesky)?;
            let tractions = named([("chip_z1", VectorValue::Uniform([1e6, 0.0, 0.0]))]);
            let found = problem.solve(&ElasticLoads { tractions, ..Default::default() })?;
            let top = mesh.nodes().iter().zip(&found.values).filter(|(x, _)| x[2] > 0.00099);
            let moved: Vec<_> = top.map(|(_, u)| u[0]).collect();
            Ok::<_, ElasticError>(moved.iter().sum::<f64>() / moved.len() as f64)
        };
        let [of_plate, of_chip] = both_ways("plate_z1", "chip_z0").map(|ties| shear(&ties));
        let expected = of_chip.expect("many dependent faces");
        match of_plate {
            Ok(found) => {
                accepted += 1;
                println!("width {width}, offset {offset}: {:.3}", found / expected);
                assert!((found / expected - 1.0).abs() <= 0.1, "{width}, {offset}: {found} m, {expected} m");
            }
            Err(error) => {
                println!("width {width}, offset {offset}: refused");
                assert_eq!(error, ElasticError::Tie(MeshError::TieTooCoarse("tie".into())));
            }
        }
    }
    assert!(accepted > 0, "the largest contact has enough vertices");
}

/// A bridge stands with two feet of 1.2 mm on a plate with faces of 1 mm, which depend. Conditions at edges of either foot hold the bridge if the other foot keeps its own, so only both ties together leave it loose. The message names one of them, and not the
/// good tie under the plate that comes first.
#[test]
fn the_tie_of_a_loose_part_is_named() {
    let x: Vec<_> = (0..=10).map(|i| 0.001 * f64::from(i)).collect();
    let mut plate = grid(Degree::Quadratic, [&x, &MILLIMETRES, &[-0.002, -0.001, 0.0]]);
    add_part(&mut plate, "z1", "left", |x| x[0] < 0.005);
    add_part(&mut plate, "z1", "right", |x| x[0] > 0.005);
    plate.surfaces.retain(|(name, _)| name != "z1");
    let y = [0.0024, 0.0028, 0.0032, 0.0036];
    let along = [0.0024, 0.0028, 0.0032, 0.0036, 0.005, 0.0064, 0.0068, 0.0072, 0.0076];
    let bridge = grid(Degree::Quadratic, [&along, &y, &[0.0, 0.0005, 0.001]]);
    let is_gap = |[x, _, z]: Vector| z < 0.0005 && x > 0.0036 && x < 0.0064;
    let mut bridge = without(&bridge, is_gap);
    add_faces(&mut bridge, "foot_a", |x| x[2] == 0.0 && x[0] < 0.005);
    add_faces(&mut bridge, "foot_b", |x| x[2] == 0.0 && x[0] > 0.005);
    let base = cuboid(Degree::Quadratic, "base", [0.0, 0.0, -0.004], [0.01, 0.007, -0.002], [6, 5, 1]);
    let data = join([part(plate, "plate"), part(bridge, "bridge"), base]);
    let ties = [
        tie("good", "plate_z0", "base_z1"),
        tie("small", "plate_left", "bridge_foot_a"),
        tie("post", "plate_right", "bridge_foot_b"),
    ];
    let found = check_supports(&tied(data, &ties), &[("base_z0", Support::fixed())]);
    assert_eq!(found, Err(ElasticError::Tie(MeshError::TieTooCoarse("post".into()))));
}

const MILLIMETRES: [f64; 8] = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007];

/// See [`check_motions`]. The held sides take multipliers from the edge of the interface.
#[test]
fn rigid_motions_cause_no_stress_if_the_edge_is_held() {
    for degree in DEGREES {
        let [flat, curved, short, _] = assemblies(degree);
        check_motions(degree, flat, [Standard; 2], &["lower_x0", "upper_x0"]);
        check_motions(degree, curved, [Standard; 2], &["inside_y0", "outside_y0"]);
        check_motions(degree, short, [Standard; 2], &["inside_y0", "outside_y0"]);
    }
}

/// See [`check_motions`].
#[test]
#[ignore = "slow: 288 load cases with unknowns at faces"]
fn rigid_motions_cause_no_stress_in_nearly_incompressible_elements() {
    for formulations in
        [[NearlyIncompressible, Standard], [Standard, NearlyIncompressible], [NearlyIncompressible; 2]]
    {
        for assembly in assemblies(Degree::Quadratic) {
            check_motions(Degree::Quadratic, assembly, formulations, &[]);
        }
    }
}

// Thermal expansion.

/// Three corners of the first part of one of the [`assemblies`], away from the tie.
fn corners(name: &str) -> [Vector; 3] {
    let [x, y] = SECTION;
    match name {
        "flat" => [[0.0, 0.0, -HEIGHTS[0]], [x, 0.0, -HEIGHTS[0]], [0.0, y, -HEIGHTS[0]]]
            .map(|x| tilted().0.point(x)),
        "chip" => [[0.0, 0.0, -0.01], [0.06, 0.0, -0.01], [0.0, 0.05, -0.01]],
        _ => [[RADII[0], 0.0, 0.0], [0.0, RADII[0], 0.0], [RADII[0], 0.0, HEIGHT]],
    }
}

/// Different materials with the same expansion stay free of stress at any uniform temperature, and between flat surfaces also at one that varies linearly, see [`Expanding`]. Linear elements contain only the
/// first of these fields. Curved surfaces have to fit, as for rigid motions.
#[test]
fn equal_expansion_causes_no_stress() {
    for degree in DEGREES {
        for (name, mut data, [first, second], _) in assemblies(degree) {
            let points = corners(name);
            let setup = Setup { points: hold_at(&mut data, points), ..Default::default() };
            for ties in both_ways(first, second) {
                let mesh = tied(data.clone(), std::slice::from_ref(&ties));
                let uniform = Expanding {
                    materials: vec![metal(), Material::orthotropic(material_axes())],
                    expansion: 17e-6,
                    start: 80.0,
                    slope: [0.0; 3],
                    centre: points[0],
                };
                let mut fields = vec![("uniform", uniform.clone())];
                if degree == Degree::Quadratic && ["flat", "chip"].contains(&name) {
                    fields.push(("linear", Expanding { slope: [700.0, -400.0, 900.0], ..uniform }));
                }
                for (temperature, field) in fields {
                    assert_equations(&field, 0, &[[0.01, 0.02, 0.03]], 1e-4);
                    let solved = solve_bonded(&mesh, &field, &setup, |_| None);
                    let case = format!("{degree:?}, {name}, {temperature} temperature, {ties:?}");
                    assert_bonded(&mesh, &field, &solved, SOLVER_PRECISION, &case);
                }
            }
        }
    }
}

// Statics.

/// One force of 500 N at a node of the second part and three point supports of the first one. The supports are statically determined, so their [`reactions`] follow from the balance of forces and moments,
/// whatever the meshes and materials. So a tie must pass the moment of the force as well, also where the surfaces are curved or cover each other in part.
///
/// The force through the tie is the load if the second part is the dependent one, with the opposite sign because it holds this part, and otherwise the load itself.
#[test]
fn a_tie_passes_forces_and_moments() {
    const LOAD: Vector = [300.0, -400.0, 0.0];
    let materials = [metal(), Material::orthotropic(material_axes())];
    for degree in DEGREES {
        for (name, mut data, [first, second], _) in assemblies(degree) {
            let points = corners(name);
            let held = hold_at(&mut data, points);
            let at = match name {
                "flat" => tilted().0.point([SECTION[0], 0.0, HEIGHTS[1]]),
                "curved" => [0.0, RADII[2], HEIGHT],
                "short" => [0.0, RADII[2], 0.27 * HEIGHT],
                _ => {
                    let (sin, cos) = MOUNTED.angle.sin_cos();
                    let [a, b] = [0.5 * MOUNTED.chip[0], 0.5 * MOUNTED.chip[1]];
                    [0.032 + cos * a - sin * b, 0.024 + sin * a + cos * b, MOUNTED.chip[2]]
                }
            };
            add_node(&mut data, "load", at);
            let expected = reactions(points, LOAD, at);
            // The reactions balance the load and its moment.
            let moment = sum((0..3).map(|i| cross(points[i], expected[i])).chain([cross(at, LOAD)]));
            assert!(length(sum(expected.into_iter().chain([LOAD]))) <= 1e-9, "{expected:?}");
            assert!(length(moment) <= 1e-10, "{moment:?} N m");
            let scale = expected.into_iter().map(length).fold(length(LOAD), f64::max);

            for ties in both_ways(first, second) {
                let mesh = tied(data.clone(), std::slice::from_ref(&ties));
                let model = ElasticModel {
                    elasticities: [0, 1]
                        .map(|i| (mesh.regions()[i].name().to_owned(), materials[i].elasticity()))
                        .into(),
                    supports: named(held.iter().map(|(name, directions)| (*name, along(directions)))),
                    ..Default::default()
                };
                let forces = named([("load", VectorValue::Uniform(LOAD))]);
                let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
                let found =
                    problem.solve(&ElasticLoads { forces, ..Default::default() }).expect("valid loads");
                let case = format!("{degree:?}, {name}, {} depends", ties.dependent);
                let mut worst = imbalance(&mesh, &found) / scale;
                for ((point, _), expected) in held.iter().zip(expected) {
                    worst = worst.max(length(difference(found.forces.supports[*point], expected)) / scale);
                }
                let through = scaled(if ties.dependent == first { 1.0 } else { -1.0 }, LOAD);
                worst = worst.max(length(difference(found.forces.ties["tie"], through)) / scale);
                println!("{case}: forces {worst:.1e} of {scale:.0} N");
                assert!(worst <= SOLVER_PRECISION, "{case}: {worst:e}, {:?}", found.forces);
            }
        }
    }
}

/// Pressure, traction, volume forces and a force on a node of the tie itself. The lower part is held, so the tie holds the upper one against all that acts on it, by hand:
///
/// - 2 MPa on the top of 30 cm², turned with the body, and a traction on a side of 15 cm²,
/// - 8000 kg/m³ × 90 cm³ × 9.81 m/s² = 7.0632 N of weight, and 1 MN/m³ × 90 cm³ = 90 N.
///
/// 70 N act on one node of the lower tied surface and 50 N on one of the upper.
#[test]
fn loads_on_one_part_pass_through_the_tie() {
    let place = Affine::tilt([0.0, 0.0], [0.5, 0.7]);
    let [x, _, z] = IDENTITY.map(|axis| place.direction(axis));
    let traction = [2e5, -3e5, 1e5];
    for degree in DEGREES {
        let mut data = stacked(degree, SECTION, HEIGHTS, ratio(3, 4), &place);
        // Two nodes at the same corner of the interface, one of each part.
        let corner = place.point([SECTION[0], SECTION[1], 0.0]);
        let at_corner = (0..data.nodes.len()).filter(|&n| length(difference(data.nodes[n], corner)) < 1e-9);
        let at_corner: Vec<_> = at_corner.collect();
        assert_eq!(at_corner.len(), 2);
        for (name, &node) in ["lower_node", "upper_node"].into_iter().zip(&at_corner) {
            data.node_sets.push((name.into(), vec![node]));
        }
        for ties in both_ways("lower_z1", "upper_z0") {
            let mesh = tied(data.clone(), std::slice::from_ref(&ties));
            let model = ElasticModel {
                elasticities: named([("lower", metal().elasticity()), ("upper", rubber().elasticity())]),
                densities: named([("lower", 2000.0), ("upper", 8000.0)]),
                supports: named([("lower_z0", Support::fixed())]),
                ..Default::default()
            };
            let loads = ElasticLoads {
                pressures: named([("upper_z1", Value::Uniform(2e6))]),
                tractions: named([("upper_x1", VectorValue::Uniform(traction))]),
                body_forces: named([("upper", VectorValue::Uniform([0.0, 1e6, 0.0]))]),
                gravity: Some([0.0, 0.0, -9.81]),
                forces: named([
                    ("lower_node", VectorValue::Uniform(scaled(70.0, x))),
                    ("upper_node", VectorValue::Uniform([0.0, 0.0, 50.0])),
                ]),
                ..Default::default()
            };
            let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
            let found = problem.solve(&loads).expect("valid loads");
            let on_upper = sum([
                scaled(-2e6 * 30e-4, z),
                scaled(15e-4, traction),
                [0.0, 90.0, -7.0632],
                [0.0, 0.0, 50.0],
            ]);
            let (scale, case) = (length(on_upper), format!("{degree:?}, {} depends", ties.dependent));
            let sign = if ties.dependent == "upper_z0" { -1.0 } else { 1.0 };
            let error = length(difference(found.forces.ties["tie"], scaled(sign, on_upper))) / scale;
            // 2000 kg/m³ × 75 cm³ × 9.81 m/s² = 1.4715 N is the weight of the lower part.
            let held = sum([on_upper, scaled(70.0, x), [0.0, 0.0, -1.4715]]);
            let support = length(sum([found.forces.supports["lower_z0"], held])) / scale;
            let rest = imbalance(&mesh, &found) / scale;
            println!("{case}: tie {error:.1e}, support {support:.1e}, balance {rest:.1e} of {scale:.0} N");
            assert!(error.max(support).max(rest) <= SOLVER_PRECISION, "{case}: {:?}", found.forces);
        }
    }
}

/// One flat surface in two halves, each tied to a block of its own across a gap of uniform width. To close it, every node of the surface has to move by this width, also those on the line between both halves. The elements keep
/// their shape then, whatever the order of the ties.
#[test]
fn two_ties_close_the_gap_below_one_surface() {
    const GAP: f64 = 1e-6;
    let y = [0.0, 0.01, 0.02];
    for degree in DEGREES {
        let mut beam = grid(degree, [&[0.0, 0.0125, 0.025, 0.0375, 0.05], &y, &[0.0, 0.01]]);
        add_part(&mut beam, "z0", "left", |x| x[0] < 0.025);
        add_part(&mut beam, "z0", "right", |x| x[0] > 0.025);
        beam.surfaces.retain(|(name, _)| name != "z0");
        // A slit of 2 µm keeps the nodes of both blocks apart.
        let block = |name: &str, x: [f64; 2], cells: [usize; 3]| {
            cuboid(degree, name, [x[0], 0.0, -0.01 - GAP], [x[1], 0.02, -GAP], cells)
        };
        let data = join([
            part(beam, "beam"),
            block("b", [0.0, 0.025 - 1e-6], [3, 3, 2]),
            block("c", [0.025 + 1e-6, 0.05], [4, 3, 2]),
        ]);
        let mut ties = vec![tie("left", "beam_left", "b_z1"), tie("right", "beam_right", "c_z1")];
        for order in ["left first", "right first"] {
            let mesh = Mesh::with_ties(data.clone(), &ties);
            let mesh = mesh.unwrap_or_else(|error| panic!("{degree:?}, {order}: {error}"));
            for name in ["beam_left", "beam_right"] {
                let facets = mesh.surface(name).expect("surface").facets();
                for node in facets.iter().flat_map(|facet| mesh.face_nodes(facet.face)) {
                    let z = mesh.nodes()[node][2];
                    assert!((z + GAP).abs() <= 1e-9 * GAP, "{degree:?}, {order}: node at {z} m");
                }
            }
            ties.reverse();
        }
    }
}

// Free motions.

/// The result of checking the supports of a mesh whose parts are all of metal.
fn check_supports(mesh: &Mesh, supports: &[(&'static str, Support)]) -> Result<(), ElasticError> {
    let model = ElasticModel {
        elasticities: mesh
            .regions()
            .iter()
            .map(|region| (region.name().to_owned(), metal().elasticity()))
            .collect(),
        supports: named(supports.iter().cloned()),
        ..Default::default()
    };
    Elastostatics::new(mesh, &model, &SparseCholesky).map(|_| ())
}

fn free_motions(result: Result<(), ElasticError>, case: &str) -> (Vec<String>, Vec<RigidMotion>) {
    match result {
        Err(ElasticError::Free { regions, motions, .. }) => (regions, motions),
        other => panic!("{case}: {other:?}"),
    }
}

/// Without supports, an assembly has the six motions of a rigid body, because its ties admit no others. One fixed end holds it, and without the tie only the part to which it belongs.
///
/// Faces with normals along x and y, held along them, leave one motion, along z. If they belong to the lower part and the top of the upper one is held along z, each part alone could move: the lower one along
/// z, and the upper one along x and y and around z. The tie makes them one body, which cannot move at all.
#[test]
fn a_tie_holds_what_supports_leave_free() {
    let one = |direction: Vector| along(&[direction]);
    for degree in DEGREES {
        let data = stacked(degree, SECTION, HEIGHTS, [[3, 3, 1], [4, 4, 1]], &Affine::IDENTITY);
        for ties in both_ways("lower_z1", "upper_z0") {
            let mesh = tied(data.clone(), std::slice::from_ref(&ties));
            let case = format!("{degree:?}, {} depends", ties.dependent);
            let (_, motions) = free_motions(check_supports(&mesh, &[]), &case);
            assert_eq!(motions.len(), 6, "{case}: {motions:?}");
            for end in ["lower_z0", "upper_z1"] {
                assert_eq!(check_supports(&mesh, &[(end, Support::fixed())]), Ok(()), "{case}, {end} held");
            }

            let sides = [("lower_x0", one(X)), ("lower_y0", one(Y))];
            let (_, motions) = free_motions(check_supports(&mesh, &sides), &case);
            match motions[..] {
                [RigidMotion::Translation { direction }] => {
                    assert!(length(cross(direction, Z)) <= 1e-9, "{case}: {direction:?}");
                }
                _ => panic!("{case}: {motions:?}"),
            }
            let top = ("upper_z1", one(Z));
            let (_, motions) = free_motions(check_supports(&mesh, std::slice::from_ref(&top)), &case);
            assert_eq!(motions.len(), 3, "{case}: {motions:?}");
            let [x, y] = sides;
            assert_eq!(check_supports(&mesh, &[x, y, top]), Ok(()), "{case}, held together");
        }
        // A gap of 1/1000 of the cells keeps the nodes apart, so that the mesh is valid without a tie.
        let apart = Mesh::new(join([
            cuboid(degree, "lower", [0.0, 0.0, -0.01], [0.01, 0.01, 0.0], [1, 1, 1]),
            cuboid(degree, "upper", [0.0, 0.0, 1e-5], [0.01, 0.01, 0.01], [1, 1, 1]),
        ]));
        let apart = apart.expect("separate parts");
        let found = check_supports(&apart, &[("lower_z0", Support::fixed())]);
        let (regions, motions) = free_motions(found, "without a tie");
        assert_eq!((regions, motions.len()), (vec!["upper".to_owned()], 6), "{degree:?}");
    }
}

/// Parts in a chain and in a ring. `a` lies at the bottom, `b` and `c` on it side by side, and `d` on both.
///
/// The ties `a-b`, `b-d` and `d-c` form a chain, in which each part hangs on the one before. With `c-a`, it is closed, and with `b-c`, four edges join three or more ties. One held part holds all others, and
/// without any, all have six motions in common. Without the tie `d-c`, `c` is free, although it touches `a`, `b` and `d`.
fn check_chains(degree: Degree) {
    const PAIRS: [[&str; 2]; 5] =
        [["a_left", "b_z0"], ["b_z1", "d_left"], ["d_right", "c_z1"], ["c_z0", "a_right"], ["b_x1", "c_x0"]];
    let y = [0.0, 0.007, 0.013, 0.02];
    let beam = |name: &str, low: f64, face: &str| {
        let x: Vec<_> = (0..=6).map(|i| 0.006 * f64::from(i)).collect();
        let mut mesh = grid(degree, [&x, &y, &[low, low + 0.01]]);
        add_part(&mut mesh, face, "left", |x| x[0] < 0.018);
        add_part(&mut mesh, face, "right", |x| x[0] > 0.018);
        mesh.surfaces.retain(|(surface, _)| surface != face);
        part(mesh, name)
    };
    // `b` and `c` are narrower than the beams and than each other, so that no nodes of different parts coincide.
    let block = |name: &str, x: [f64; 2], inset: f64, cells: [usize; 3]| {
        cuboid(degree, name, [x[0], inset, 0.0], [x[1], 0.02 - inset, 0.01], cells)
    };
    let data = join([
        beam("a", -0.01, "z1"),
        block("b", [0.0005, 0.018], 0.0005, [4, 4, 2]),
        block("c", [0.018, 0.0355], 0.001, [5, 5, 3]),
        beam("d", 0.01, "z0"),
    ]);
    for count in [3, 4, 5] {
        let mut number = 0;
        for_all_directions(&PAIRS[..count], |ties, directions| {
            // Each factorization of quadratic elements takes a tenth of a second, so only some directions.
            number += 1;
            if degree == Degree::Quadratic && number % 11 != 1 {
                return;
            }
            let case = format!("{degree:?}, {count} ties, {directions}");
            let mesh = tied(data.clone(), ties);
            let (_, motions) = free_motions(check_supports(&mesh, &[]), &case);
            assert_eq!(motions.len(), 6, "{case}: {motions:?}");
            for end in ["a_z0", "c_x1"] {
                let found = check_supports(&mesh, &[(end, Support::fixed())]);
                assert_eq!(found, Ok(()), "{case}, {end} held");
            }
        });
    }
    for_all_directions(&PAIRS[..2], |ties, directions| {
        let mesh = tied(data.clone(), ties);
        let found = check_supports(&mesh, &[("a_z0", Support::fixed())]);
        let (regions, motions) = free_motions(found, directions);
        assert_eq!((regions, motions.len()), (vec!["c".to_owned()], 6), "{directions}");
    });
}

/// See [`check_chains`].
#[test]
fn chains_and_circles_of_linear_elements_hold_together() {
    check_chains(Degree::Linear);
}

/// See [`check_chains`].
#[test]
#[ignore = "slow: many directions of the ties"]
fn chains_and_circles_of_quadratic_elements_hold_together() {
    check_chains(Degree::Quadratic);
}

// Input that makes no sense.

/// A load on a tied surface, also on one of another name that contains one of its faces, is an error that names both.
#[test]
fn tied_surfaces_take_no_loads() {
    for degree in DEGREES {
        let mut data = stacked(degree, SECTION, HEIGHTS, [[3, 3, 1], [4, 4, 1]], &tilted().0);
        add_part(&mut data, "lower_z1", "patch", |x| x[0] < 0.11);
        let mesh = tied(data, &[tie("glue", "lower_z1", "upper_z0")]);
        let model = ElasticModel {
            elasticities: named([("lower", metal().elasticity()), ("upper", metal().elasticity())]),
            supports: named([("lower_z0", Support::fixed())]),
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        for name in ["lower_z1", "upper_z0", "patch"] {
            let pressure =
                ElasticLoads { pressures: named([(name, Value::Uniform(1e6))]), ..Default::default() };
            let traction = ElasticLoads {
                tractions: named([(name, VectorValue::Uniform([1e6, 0.0, 0.0]))]),
                ..Default::default()
            };
            for loads in [pressure, traction] {
                let error = problem.solve(&loads).expect_err("a tied surface");
                assert_eq!(error, ElasticError::TiedSurface { name: name.into(), tie: "glue".into() });
            }
        }
    }
}

/// If the whole dependent surface is held along some direction, no vertex is left that could follow the other side in this direction. The independent surface may be held, and the other part then follows
/// it: with a given displacement `u = a + ω × x`, without stress.
#[test]
fn a_held_surface_cannot_depend() {
    let (place, frame) = tilted();
    let motion = Rigid { shift: [1e-4, 2e-4, -3e-4], turn: [2e-3, -1e-3, 3e-3], centre: place.shift };
    let field = |x: Vector| motion.at(x);
    for degree in DEGREES {
        let data = stacked(degree, SECTION, HEIGHTS, ratio(3, 4), &place);
        for (ties, is_valid) in both_ways("lower_z1", "upper_z0").into_iter().zip([false, true]) {
            let mesh = tied(data.clone(), std::slice::from_ref(&ties));
            for support in [
                Support::fixed(),
                along(&[Z]),
                along(&[frame.axes[2]]),
                along(&[[1.0, 2.0, 2.0], [0.0, 1.0, -1.0]]),
            ] {
                let model = ElasticModel {
                    elasticities: named([("lower", metal().elasticity()), ("upper", rubber().elasticity())]),
                    supports: named([("lower_z0", Support::fixed()), ("lower_z1", support.clone())]),
                    ..Default::default()
                };
                let result = Elastostatics::new(&mesh, &model, &SparseCholesky);
                if !is_valid {
                    let expected = ElasticError::Tie(MeshError::TieTooCoarse("tie".into()));
                    assert_eq!(result.err(), Some(expected), "{degree:?}, {support:?}");
                    continue;
                }
                let problem = result.expect("valid model");
                let displacements =
                    named(["lower_z0", "lower_z1"].map(|n| (n, VectorValue::Function(&field))));
                let found = problem
                    .solve(&ElasticLoads { displacements, ..Default::default() })
                    .expect("valid loads");
                let errors = mesh
                    .nodes()
                    .iter()
                    .zip(&found.values)
                    .map(|(&x, &u)| length(difference(u, motion.at(x))));
                let error = errors.fold(0.0, f64::max) / length(motion.shift);
                assert!(error <= SOLVER_PRECISION, "{degree:?}, {support:?}: {error:e}");
            }
        }
    }
}

// Meshes that match.

/// A body of two materials whose meshes match at the plane x = 30 mm, in one piece or with a tie. Its sides slide, its end `x0` too, and the end `x1` is free. Returns the displacement at the nodes of all elements and the stress of all elements, in the
/// same order.
///
/// With `L` along y and `H` along z, the volume forces `f = S (cos(π y/L) cos(π z/H), sin(π y/L) cos(π z/H), cos(π y/L) sin(π z/H))` continue smoothly when the body is reflected at its sliding sides. So
/// the solution is smooth in each material, also at the edges where the interface meets these sides.
fn matching(degree: Degree, cells: usize, ties: Option<&TiedSurfaces>) -> (Vec<Vector>, Vec<[[f64; 6]; 4]>) {
    const SIZE: Vector = [0.06, 0.05, 0.04];
    let materials = [metal(), Material::isotropic(10e9, 0.2)];
    let force = |strength: f64| {
        move |[_, y, z]: Vector| {
            let ((sin_y, cos_y), (sin_z, cos_z)) =
                ((PI * y / SIZE[1]).sin_cos(), (PI * z / SIZE[2]).sin_cos());
            scaled(strength, [cos_y * cos_z, sin_y * cos_z, cos_y * sin_z])
        }
    };
    let forces = [force(3e7), force(-1e7)];
    let planes = |length: f64, n: usize| (0..=n).map(|i| length * i as f64 / n as f64).collect::<Vec<_>>();
    let (x, y, z) = (planes(SIZE[0], 2 * cells), planes(SIZE[1], cells), planes(SIZE[2], cells));
    let data = distorted_grid(degree, [&x, &y, &z], 0.15, &[x[cells]]);
    let data = divide(data, ["lower", "upper"], "joint", |p| p[0] > 0.03);
    let mesh = match ties {
        None => Mesh::new(data).expect("valid mesh"),
        Some(ties) => tied(separate(&data), std::slice::from_ref(ties)),
    };
    let sides = mesh.surfaces().iter().map(|surface| surface.name());
    let supports = sides.filter_map(|name| {
        let axis = match name.rsplit('_').next() {
            Some("x0") => X,
            Some("y0" | "y1") => Y,
            Some("z0" | "z1") => Z,
            _ => return None,
        };
        Some((name.to_owned(), along(&[axis])))
    });
    let model = ElasticModel {
        elasticities: named([("lower", materials[0].elasticity()), ("upper", materials[1].elasticity())]),
        supports: supports.collect(),
        ..Default::default()
    };
    let loads = ElasticLoads {
        body_forces: named([
            ("lower", VectorValue::Function(&forces[0])),
            ("upper", VectorValue::Function(&forces[1])),
        ]),
        ..Default::default()
    };
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let found = problem.solve(&loads).expect("valid loads");
    let stresses = problem.stresses(&found, None).expect("a value per node");
    // The separate parts keep the order of the elements in each region.
    let order: Vec<_> = mesh.regions().iter().flat_map(|region| region.elements()).copied().collect();
    let values = order.iter().flat_map(|&e| mesh.elements().nodes(e)).map(|&n| found.values[n]).collect();
    (values, order.iter().map(|&e| stresses[e]).collect())
}

/// A tie between matching meshes gives the solution of the mesh in one piece: the jump is a linear combination of the shape functions of the nodes at the interface, and there is one condition for each
/// node and direction. Where a support holds a direction at the edge of both sides, the jump is zero anyway.
#[test]
fn matching_meshes_are_joined_exactly() {
    for degree in DEGREES {
        let (expected, stresses) = matching(degree, 4, None);
        let size = expected.iter().copied().map(length).fold(0.0, f64::max);
        let highest = stresses.iter().flatten().flatten().map(|s| s.abs()).fold(0.0, f64::max);
        for ties in both_ways("lower_joint", "upper_joint") {
            let (found, tied) = matching(degree, 4, Some(&ties));
            assert_eq!(found.len(), expected.len());
            let errors = found.iter().zip(&expected).map(|(&a, &b)| length(difference(a, b)));
            let error = errors.fold(0.0, f64::max) / size;
            let pairs = tied.iter().flatten().flatten().zip(stresses.iter().flatten().flatten());
            let stress = pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / highest;
            let case = format!("{degree:?}, {} depends", ties.dependent);
            println!("{case}: displacement {error:.1e}, stress {stress:.1e}");
            assert!(error.max(stress) <= SOLVER_PRECISION, "{case}: {error:e}, {stress:e}");
        }
    }
}

/// The same for a chip that covers only a part of the plate, whose whole upper face is tied. The edges beside the chip have no condition and must not disturb those at its rim.
#[test]
fn a_chip_on_matching_faces_is_joined_exactly() {
    for degree in DEGREES {
        let data = chip_in_one_piece(degree);
        let displacements = |mesh: &Mesh, base: &'static str, end: &'static str| {
            let model = ElasticModel {
                elasticities: named([
                    ("plate", metal().elasticity()),
                    ("chip", Material::isotropic(10e9, 0.2).elasticity()),
                ]),
                supports: named([(base, Support::fixed())]),
                ..Default::default()
            };
            let tractions = named([(end, VectorValue::Uniform([1e6, 2e6, -1e6]))]);
            let problem = Elastostatics::new(mesh, &model, &SparseCholesky).expect("valid model");
            let found =
                problem.solve(&ElasticLoads { tractions, ..Default::default() }).expect("valid loads").values;
            let elements = mesh.regions().iter().flat_map(|region| region.elements());
            elements.flat_map(|&e| mesh.elements().nodes(e)).map(|&n| found[n]).collect::<Vec<_>>()
        };
        let expected = displacements(&Mesh::new(data.clone()).expect("valid mesh"), "base", "end");
        let size = expected.iter().copied().map(length).fold(0.0, f64::max);
        for ties in both_ways("plate_top", "chip_top") {
            let mesh = tied(separate(&data), std::slice::from_ref(&ties));
            let found = displacements(&mesh, "plate_base", "chip_end");
            let errors = found.iter().zip(&expected).map(|(&a, &b)| length(difference(a, b)));
            let error = errors.fold(0.0, f64::max) / size;
            assert!(error <= SOLVER_PRECISION, "{degree:?}, {} depends: {error:e}", ties.dependent);
        }
    }
}

// Smooth fields that no element contains.

#[test]
fn wavy_field_satisfies_its_equations() {
    let (place, frame) = tilted();
    let field = Wavy { frame, materials: wavy_materials() };
    for (part, s) in [(0, -0.02), (1, 0.015)] {
        let points = [[0.01, 0.02, s], [0.05, 0.01, 0.5 * s]].map(|x| place.point(x));
        assert_equations(&field, part, &points, 2e-5);
    }
    for x in [[0.0, 0.0, 0.0], [0.05, 0.01, 0.0], [0.03, 0.05, 0.0]] {
        assert_bond(&field, [0, 1], place.point(x), frame.axes[2]);
    }
}

/// An isotropic and an orthotropic material.
fn wavy_materials() -> [Material; 2] {
    [metal(), Material::orthotropic(material_axes())]
}

/// Checks the orders of the errors of the displacement and the stress on meshes whose cells are `1 / cells` in size: of a solution, and of the same field in the same meshes of the parts without a tie, each
/// [`alone`] under the exact traction at the interface. Elements of degree p have the order `p + 1` for the displacement and p for the stress, and a tie keeps them if the multipliers contain all polynomials of
/// degree `p - 1`.
///
/// On meshes that a test can afford, the parts alone are often below these orders by more than 0.15, where their surfaces are loaded. The field with exact nodal values does not show this, because its
/// stress has larger errors than that of the solution. So these orders must come within 0.15 of those of theory or of the parts alone, whichever are lower. The displacement of quadratic elements always has to reach the
/// order of theory. If a tie added an error whose order is lower by one half, it would soon exceed that of the parts, so the error on the finest meshes must not be more than a fifth larger at flat interfaces.
#[track_caller]
fn assert_orders(degree: Degree, errors: &[[[f64; 2]; 2]], cells: &[usize], is_curved: bool, case: &str) {
    let expected: [f64; 2] = if degree == Degree::Linear { [2.0, 1.0] } else { [3.0, 2.0] };
    for (i, quantity) in ["displacement", "stress"].into_iter().enumerate() {
        let [solution, parts] = [0, 1].map(|j| errors.iter().map(|e| e[j][i]).collect::<Vec<_>>());
        let [found, best] = [&solution, &parts].map(|errors| orders(errors, cells));
        println!(
            "{case}: {quantity} {}, orders {found:.2?}; parts alone {}, {best:.2?}",
            short(&solution),
            short(&parts)
        );
        let last = found.len() - 1;
        let is_strict = degree == Degree::Quadratic && quantity == "displacement";
        let limit = if is_strict { expected[i] } else { expected[i].min(best[last]) } - 0.15;
        assert!(found[last] >= limit, "{case}: {quantity} {found:?}, parts alone {best:?}");
        // Two polygons that approximate one curve add an error of the same order.
        let ratio = solution[last + 1] / parts[last + 1];
        assert!(
            is_curved || ratio <= 1.2,
            "{case}: {quantity} has {ratio:.2} times the error of the parts alone"
        );
    }
}

/// Errors of both parts together.
fn together([a, b]: [[f64; 2]; 2]) -> [f64; 2] {
    std::array::from_fn(|i| a[i].hypot(b[i]))
}

fn check_wavy(degree: Degree, [m, n]: [usize; 2], levels: &[usize], formulation: Formulation, held: bool) {
    let (place, frame) = tilted();
    let field = Wavy { frame, materials: wavy_materials() };
    let condition = |name: &str| {
        let is_loaded =
            ["lower_z1", "upper_z0"].contains(&name) || !held && !["lower_z0", "upper_z1"].contains(&name);
        Some(if is_loaded { Traction } else { Fixed })
    };
    let meshes: Vec<_> = levels
        .iter()
        .map(|&level| {
            let cells = [m, n].map(|n| [n * level, n * level, n * level / 2]);
            stacked_smoothly(degree, SECTION, HEIGHTS, cells, &place)
        })
        .collect();
    let setup = Setup { formulations: &[formulation; 2], ..Default::default() };
    let parts = meshes.iter().map(|data| {
        together([0, 1].map(|part| {
            let field = Alone { field: &field, part };
            let mesh = Mesh::new(alone(data, part)).expect("valid mesh");
            let solved = solve_bonded(&mesh, &field, &setup, condition);
            l2_errors(&mesh, &field, &solved.found.values, &solved.stresses)
        }))
    });
    let parts: Vec<_> = parts.collect();
    for ties in both_ways("lower_z1", "upper_z0") {
        let errors = meshes.iter().zip(&parts).map(|(data, &parts)| {
            let mesh = tied(data.clone(), std::slice::from_ref(&ties));
            let solved = solve_bonded(&mesh, &field, &setup, condition);
            // The traction of the field is 10 MPa at most.
            let scale = 1e7 * mesh.area(mesh.surface("lower_z1").expect("surface"));
            let rest = imbalance(&mesh, &solved.found) / scale;
            assert!(rest <= SOLVER_PRECISION, "imbalance of {rest:e}");
            [l2_errors(&mesh, &field, &solved.found.values, &solved.stresses), parts]
        });
        let errors: Vec<_> = errors.collect();
        let case =
            format!("{degree:?}, {formulation:?}, {m}:{n}, {} depends, sides held: {held}", ties.dependent);
        assert_orders(degree, &errors, levels, false, &case);
    }
}

/// Both choices of the dependent side. The coarser one is the critical choice: fewer multipliers, and the finer side can follow them less freely.
#[test]
fn linear_elements_converge_across_a_tie() {
    check_wavy(Degree::Linear, [1, 2], &[4, 6], Standard, false);
}

/// See [`linear_elements_converge_across_a_tie`].
#[test]
fn quadratic_elements_converge_across_a_tie() {
    check_wavy(Degree::Quadratic, [1, 2], &[2, 4], Standard, false);
}

/// See [`linear_elements_converge_across_a_tie`]. With held sides, the multipliers at the edge of the interface are missing.
#[test]
#[ignore = "slow: 2 meshes for each of 8 cases"]
fn linear_elements_converge_between_very_different_meshes() {
    for cells in [[1, 3], [3, 1]] {
        for held in [false, true] {
            check_wavy(Degree::Linear, cells, &[4, 6], Standard, held);
        }
    }
}

/// See [`linear_elements_converge_between_very_different_meshes`].
#[test]
#[ignore = "slow: cells 1:3"]
fn quadratic_elements_converge_between_very_different_meshes() {
    for cells in [[1, 3], [3, 1]] {
        check_wavy(Degree::Quadratic, cells, &[2, 4], Standard, false);
    }
}

/// See [`linear_elements_converge_between_very_different_meshes`]. With two cells along the edge of the dependent surface, only one vertex would be left that is not held.
#[test]
#[ignore = "slow: finer meshes"]
fn quadratic_elements_converge_across_a_tie_with_held_sides() {
    for cells in [[1, 2], [2, 1]] {
        check_wavy(Degree::Quadratic, cells, &[4, 6], Standard, true);
    }
}

/// See [`linear_elements_converge_across_a_tie`]. Nearly incompressible elements have the same orders for ordinary materials.
#[test]
#[ignore = "slow: many unknowns at faces"]
fn nearly_incompressible_elements_converge_across_a_tie() {
    check_wavy(Degree::Quadratic, [1, 2], &[2, 4], NearlyIncompressible, false);
}

// Curved interfaces.

/// Steel inside an aluminium ring or one that is nearly incompressible.
fn rings(poisson: f64) -> [Ring; 2] {
    let [a, b, c] = RADII;
    [Ring::new([a, b], 200e9, 0.3), Ring::new([b, c], 70e9, poisson)]
}

/// Two bonded rings under an inner pressure of 50 MPa, and two that are 70 K warmer, where the inner one expands more.
fn ring_fields(poisson: f64) -> [(&'static str, BondedRings, f64); 2] {
    const PRESSURE: f64 = 50e6;
    let loaded = under_pressure(rings(poisson).to_vec(), PRESSURE);
    let loaded = BondedRings { rings: [loaded[0], loaded[1]], expansions: [0.0; 2], warming: 0.0 };
    let shrunk = BondedRings::shrunk(rings(poisson), [17e-6, 5e-6], 70.0);
    [("pressure", loaded, PRESSURE), ("interference", shrunk, 0.0)]
}

#[test]
fn rings_satisfy_their_equations() {
    let at = |r: f64, angle: f64| [r * angle.cos(), r * angle.sin(), 0.01];
    for poisson in [0.33, 0.4999] {
        for (name, field, pressure) in ring_fields(poisson) {
            for (part, r) in [(0, 0.07), (1, 0.13)] {
                // The error of the differences, about `(step / r)²`, grows with K/G.
                assert_equations(&field, part, &[at(r, 0.3), at(r, 1.2)], 2e-6);
            }
            for angle in [0.0_f64, 0.4, 1.3] {
                assert_bond(&field, [0, 1], at(RADII[1], angle), [angle.cos(), angle.sin(), 0.0]);
            }
            let ends = [field.rings[0].radial(RADII[0])[1], field.rings[1].radial(RADII[2])[1]];
            println!("{name}, ν = {poisson}: {:.3} MPa at the interface", 1e-6 * field.at_interface());
            assert!((ends[0] + pressure).abs() <= 1e-3, "{name}: {ends:?} Pa");
            assert!(ends[1].abs() <= 1e-3, "{name}: {ends:?} Pa");
            assert!(field.at_interface() < -1e6, "{name} presses the rings together");
        }
    }
}

/// The faces of both sides approximate the same cylinder in different ways. Flat ones deviate from it by a distance of the second order in their size, curved ones by at least the third, so that the orders are those
/// of a flat interface. Two planes of symmetry and two planes across the axis cut the tie.
///
/// The force through the tie on the quarter is `∫ σ_r e_r dA = σ_r(b) b H (1, 1, 0)` on the inner ring. It pairs the traction, whose error has the order p in the dual of the traces, with a uniform displacement, so its error has at
/// least the order p.
fn check_rings(degree: Degree, cells: [[usize; 3]; 2], levels: &[usize], poisson: f64, outer: Formulation) {
    let order = if degree == Degree::Linear { 1.0 } else { 2.0 };
    let condition = |surface: &str| {
        let (_, face) = surface.split_once('_')?;
        let axis = match face {
            "x0" => X,
            "y0" => Y,
            "bottom" | "top" => Z,
            _ => return None,
        };
        Some(Along(vec![axis]))
    };
    let formulations = [Standard, outer];
    let meshes: Vec<_> = levels
        .iter()
        .map(|&level| shells(degree, RADII, HEIGHT, cells.map(|cells| cells.map(|n| n * level))))
        .collect();
    for (name, field, pressure) in ring_fields(poisson) {
        let contact = -field.at_interface();
        let pressures =
            [vec![("inside_inner", pressure), ("inside_outer", contact)], vec![("outside_inner", contact)]];
        let parts = meshes.iter().map(|data| {
            together([0, 1].map(|part| {
                let field = Alone { field: &field, part };
                let mesh = Mesh::new(alone(data, part)).expect("valid mesh");
                let setup = Setup {
                    formulations: &formulations[part..=part],
                    pressures: pressures[part].clone(),
                    ..Default::default()
                };
                let solved = solve_bonded(&mesh, &field, &setup, condition);
                l2_errors(&mesh, &field, &solved.found.values, &solved.stresses)
            }))
        });
        let parts: Vec<_> = parts.collect();
        for ties in both_ways("inside_outer", "outside_inner") {
            let case = format!(
                "{degree:?}, {name}, ν = {poisson}, {outer:?}, {cells:?}, {} depends",
                ties.dependent
            );
            let sign = if ties.dependent == "inside_outer" { -1.0 } else { 1.0 };
            let scale = contact * RADII[1] * HEIGHT;
            let (mut errors, mut of_force) = (Vec::new(), Vec::new());
            for (data, &parts) in meshes.iter().zip(&parts) {
                let mesh = tied(data.clone(), std::slice::from_ref(&ties));
                let setup = Setup {
                    formulations: &formulations,
                    pressures: vec![("inside_inner", pressure)],
                    ..Default::default()
                };
                let Solved { found, stresses, .. } = solve_bonded(&mesh, &field, &setup, condition);
                let rest = imbalance(&mesh, &found) / scale;
                assert!(rest <= precision(&[metal(), field.material(1)]), "{case}: imbalance of {rest:e}");
                errors.push([l2_errors(&mesh, &field, &found.values, &stresses), parts]);
                let through = [sign * scale, sign * scale, 0.0];
                of_force.push(length(difference(found.forces.ties["tie"], through)) / scale);
            }
            assert_orders(degree, &errors, levels, true, &case);
            let found = orders(&of_force, levels);
            println!("{case}: errors of the force {}, orders {found:.2?}", short(&of_force));
            assert!(found[found.len() - 1] >= order - 0.15, "{case}: orders of the force {found:?}");
        }
    }
}

#[test]
fn linear_elements_converge_at_a_curved_interface() {
    check_rings(Degree::Linear, [[2, 4, 2], [3, 7, 3]], &[1, 2, 4], 0.33, Standard);
}

/// See [`linear_elements_converge_at_a_curved_interface`].
#[test]
#[ignore = "slow: 3 meshes for each of 4 cases"]
fn quadratic_elements_converge_at_a_curved_interface() {
    check_rings(Degree::Quadratic, [[1, 2, 2], [2, 3, 3]], &[1, 2, 3], 0.33, Standard);
}

/// See [`linear_elements_converge_at_a_curved_interface`].
#[test]
#[ignore = "slow: many unknowns at faces"]
fn nearly_incompressible_elements_converge_at_a_curved_interface() {
    check_rings(Degree::Quadratic, [[1, 2, 2], [2, 3, 3]], &[1, 2, 3], 0.4999, NearlyIncompressible);
}

// Joints and ties.

/// Two regions in one piece with a joint between them, and a third one tied to both, so that the joint ends at the tie.
fn joint_at_a_tie(degree: Degree) -> MeshData {
    let y = [0.0, 0.01, 0.02, 0.03];
    let layers = distorted_grid(degree, [&[0.0, 0.01, 0.02, 0.03, 0.04], &y, &y], 0.1, &[0.02]);
    let layers = divide(layers, ["left", "right"], "joint", |x| x[0] > 0.02);
    join([layers, cuboid(degree, "upper", [0.0, 0.0, 0.03], [0.04, 0.03, 0.05], [5, 4, 2])])
}

/// A joint resists heat, but both of its sides have the same displacement. So a field that the elements contain is found again on the mesh that is split there, with nodes of both copies in the tie, on either side of it.
#[test]
fn a_joint_that_ends_at_a_tie_stays_closed() {
    let frame = Frame::new([0.0, 0.0, 0.03], X, Y);
    for degree in DEGREES {
        let materials = [metal(), Material::orthotropic(material_axes())];
        let field = Layered::new(degree, frame, materials).with_sides(&[0, 0, 1]);
        for ties in both_ways("z1", "upper_z0") {
            let mesh = tied(joint_at_a_tie(degree), std::slice::from_ref(&ties));
            let split = mesh.split(&["joint"]).expect("internal surface");
            assert!(split.nodes().len() > mesh.nodes().len());
            let solved = solve_bonded(&split, &field, &Setup::default(), |surface| match surface {
                "joint" => None,
                "z0" => Some(Fixed),
                "y0" | "upper_y0" => Some(Along(vec![Y])),
                _ => Some(Traction),
            });
            let case = format!("{degree:?}, split, {} depends", ties.dependent);
            assert_bonded(&split, &field, &solved, SOLVER_PRECISION, &case);
        }
    }
}

/// A curved tie at which a joint ends, with different materials on all sides and loads for which there is no exact solution: every node of the split mesh has the displacement of the node with the same tag in the mesh that is not split.
#[test]
fn a_joint_does_not_change_the_displacement() {
    let bent = |[x, y, z]: Vector| [x, y, z + 100.0 * x * x * x + 3.0 * y * y * (1.0 - 20.0 * y)];
    for degree in DEGREES {
        for ties in both_ways("z1", "upper_z0") {
            let mesh = tied(moved(joint_at_a_tie(degree), bent), std::slice::from_ref(&ties));
            let split = mesh.split(&["joint"]).expect("internal surface");
            let solve = |mesh: &Mesh| -> Displacement {
                let model = ElasticModel {
                    elasticities: named([
                        ("left", metal().elasticity()),
                        ("right", Material::isotropic(5e9, 0.4).elasticity()),
                        ("upper", Material::isotropic(200e9, 0.3).elasticity()),
                    ]),
                    supports: named([("x0", Support::fixed()), ("upper_y0", along(&[Y]))]),
                    ..Default::default()
                };
                let loads = ElasticLoads {
                    pressures: named([("upper_z1", Value::Uniform(1e6))]),
                    tractions: named([("x1", VectorValue::Uniform([2e6, -1e6, 3e6]))]),
                    ..Default::default()
                };
                let problem = Elastostatics::new(mesh, &model, &SparseCholesky).expect("valid model");
                problem.solve(&loads).expect("valid loads")
            };
            let (expected, found) = (solve(&mesh), solve(&split));
            let size = expected.values.iter().copied().map(length).fold(0.0, f64::max);
            let mut error = 0.0_f64;
            for (value, tag) in found.values.iter().zip(split.node_tags()) {
                let node = mesh.node_tags().iter().position(|other| other == tag).expect("same tags");
                error = error.max(length(difference(*value, expected.values[node])) / size);
            }
            let force = difference(found.forces.ties["tie"], expected.forces.ties["tie"]);
            let force = length(force) / length(expected.forces.ties["tie"]);
            println!("{degree:?}, {} depends: displacement {error:.1e}, force {force:.1e}", ties.dependent);
            assert!(error.max(force) <= SOLVER_PRECISION, "{degree:?}, {} depends", ties.dependent);
        }
    }
}

// A lens in its cell.

/// Quarter of a lens of glass with a bore of 4 mm and an edge of 6 mm, in a cell of aluminium. Between both lies a ring of silicone rubber of 0.5 mm, a fortieth of the radius of the lens, which hardly changes its volume. Two load cases: the assembly is 40 K
/// colder than the temperature at which the rubber set, and it accelerates with 10 g along the axis. The bottom of the cell is held along the axis.
struct Lens;

impl Lens {
    /// Radii in m.
    const RADII: [f64; 4] = [0.002, 0.02, 0.0205, 0.025];
    const HEIGHT: f64 = 0.006;
    const NAMES: [&str; 3] = ["lens", "bond", "cell"];
    /// Cells along the radius of each part.
    const LAYERS: [usize; 3] = [3, 2, 2];

    fn planes(start: f64, end: f64, cells: usize) -> Vec<f64> {
        (0..=cells).map(|i| start + (end - start) * i as f64 / cells as f64).collect()
    }

    fn mesh(radii: &[f64], [around, along]: [usize; 2]) -> MeshData {
        let angles = Self::planes(0.0, FRAC_PI_2, around);
        let heights = Self::planes(0.0, Self::HEIGHT, along);
        let names = ["inner", "outer", "y0", "x0", "bottom", "top"];
        mapped(Degree::Quadratic, [radii, &angles, &heights], names, |[r, angle, z]| {
            [r * angle.cos(), r * angle.sin(), z]
        })
    }

    fn radii(part: usize) -> Vec<f64> {
        Self::planes(Self::RADII[part], Self::RADII[part + 1], Self::LAYERS[part])
    }

    /// The assembly in one piece.
    fn whole(cells: [usize; 2]) -> Mesh {
        let radii = [Self::radii(0), Self::radii(1)[1..].to_vec(), Self::radii(2)[1..].to_vec()].concat();
        let mut data = Self::mesh(&radii, cells);
        let corners: Vec<Vec<usize>> =
            (0..data.elements.len()).map(|e| data.elements.nodes(e)[..4].to_vec()).collect();
        // The middle of an element lies between the cylinders, which pass through its corners.
        let radius = |node: usize| data.nodes[node][0].hypot(data.nodes[node][1]);
        let part = |e: usize| {
            let middle = corners[e].iter().map(|&node| radius(node)).sum::<f64>() / 4.0;
            Self::RADII[1..3].iter().filter(|&&r| middle > r).count()
        };
        let of = |i: usize| (0..corners.len()).filter(|&e| part(e) == i).collect();
        data.regions = (0..3).map(|i| (Self::NAMES[i].to_owned(), of(i))).collect();
        add_part(&mut data, "bottom", "cell_bottom", |x| x[0].hypot(x[1]) > Self::RADII[2]);
        data.surfaces.retain(|(name, _)| name != "bottom");
        Mesh::new(data).expect("valid mesh")
    }

    /// Three parts with the given cells around the axis and along it, and the given ties.
    fn parts(cells: [[usize; 2]; 3], ties: &[TiedSurfaces]) -> Mesh {
        let parts = (0..3).map(|i| part(Self::mesh(&Self::radii(i), cells[i]), Self::NAMES[i]));
        tied(join(parts), ties)
    }

    /// Displacements of the nodes of the lens for each load case.
    fn solve(mesh: &Mesh) -> [Vec<Vector>; 2] {
        let all = |values: [f64; 3]| named([0, 1, 2].map(|i| (Self::NAMES[i], values[i])));
        let elasticity = |young, poisson| Elasticity::isotropic(young, poisson).expect("valid");
        let expansion = |value| Expansion::isotropic(value).expect("valid");
        let mut supports = BTreeMap::new();
        for surface in mesh.surfaces() {
            let name = surface.name();
            let normal = match name {
                _ if name.ends_with("y0") => Y,
                _ if name.ends_with("x0") => X,
                "cell_bottom" => Z,
                _ => continue,
            };
            supports.insert(name.to_owned(), along(&[normal]));
        }
        let model = ElasticModel {
            elasticities: named([
                ("lens", elasticity(82e9, 0.206)),
                ("bond", elasticity(2e6, 0.4995)),
                ("cell", elasticity(69e9, 0.33)),
            ]),
            densities: all([2510.0, 1100.0, 2700.0]),
            expansions: named([
                ("lens", expansion(7.1e-6)),
                ("bond", expansion(250e-6)),
                ("cell", expansion(23.6e-6)),
            ]),
            stress_free_temperatures: all([293.0; 3]),
            formulations: named([("bond", Formulation::NearlyIncompressible)]),
            supports,
            joints: BTreeMap::new(),
        };
        let problem = Elastostatics::new(mesh, &model, &SparseCholesky).expect("valid model");
        let cold = vec![253.0; mesh.nodes().len()];
        let cases = [
            ElasticLoads { temperature: Some(&cold), ..Default::default() },
            ElasticLoads { gravity: Some([0.0, 0.0, -98.1]), ..Default::default() },
        ];
        let lens = Self::nodes(mesh);
        cases.map(|loads| {
            let found = problem.solve(&loads).expect("valid loads");
            lens.iter().map(|&node| found.values[node]).collect()
        })
    }

    /// Nodes of the lens. They have the same order for the same cells, because each part is meshed alike.
    fn nodes(mesh: &Mesh) -> Vec<usize> {
        let lens = mesh.regions().iter().find(|region| region.name() == "lens").expect("lens");
        let nodes: BTreeSet<_> =
            lens.elements().iter().flat_map(|&e| mesh.elements().nodes(e)).copied().collect();
        nodes.into_iter().collect()
    }

    /// For every node of the lens in `of` the place of the same one in `among`. Closing gaps moves nodes a little.
    fn places(of: &Mesh, among: &Mesh) -> Vec<usize> {
        let others = Self::nodes(among);
        let place = |node: usize| {
            let distance = |i: &usize| length(difference(of.nodes()[node], among.nodes()[others[*i]]));
            let nearest =
                (0..others.len()).min_by(|a, b| distance(a).total_cmp(&distance(b))).expect("nodes");
            assert!(distance(&nearest) < 1e-5, "the lens has other cells");
            nearest
        };
        Self::nodes(of).into_iter().map(place).collect()
    }
}

/// Largest difference between two displacement fields of the lens, as a fraction of the largest displacement. First as they are, and then without the mean motion along the axis, which leaves the deformation.
fn differences(found: &[Vector], expected: &[Vector]) -> [f64; 2] {
    let mean = |values: &[Vector]| values.iter().map(|u| u[2]).sum::<f64>() / values.len() as f64;
    let shifted = |values: &[Vector], shift: f64| -> Vec<Vector> {
        values.iter().map(|u| [u[0], u[1], u[2] - shift]).collect()
    };
    [[0.0; 2], [mean(found), mean(expected)]].map(|shifts| {
        let (found, expected) = (shifted(found, shifts[0]), shifted(expected, shifts[1]));
        let largest = expected.iter().map(|&u| length(u)).fold(0.0, f64::max);
        let error = found.iter().zip(&expected).map(|(&a, &b)| length(difference(a, b))).fold(0.0, f64::max);
        error / largest
    })
}

/// The lens of an assembly whose parts are meshed one by one moves and deforms within 1 % like that of the mesh in one piece, if the finer of two surfaces depends. Otherwise, the lens hangs up to 3 % lower under its weight, because
/// the rubber is thinner than its cells are wide, and coarse conditions let it move more easily at its free edges.
///
/// The mesh in one piece is accurate to about 1 % itself: with 16 cells along the axis instead of 4, the lens sinks by 1.859 µm instead of 1.840 µm under 10 g.
#[test]
fn a_bonded_lens_moves_as_in_one_piece() {
    let whole = Lens::whole([10, 4]);
    let expected = Lens::solve(&whole);
    let ties = |dependent: bool| {
        let pair = |name: &str, part: &str, bond: &str| match dependent {
            true => tie(name, bond, part),
            false => tie(name, part, bond),
        };
        [pair("lens_bond", "lens_outer", "bond_inner"), pair("cell_bond", "cell_inner", "bond_outer")]
    };
    for (bond, cell, bond_depends) in
        [([14, 6], [7, 3], true), ([14, 6], [7, 3], false), ([7, 3], [13, 5], true), ([7, 3], [13, 5], false)]
    {
        let mesh = Lens::parts([[10, 4], bond, cell], &ties(bond_depends));
        for (case, (found, expected)) in
            ["40 K colder", "10 g"].iter().zip(Lens::solve(&mesh).iter().zip(&expected))
        {
            let expected: Vec<_> = Lens::places(&mesh, &whole).into_iter().map(|i| expected[i]).collect();
            let [whole, deformation] = differences(found, &expected);
            let is_recommended = bond_depends == (bond[0] > cell[0]);
            let limit = if is_recommended { 0.01 } else { 0.03 };
            let case = format!("bond {bond:?}, cell {cell:?}, bond depends: {bond_depends}, {case}");
            println!("{case}: {whole:.2e}, deformation {deformation:.2e}");
            assert!(whole.max(deformation) <= limit, "{case}: {whole}, {deformation}");
        }
    }
}

/// A plate on two separate pads. Supports hold one pad and every vertex of the plate that lies on this pad alone, so the vertices between both would only control the mean of the pads.
#[test]
fn supports_do_not_join_separate_contacts() {
    for degree in DEGREES {
        let lines = [0.0, 0.01, 0.02, 0.03];
        let plate = part(grid(degree, [&lines, &[0.0, 0.01], &[0.0, 0.01]]), "plate");
        let pad = |name: &str, x: [f64; 2]| {
            let even =
                |n: usize| (0..=n).map(|i| x[0] + (x[1] - x[0]) * i as f64 / n as f64).collect::<Vec<_>>();
            part(grid(degree, [&even(4), &[0.0, 0.004, 0.01], &[-0.01, 0.0]]), name)
        };
        let mut data = join([plate, pad("a", [0.0, 0.0148]), pad("b", [0.0152, 0.03])]);
        let triangles =
            |name: &str| data.surfaces.iter().find(|(other, _)| other == name).expect("surface").1.clone();
        let pads = match [triangles("a_z1"), triangles("b_z1")] {
            [Triangles::Tri3(a), Triangles::Tri3(b)] => Triangles::Tri3([a, b].concat()),
            [Triangles::Tri6(a), Triangles::Tri6(b)] => Triangles::Tri6([a, b].concat()),
            _ => unreachable!("one degree"),
        };
        data.surfaces.push(("pads".into(), pads));
        let mesh = tied(data, &[tie("glue", "plate_z0", "pads")]);
        let model = |supports: &[&str]| ElasticModel {
            elasticities: named(["plate", "a", "b"].map(|name| (name, metal().elasticity()))),
            supports: supports
                .iter()
                .map(|&name| (name.to_owned(), along(&[Z])))
                .chain([("b_z0".to_owned(), Support::fixed())])
                .collect(),
            ..Default::default()
        };
        assert!(Elastostatics::new(&mesh, &model(&["a_z0"]), &SparseCholesky).is_ok());
        let error = Elastostatics::new(&mesh, &model(&["a_z1", "plate_x0"]), &SparseCholesky).err();
        assert_eq!(error, Some(ElasticError::Tie(MeshError::TieTooCoarse("glue".into()))), "{degree:?}");
    }
}

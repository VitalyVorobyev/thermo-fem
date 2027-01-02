//! Parts on curved seats without friction: what they can do follows from the shape of the seat alone, not from its mesh.

use std::collections::BTreeMap;

use thermo_fem::elastic::*;
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::Elasticity;
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use validation::elasticity::{along, dot, length, named};
use validation::meshes::*;
use validation::ties::{Vector, join, moved};

/// Elements around a round seat. Mesh programs can leave the middle nodes of quadratic ones on the chords.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape {
    Linear,
    Straight,
    Round,
}

const SHAPES: [Shape; 3] = [Shape::Linear, Shape::Straight, Shape::Round];
const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];

/// Corners at the ends of the edges of an element, in the order of the middle nodes (docs/CONVENTIONS.md, "Node and face ordering").
const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];

/// A cylinder, in which the middle nodes between corners at the same radius have this radius too, if the elements are `Round`.
fn round(shape: Shape, radii: &[f64], heights: &[f64], sectors: usize) -> MeshData {
    let degree = if shape == Shape::Linear { Degree::Linear } else { Degree::Quadratic };
    let mut data = cylinder(degree, radii, heights, sectors);
    if let (Shape::Round, Elements::Tet10(all)) = (shape, &data.elements) {
        let radius = |x: Vector| x[0].hypot(x[1]);
        for nodes in all {
            for (edge, [a, b]) in EDGES.into_iter().enumerate() {
                let [a, b] = [a, b].map(|corner| radius(data.nodes[nodes[corner]]));
                let middle = &mut data.nodes[nodes[4 + edge]];
                if (a - b).abs() < 1e-9 && a > 0.0 {
                    let factor = a / radius(*middle);
                    *middle = [factor * middle[0], factor * middle[1], middle[2]];
                }
            }
        }
    }
    data
}
const SLIDES: ElasticJoint = ElasticJoint { normal: 1e13, tangential: 0.0 };

fn model(
    mesh: &Mesh,
    supports: impl IntoIterator<Item = (&'static str, Support)>,
    joints: &[&'static str],
) -> ElasticModel {
    let steel = Elasticity::isotropic(210e9, 0.3).expect("valid");
    ElasticModel {
        elasticities: mesh.regions().iter().map(|r| (r.name().to_owned(), steel.clone())).collect(),
        supports: named(supports),
        joints: named(joints.iter().map(|&name| (name, SLIDES))),
        ..Default::default()
    }
}

fn split(data: &MeshData, surfaces: &[&str]) -> Mesh {
    Mesh::new(data.clone()).expect("valid mesh").split(surfaces).expect("can be split")
}

fn check(mesh: &Mesh, model: &ElasticModel) -> Result<(), ElasticError> {
    Elastostatics::new(mesh, model, &SparseCholesky).map(|_| ())
}

/// The number of motions that are reported for a seat that does not clearly hold its part.
fn motions(result: Result<(), ElasticError>, part: &str, case: &str) -> Vec<RigidMotion> {
    match result {
        Err(ElasticError::CurvedSeat { regions, motions, .. }) => {
            assert_eq!(regions, [part], "{case}");
            motions
        }
        other => panic!("{case}: {other:?}"),
    }
}

fn axis(motion: &RigidMotion) -> Vector {
    match *motion {
        RigidMotion::Rotation { axis, .. } | RigidMotion::Screw { axis, .. } => axis,
        _ => panic!("{motion:?} is no rotation"),
    }
}

/// Turns every node about z by an angle that depends on its place, so that the facets are irregular but the radii stay.
fn twisted(amount: f64) -> impl Fn(Vector) -> Vector {
    move |[x, y, z]| {
        let (radius, angle) = (x.hypot(y), y.atan2(x));
        let angle = angle + amount * (angle + 2.0 * z + 0.3).sin() * (1.0 + 0.5 * z);
        [radius * angle.cos(), radius * angle.sin(), z]
    }
}

/// An oblique position in space and a size of centimetres.
fn placed([x, y, z]: Vector) -> Vector {
    let ((s, c), (t, d)) = (0.7_f64.sin_cos(), 0.4_f64.sin_cos());
    let (y, z) = (c * y - s * z, s * y + c * z);
    [d * x - t * y + 3.0, t * x + d * y - 1.0, z + 2.0].map(|x| 0.01 * x)
}

/// Direction of the z axis after [`placed`].
fn placed_axis() -> Vector {
    let (a, b) = (placed([0.0; 3]), placed([0.0, 0.0, 1.0]));
    std::array::from_fn(|i| (b[i] - a[i]) / 0.01)
}

/// A peg of radius 1 in a round hole, both from z = 0 on, with the rim of the lower end of the hole held. Surface `seat` between them.
fn shaft(shape: Shape, sectors: usize, heights: &[f64], twist: f64) -> MeshData {
    let is_outside = |x: Vector| x[0].hypot(x[1]) > 1.03;
    let data = round(shape, &[0.5, 1.0, 2.0], heights, sectors);
    let mut data = divide(data, ["peg", "hole"], "seat", is_outside);
    add_outer_faces(&mut data, "rim", |x| x[2] == heights[0] && x[0].hypot(x[1]) > 0.9);
    add_outer_faces(&mut data, "end", |x| x[2] == heights[0] && x[0].hypot(x[1]) < 1.03);
    moved(data, twisted(twist))
}

#[test]
fn a_shaft_turns_and_slides_in_its_bearings() {
    for (shape, sectors, twist) in SHAPES
        .into_iter()
        .flat_map(|d| [12, 16, 24, 48].into_iter().flat_map(move |n| [(d, n, 0.0), (d, n, 0.05)]))
    {
        let mut data = shaft(shape, sectors, &[0.0, 1.0, 2.0, 3.0], twist);
        add_part(&mut data, "seat", "low", |x| x[2] < 1.0);
        add_part(&mut data, "seat", "high", |x| x[2] > 1.0);
        add_part(&mut data, "seat", "right", |x| x[0] > 0.0);
        add_part(&mut data, "seat", "left", |x| x[0] < 0.0);
        let data = moved(data, placed);
        for joints in [&["seat"][..], &["low", "high"], &["right", "left"]] {
            let case = format!("{shape:?}, {sectors} sectors, twist {twist}, {joints:?}");
            let mesh = split(&data, joints);
            let fixed = || ("rim", Support::fixed());
            let found = motions(check(&mesh, &model(&mesh, [fixed()], joints)), "peg", &case);
            assert_eq!(found.len(), 2, "{case}: {found:?}");
            // A support at the end face holds the slide, and then the turn is left.
            let stop = ("end", along(&[placed_axis()]));
            let found = motions(check(&mesh, &model(&mesh, [fixed(), stop], joints)), "peg", &case);
            assert_eq!(found.len(), 1, "{case}: {found:?}");
            let cosine = dot(axis(&found[0]), placed_axis()).abs();
            assert!(cosine > 0.999, "{case}: {found:?}");
            // What the seat leaves free is held by the end.
            let all = ("end", Support::fixed());
            check(&mesh, &model(&mesh, [fixed(), all], joints)).expect(&case);
        }
    }
}

/// The flat bottom holds the slide, however long the pin is.
#[test]
fn a_pin_in_a_blind_hole_can_only_turn() {
    for shape in SHAPES {
        for (sectors, length, twist) in [12, 16, 24]
            .into_iter()
            .flat_map(|n| [1.0, 4.0, 8.0].into_iter().flat_map(move |l| [(n, l, 0.0), (n, l, 0.05 / l)]))
        {
            let heights: Vec<_> =
                [-1.0].into_iter().chain((0..=4).map(|i| length * f64::from(i) / 4.0)).collect();
            let data = round(shape, &[0.5, 1.0, 2.0], &heights, sectors);
            let is_outside = |x: Vector| x[2] < 0.0 || x[0].hypot(x[1]) > 1.04;
            let mut data = divide(data, ["pin", "hole"], "seat", is_outside);
            add_outer_faces(&mut data, "rim", |x| x[2] == -1.0);
            let mesh = split(&moved(moved(data, twisted(twist)), placed), &["seat"]);
            let case = format!("{shape:?}, {sectors} sectors, length {length}, twist {twist}");
            let model = model(&mesh, [("rim", Support::fixed())], &["seat"]);
            let found = motions(check(&mesh, &model), "pin", &case);
            assert_eq!(found.len(), 1, "{case}: {found:?}");
            let cosine = dot(axis(&found[0]), placed_axis()).abs();
            assert!(cosine > 0.999, "{case}: {found:?}");
        }
    }
}

/// Joins nodes at the same place and keeps the surfaces `sphere` and `top`.
fn fused(mut data: MeshData) -> MeshData {
    let (mut first, mut nodes) = (BTreeMap::new(), Vec::new());
    let number = |x: &Vector| {
        *first.entry(x.map(|x| (x * 1e9).round() as i64)).or_insert_with(|| {
            nodes.push(*x);
            nodes.len() - 1
        })
    };
    let number: Vec<usize> = data.nodes.iter().map(number).collect();
    match &mut data.elements {
        Elements::Tet4(all) => all.iter_mut().flatten().for_each(|n| *n = number[*n]),
        Elements::Tet10(all) => all.iter_mut().flatten().for_each(|n| *n = number[*n]),
    }
    data.surfaces.retain(|(name, _)| name == "sphere" || name == "top");
    for (_, triangles) in &mut data.surfaces {
        match triangles {
            Triangles::Tri3(all) => all.iter_mut().flatten().for_each(|n| *n = number[*n]),
            Triangles::Tri6(all) => all.iter_mut().flatten().for_each(|n| *n = number[*n]),
        }
    }
    data.node_tags = (1..=nodes.len() as u64).collect();
    MeshData { nodes, ..data }
}

#[test]
fn a_ball_turns_in_its_socket() {
    for (degree, level) in [(Degree::Linear, 2), (Degree::Linear, 3), (Degree::Quadratic, 2)] {
        let mut data = fused(join([ball(degree, level), hollow_sphere(degree, [1.0, 2.0], level)]));
        add_part(&mut data, "sphere", "low", |x| x[2] < 0.0);
        add_part(&mut data, "sphere", "high", |x| x[2] > 0.0);
        let uneven = |x| {
            let [x, y, z] = twisted(0.05)(x);
            let [y, z, x] = twisted(0.05)([y, z, x]);
            placed([x, y, z])
        };
        let data = moved(data, uneven);
        for joints in [&["sphere"][..], &["low", "high"]] {
            let case = format!("{degree:?}, level {level}, {joints:?}");
            let mesh = split(&data, joints);
            let model = model(&mesh, [("top", Support::fixed())], joints);
            let Err(ElasticError::CurvedSeat { motions, .. }) = check(&mesh, &model) else {
                panic!("{case}: accepted")
            };
            assert_eq!(motions.len(), 3, "{case}: {motions:?}");
            // All axes pass through the centre of the ball.
            for motion in &motions {
                // The facets may tilt a motion a little, so that it also slides by some micrometres per turn.
                let (through, lead) = match *motion {
                    RigidMotion::Rotation { through, .. } => (through, 0.0),
                    RigidMotion::Screw { through, lead, .. } => (through, lead),
                    _ => panic!("{case}: {motion:?}"),
                };
                assert!(lead.abs() < 5e-4, "{case}: {motion:?}");
                let centre = placed([0.0; 3]);
                let distance = length(std::array::from_fn(|i| through[i] - centre[i]));
                assert!(distance < 2e-4, "{case}: {distance:e} m from the centre");
            }
        }
    }
}

/// A conical seat holds everything but the rotation about its axis.
#[test]
fn a_cone_can_only_turn() {
    for (shape, sectors) in
        [(Shape::Linear, 48), (Shape::Straight, 32), (Shape::Round, 12), (Shape::Round, 24)]
    {
        for half_angle in [10.0_f64, 20.0, 30.0] {
            let slope = half_angle.to_radians().tan();
            let data = shaft(shape, sectors, &[0.0, 0.5, 1.0], 0.02);
            let data = moved(data, |[x, y, z]| [x * (1.0 + slope * z), y * (1.0 + slope * z), z]);
            let mesh = split(&moved(data, placed), &["seat"]);
            let case = format!("{shape:?}, {sectors} sectors, {half_angle} degrees");
            let fixed = ("rim", Support::fixed());
            let found = motions(check(&mesh, &model(&mesh, [fixed], &["seat"])), "peg", &case);
            assert_eq!(found.len(), 1, "{case}: {found:?}");
            assert!(dot(axis(&found[0]), placed_axis()).abs() > 0.999, "{case}: {found:?}");
        }
    }
}

/// A pad that covers one element of the circumference is flat, but the shaft beside it is not.
#[test]
fn a_shaft_turns_on_narrow_pads() {
    for shape in SHAPES {
        for sectors in [12, 24] {
            let heights = [0.0, 1.0, 2.0];
            let width = std::f64::consts::TAU / sectors as f64;
            let quarter = sectors / 3;
            // The hole consists of three pads, each on one sector.
            let data = round(shape, &[0.5, 1.0, 2.0], &heights, sectors);
            let sector = |x: Vector| (x[1].atan2(x[0]).rem_euclid(std::f64::consts::TAU) / width) as usize;
            let is_removed = |x: Vector| x[0].hypot(x[1]) > 1.03 && !sector(x).is_multiple_of(quarter);
            let data = validation::ties::without(&data, is_removed);
            let mut data = divide(data, ["peg", "pads"], "seat", |x| x[0].hypot(x[1]) > 1.03);
            add_outer_faces(&mut data, "outside", |x| x[0].hypot(x[1]) > 1.8);
            let mesh = split(&moved(data, placed), &["seat"]);
            let model = model(&mesh, [("outside", Support::fixed())], &["seat"]);
            let case = format!("{shape:?}, {sectors} sectors");
            let found = motions(check(&mesh, &model), "peg", &case);
            let has_turn = found.iter().any(|motion| {
                !matches!(motion, RigidMotion::Translation { .. })
                    && dot(axis(motion), placed_axis()).abs() > 0.99
            });
            assert!(has_turn, "{case}: {found:?}");
        }
    }
}

/// Flat faces hold exactly, also where they meet at a small angle, as long as each has faces away from the edge.
#[test]
fn flat_seats_hold() {
    let levels = [0.0, 1.0, 2.0, 3.0];
    for degree in DEGREES {
        for (name, is_block, is_held) in [
            ("corner of three", (|x: Vector| x.iter().all(|&x| x > 1.0)) as fn(Vector) -> bool, true),
            ("two", |x| x[0] > 1.0 && x[1] > 1.0, false),
        ] {
            let data = divide(grid(degree, [&levels; 3]), ["block", "insert"], "seat", is_block);
            let mesh = split(&moved(data, placed), &["seat"]);
            let found = check(&mesh, &model(&mesh, [("x0", Support::fixed())], &["seat"]));
            match found {
                Ok(()) => assert!(is_held, "{degree:?}, {name}"),
                Err(ElasticError::Free { motions, .. }) => {
                    assert!(!is_held && motions.len() == 1, "{degree:?}, {name}: {motions:?}");
                }
                Err(error) => panic!("{degree:?}, {name}: {error}"),
            }
        }
        // A groove whose flanks rise by this angle leaves the slide along it.
        for flank in [5.0_f64, 15.0, 30.0, 45.0] {
            let across: Vec<_> = (-4..=4).map(|i| f64::from(i) / 4.0).collect();
            let data = grid(degree, [&across, &[0.0, 0.25, 0.5, 0.75, 1.0], &[-1.0, 0.0, 1.0]]);
            let data = divide(data, ["upper", "lower"], "seat", |x| x[2] < 0.0);
            let slope = flank.to_radians().tan();
            let data = moved(data, |[x, y, z]| placed([x, y, z + slope * x.abs()]));
            let mesh = split(&data, &["seat"]);
            let found = check(&mesh, &model(&mesh, [("z0", Support::fixed())], &["seat"]));
            let Err(ElasticError::Free { motions, .. }) = found else {
                panic!("{degree:?}, {flank} degrees: {found:?}")
            };
            assert_eq!(motions.len(), 1, "{degree:?}, {flank} degrees: {motions:?}");
            assert!(matches!(motions[0], RigidMotion::Translation { .. }), "{motions:?}");
        }
    }
}

/// A joint with friction, or a key, holds the turn of a shaft.
#[test]
fn a_shaft_can_be_held() {
    for shape in SHAPES {
        let mut data = shaft(shape, 16, &[0.0, 1.0, 2.0, 3.0], 0.05);
        add_part(&mut data, "seat", "low", |x| x[2] < 1.0);
        add_part(&mut data, "seat", "high", |x| x[2] > 1.0);
        let mesh = split(&moved(data, placed), &["low", "high"]);
        let mut of = model(&mesh, [("rim", Support::fixed())], &["low", "high"]);
        of.joints.insert("low".into(), ElasticJoint { tangential: 1e9, ..SLIDES });
        check(&mesh, &of).expect("glued at one end");
    }
}

/// A bushing with a stop in a housing, and a shaft in the bushing: only the shaft is free, and the bushing may not be blamed.
#[test]
fn the_part_that_is_free_is_named() {
    for shape in SHAPES {
        let heights = [0.0, 0.7, 1.4, 2.1];
        let data = round(shape, &[0.5, 1.0, 1.5, 2.5], &heights, 24);
        let radius = |x: Vector| x[0].hypot(x[1]);
        let mut data = divide(data, ["inside", "housing"], "outer", |x| radius(x) > 1.54);
        let (region, nodes) = (&data.regions, &data.nodes);
        let inside = region.iter().position(|(name, _)| name == "inside").expect("divided");
        let centre = |element: usize| -> Vector {
            let of: Vec<usize> = match &data.elements {
                Elements::Tet4(all) => all[element].to_vec(),
                Elements::Tet10(all) => all[element][..4].to_vec(),
            };
            std::array::from_fn(|i| of.iter().map(|&n| nodes[n][i]).sum::<f64>() / 4.0)
        };
        let (bushing, shaft): (Vec<_>, Vec<_>) =
            data.regions[inside].1.iter().partition(|&&element| radius(centre(element)) > 1.03);
        data.regions.remove(inside);
        // The bushing comes first in the mesh.
        data.regions.insert(0, ("bushing".into(), bushing));
        data.regions.push(("shaft".into(), shaft));
        add_faces(&mut data, "inner", |x| (radius(x) - 1.0).abs() < 0.04);
        add_outer_faces(&mut data, "rim", |x| x[2] == 0.0 && radius(x) > 1.4);
        add_outer_faces(&mut data, "collar", |x| x[2] == 0.0 && radius(x) > 0.9 && radius(x) < 1.54);
        let mesh = split(&moved(moved(data, twisted(0.05)), placed), &["inner", "outer"]);
        // With a stop, the bushing turns in the housing, and the shaft in the bushing. Glued at its end, it holds still.
        let mut of = model(
            &mesh,
            [("rim", Support::fixed()), ("collar", along(&[placed_axis()]))],
            &["inner", "outer"],
        );
        let Err(ElasticError::CurvedSeat { .. }) = check(&mesh, &of) else { panic!("{shape:?}: both turn") };
        of.supports.insert("collar".into(), Support::fixed());
        let found = motions(check(&mesh, &of), "shaft", &format!("{shape:?}"));
        assert_eq!(found.len(), 2, "{shape:?}: {found:?}");
    }
}

#[test]
fn a_loose_shaft_in_a_free_body_is_separate() {
    let mesh = split(&moved(shaft(Shape::Linear, 16, &[0.0, 1.0, 2.0], 0.05), placed), &["seat"]);
    let mut model = model(&mesh, [], &["seat"]);
    model.densities = named([("peg", 7800.0), ("hole", 7800.0)]);
    let error = Elastostatics::unsupported(&mesh, &model, &SparseCholesky).expect_err("the peg turns");
    assert!(matches!(error, ElasticError::Separate { .. }), "{error}");
}

/// Every facet of a large sphere looks flat next to its neighbours.
#[test]
fn a_lens_turns_on_a_gently_curved_seat() {
    let radius = 1000.0;
    let across: Vec<_> = (-8..=8).map(|i| f64::from(i) / 8.0).collect();
    for degree in DEGREES {
        let data = grid(degree, [&across, &across, &[-0.5, 0.0, 0.5]]);
        let data = divide(data, ["lens", "cell"], "seat", |x| x[2] < 0.0);
        let sag = |[x, y, z]: Vector| {
            let [x, y] = [
                x + 0.03 * (3.0 * y).sin() * (1.0 - x * x),
                y + 0.03 * (2.0 * x + 1.0).sin() * (1.0 - y * y),
            ];
            [x, y, z + (x * x + y * y) / (radius + (radius * radius - x * x - y * y).sqrt())]
        };
        let mesh = split(&moved(moved(data, sag), placed), &["seat"]);
        let result = check(&mesh, &model(&mesh, [("z0", Support::fixed())], &["seat"]));
        // Quadratic facets are so close to the sphere that there is no doubt.
        let Err(ElasticError::CurvedSeat { motions, .. } | ElasticError::Free { motions, .. }) = result
        else {
            panic!("{degree:?}: accepted")
        };
        assert_eq!(motions.len(), 3, "{degree:?}: {motions:?}");
    }
}

/// A hexagonal key holds the turn, in any position and with a single element on each side.
#[test]
fn a_hexagon_does_not_turn() {
    for (shape, step) in
        [Shape::Linear, Shape::Straight].into_iter().flat_map(|s| (0..12).map(move |i| (s, i)))
    {
        let data = shaft(shape, 6, &[0.0, 1.0, 2.0], 0.0);
        let (sin, cos) = (0.37 * f64::from(step)).sin_cos();
        let data = moved(data, |[x, y, z]| placed([cos * x - sin * y, sin * x + cos * y, z]));
        let mesh = split(&data, &["seat"]);
        let found = check(&mesh, &model(&mesh, [("rim", Support::fixed())], &["seat"]));
        let Err(ElasticError::Free { motions, .. }) = found else { panic!("{shape:?}, {step}: {found:?}") };
        assert!(
            matches!(motions[..], [RigidMotion::Translation { .. }]),
            "{shape:?}, {step}: only the slide is free, {motions:?}"
        );
    }
}

/// Within one region, the side that a facet names first is arbitrary.
#[test]
fn a_shaft_of_the_same_region_as_its_hole() {
    for shape in SHAPES {
        let mut data = shaft(shape, 16, &[0.0, 1.0, 2.0], 0.05);
        let elements = data.regions.drain(..).flat_map(|(_, elements)| elements).collect();
        data.regions = vec![("steel".into(), elements)];
        // Half of the facets, in no order, have their normals the other way round.
        let (_, seat) = data.surfaces.iter_mut().find(|(name, _)| name == "seat").expect("divided");
        match seat {
            Triangles::Tri3(all) => all.iter_mut().step_by(2).for_each(|t| t.swap(1, 2)),
            Triangles::Tri6(all) => all.iter_mut().step_by(2).for_each(|t| {
                t.swap(1, 2);
                t.swap(3, 5);
            }),
        }
        let mesh = split(&moved(data, placed), &["seat"]);
        let result = check(&mesh, &model(&mesh, [("rim", Support::fixed())], &["seat"]));
        assert_eq!(motions(result, "steel", &format!("{shape:?}")).len(), 2, "{shape:?}");
    }
}

/// An oval end holds the turn of a shaft. A coarse round bearing at the other end cannot take this away.
#[test]
fn a_further_seat_does_not_loosen_a_part() {
    let heights = [0.0, 1.0, 2.0, 3.0];
    let data = round(Shape::Round, &[0.5, 1.0, 2.0], &heights, 16);
    let radius = |x: Vector| x[0].hypot(x[1]);
    let data = validation::ties::without(&data, |x| x[2] > 1.0 && x[2] < 2.0 && radius(x) > 1.03);
    let mut data = divide(data, ["peg", "hole"], "seat", |x| radius(x) > 1.03);
    add_outer_faces(&mut data, "outside", |x| radius(x) > 1.8);
    add_outer_faces(&mut data, "end", |x| x[2] == 0.0 && radius(x) < 1.03);
    add_part(&mut data, "seat", "oval", |x| x[2] < 1.0);
    add_part(&mut data, "seat", "round", |x| x[2] > 2.0);
    // Middle nodes at the round end go back to the chords, which makes it as angular as linear elements.
    if let Elements::Tet10(all) = &data.elements {
        for nodes in all {
            for (edge, [a, b]) in EDGES.into_iter().enumerate() {
                let [a, b] = [a, b].map(|corner| data.nodes[nodes[corner]]);
                if a[2].min(b[2]) >= 2.0 {
                    data.nodes[nodes[4 + edge]] = std::array::from_fn(|i| f64::midpoint(a[i], b[i]));
                }
            }
        }
    }
    let oval = |[x, y, z]: Vector| placed([x * (1.0 + 0.2 * (2.0 - z).clamp(0.0, 1.0)), y, z]);
    let mesh = split(&moved(data, oval), &["oval", "round"]);
    let supports = [("outside", Support::fixed()), ("end", along(&[placed_axis()]))];
    check(&mesh, &model(&mesh, supports, &["oval", "round"])).expect("held by the oval end");
}

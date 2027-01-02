//! Parts on curved seats without friction: what they can do follows from the shape of the seat alone, not from its mesh.

use std::collections::BTreeMap;

use rayon::prelude::*;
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
        // A groove whose flanks rise by this angle leaves the slide along it. If it is shallow, it looks like two chords of a round seat.
        for (flank, is_clear) in [(5.0_f64, false), (15.0, false), (30.0, true), (45.0, true)] {
            let across: Vec<_> = (-4..=4).map(|i| f64::from(i) / 4.0).collect();
            let data = grid(degree, [&across, &[0.0, 0.25, 0.5, 0.75, 1.0], &[-1.0, 0.0, 1.0]]);
            let data = divide(data, ["upper", "lower"], "seat", |x| x[2] < 0.0);
            let slope = flank.to_radians().tan();
            let data = moved(data, |[x, y, z]| placed([x, y, z + slope * x.abs()]));
            let mesh = split(&data, &["seat"]);
            match check(&mesh, &model(&mesh, [("z0", Support::fixed())], &["seat"])) {
                Err(ElasticError::Free { motions, .. }) => {
                    assert!(is_clear, "{degree:?}, {flank} degrees: {motions:?}");
                    assert!(matches!(motions[..], [RigidMotion::Translation { .. }]), "{motions:?}");
                }
                Err(ElasticError::CurvedSeat { .. }) => assert!(!is_clear, "{degree:?}, {flank} degrees"),
                other => panic!("{degree:?}, {flank} degrees: {other:?}"),
            }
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

/// Numbers between 0 and 1 that are the same in every run (xorshift).
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next()
    }

    fn up_to(&mut self, count: usize) -> usize {
        (count as f64 * self.next()) as usize
    }
}

/// An irregular shaft or ball on pads anywhere around it, with the number of its free motions. Nothing if the pads have no faces, or if they and the lands of the shaft are flat.
fn random_seat(random: &mut Random, shape: Shape, is_ball: bool) -> Option<(MeshData, usize)> {
    let (sectors, rows) = (10 + random.up_to(30), 1 + random.up_to(5));
    let width = std::f64::consts::TAU / sectors as f64;
    let low = if is_ball { random.between(-0.8, 0.2) } else { 0.0 };
    let most = if is_ball { 0.85 - low } else { f64::MAX };
    let height = (width * random.between(0.5, 2.0) * rows as f64).min(most) / rows as f64;
    let heights: Vec<_> = (0..=rows).map(|i| low + height * i as f64).collect();

    // Every pad covers some sectors and rows completely.
    let pads: Vec<[usize; 4]> = (0..=random.up_to(3))
        .map(|_| {
            let wide = 1 + random.up_to(sectors / 2);
            [random.up_to(sectors), wide, random.up_to(rows), 1 + random.up_to(rows)]
        })
        .collect();
    let (is_closed, has_lands) = (random.next() < 0.25, random.next() < 0.4);
    if !is_closed && has_lands && shape != Shape::Round && pads.iter().any(|pad| pad[1] == 1) {
        return None;
    }
    let sector = |x: Vector| (x[1].atan2(x[0]).rem_euclid(std::f64::consts::TAU) / width) as usize;
    let is_on_pad = |x: Vector| {
        let row = ((x[2] - low) / height) as usize;
        pads.iter().any(|&[first, wide, lowest, high]| {
            (sector(x) + sectors - first) % sectors < wide && (lowest..lowest + high).contains(&row)
        })
    };
    // The rings of elements are polygons: distance of a point from the axis along the middle of its sector.
    let stretch = (width / width.sin()).sqrt() * (0.5 * width).cos();
    let radius = |x: Vector| x[0].hypot(x[1]);
    let ring = |x: Vector| radius(x) * (x[1].atan2(x[0]).rem_euclid(width) - 0.5 * width).cos() / stretch;
    let data = round(shape, &[0.5, 1.0, 2.0], &heights, sectors);
    let innermost = if has_lands { 0.5 } else { 1.0 };
    let is_removed = |x: Vector| !is_closed && ring(x) > innermost && !is_on_pad(x);
    let mut data =
        divide(validation::ties::without(&data, is_removed), ["peg", "hole"], "seat", |x| ring(x) > 1.0);
    add_outer_faces(&mut data, "rim", |x| radius(x) > 1.7);
    data.surfaces.retain(|(name, _)| name == "seat" || name == "rim");

    // Corners move within the surface, and middle nodes follow.
    let amount = random.between(0.0, 0.45);
    let corners: std::collections::BTreeSet<usize> = match &data.elements {
        Elements::Tet4(all) => all.iter().flatten().copied().collect(),
        Elements::Tet10(all) => all.iter().flat_map(|nodes| &nodes[..4]).copied().collect(),
    };
    let places = data.nodes.clone();
    let on_ball = |[x, y, z]: Vector| {
        let factor = if is_ball { (1.0 - z * z).sqrt() } else { 1.0 };
        [factor * x, factor * y, z]
    };
    let mut cylinder = places.clone();
    for &node in &corners {
        let [x, y, z] = places[node];
        let angle = y.atan2(x) + amount * width * random.between(-0.5, 0.5);
        let is_inside = heights[1..rows].iter().any(|height| (z - height).abs() < 1e-9);
        let rise = if is_inside { amount * height * random.between(-0.5, 0.5) } else { 0.0 };
        cylinder[node] = [x.hypot(y) * angle.cos(), x.hypot(y) * angle.sin(), z + rise];
        data.nodes[node] = on_ball(cylinder[node]);
    }
    if let Elements::Tet10(all) = &data.elements {
        for nodes in all {
            for (edge, ends) in EDGES.into_iter().enumerate() {
                let [a, b] = ends.map(|corner| nodes[corner]);
                let between =
                    |of: &[Vector]| -> Vector { std::array::from_fn(|i| f64::midpoint(of[a][i], of[b][i])) };
                data.nodes[nodes[4 + edge]] = if shape == Shape::Round {
                    let [x, y, z] = between(&cylinder);
                    let same =
                        (radius(places[a]) - radius(places[b])).abs() < 1e-9 && radius(places[a]) > 0.0;
                    let factor = if same { radius(places[a]) / x.hypot(y) } else { 1.0 };
                    on_ball([factor * x, factor * y, z])
                } else {
                    between(&data.nodes)
                };
            }
        }
    }
    let has_seat = data.surfaces.iter().any(|(name, _)| name == "seat");
    has_seat.then_some((moved(data, placed), if is_ball { 3 } else { 2 }))
}

/// Whatever the mesh and the pads look like, a shaft turns and slides, and a ball turns about three axes. A few further motions may be in doubt.
#[test]
fn random_seats_hold_nothing_that_is_free() {
    let further = |case: u64| -> Option<bool> {
        let mut random = Random((case + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        random.next();
        let (shape, is_ball) = (SHAPES[(case % 3) as usize], case / 3 % 2 == 1);
        let (data, free) = random_seat(&mut random, shape, is_ball)?;
        // Strongly moved corners can turn an element inside out.
        let mesh = Mesh::new(data).ok()?.split(&["seat"]).expect("can be split");
        let result = check(&mesh, &model(&mesh, [("rim", Support::fixed())], &["seat"]));
        let Err(ElasticError::CurvedSeat { motions, .. } | ElasticError::Free { motions, .. }) = result
        else {
            panic!("case {case}, {shape:?}, ball: {is_ball}: {result:?}")
        };
        assert!(motions.len() >= free, "case {case}, {shape:?}, ball: {is_ball}: {motions:?}");
        Some(motions.len() > free)
    };
    let found: Vec<_> = (0..1500).into_par_iter().filter_map(further).collect();
    assert!(found.len() > 1200, "only {} seats", found.len());
    let in_doubt = found.iter().filter(|&&is_further| is_further).count();
    assert!(in_doubt < found.len() / 3, "{in_doubt} of {} with further motions", found.len());
}

/// Elements of a round shaft that are divided without moving the new nodes to the circle form flat faces, which are still chords.
#[test]
fn a_shaft_turns_if_its_chords_are_divided() {
    for shape in [Shape::Linear, Shape::Straight] {
        for (sectors, pieces) in [(12, 2), (12, 4), (24, 3)] {
            let heights: Vec<_> = (0..=3 * pieces).map(|i| i as f64 / pieces as f64).collect();
            let mut data = shaft(shape, sectors * pieces, &heights, 0.0);
            let width = std::f64::consts::TAU / sectors as f64;
            let on_chord = |[x, y, z]: Vector| {
                let (radius, angle) = (x.hypot(y), y.atan2(x).rem_euclid(std::f64::consts::TAU));
                if radius == 0.0 {
                    return [x, y, z];
                }
                let first = ((angle + 1e-9) / width).floor();
                let share = (angle - first * width) / width;
                let ends = [first, first + 1.0].map(|i| (i * width).sin_cos());
                let [(s, c), (t, d)] = ends;
                [radius * (c + share * (d - c)), radius * (s + share * (t - s)), z]
            };
            let corners: std::collections::BTreeSet<usize> = match &data.elements {
                Elements::Tet4(all) => all.iter().flatten().copied().collect(),
                Elements::Tet10(all) => all.iter().flat_map(|nodes| &nodes[..4]).copied().collect(),
            };
            corners.into_iter().for_each(|node| data.nodes[node] = on_chord(data.nodes[node]));
            if let Elements::Tet10(all) = &data.elements {
                for (nodes, (edge, ends)) in
                    all.iter().flat_map(|nodes| EDGES.into_iter().enumerate().map(move |edge| (nodes, edge)))
                {
                    let [a, b] = ends.map(|corner| data.nodes[nodes[corner]]);
                    data.nodes[nodes[4 + edge]] = std::array::from_fn(|i| f64::midpoint(a[i], b[i]));
                }
            }
            let mesh = split(&moved(data, placed), &["seat"]);
            let supports = [("rim", Support::fixed()), ("end", along(&[placed_axis()]))];
            let case = format!("{shape:?}, {sectors} chords in {pieces} pieces");
            let found = motions(check(&mesh, &model(&mesh, supports, &["seat"])), "peg", &case);
            assert_eq!(found.len(), 1, "{case}: {found:?}");
        }
    }
}

/// A ring with a single row of elements around a ball looks like a cone.
#[test]
fn a_ball_turns_in_a_narrow_ring() {
    for (sectors, low, high) in
        [(12, 0.2, 0.5), (24, 0.2, 0.5), (24, 0.6, 0.8), (48, 0.2, 0.4), (48, 0.0, 0.3)]
    {
        for (shape, rows) in SHAPES.into_iter().flat_map(|shape| [(shape, 1), (shape, 2)]) {
            let heights: Vec<_> =
                (0..=rows).map(|i| low + (high - low) * f64::from(i) / f64::from(rows)).collect();
            let data = shaft(shape, sectors, &heights, 0.0);
            let on_ball = |[x, y, z]: Vector| {
                let factor = (1.0 - z * z).sqrt();
                placed([factor * x, factor * y, z])
            };
            let mesh = split(&moved(data, on_ball), &["seat"]);
            let case = format!("{shape:?}, {sectors} sectors, {rows} rows from {low} to {high}");
            let result = check(&mesh, &model(&mesh, [("rim", Support::fixed())], &["seat"]));
            let Err(ElasticError::CurvedSeat { motions, .. }) = result else { panic!("{case}: accepted") };
            assert!(motions.len() >= 3, "{case}: {motions:?}");
        }
    }
}

/// Gives every ring of a cylinder a region of its own, `p0` inside, with the surface `seats` between them.
fn rings(radii: &[f64], heights: &[f64], sectors: usize) -> MeshData {
    let mut data = cylinder(Degree::Linear, radii, heights, sectors);
    let width = std::f64::consts::TAU / sectors as f64;
    let stretch = (width / width.sin()).sqrt();
    let radius = |x: Vector| x[0].hypot(x[1]) / stretch;
    let Elements::Tet4(all) = &data.elements else { panic!("linear elements") };
    let mut elements = vec![Vec::new(); radii.len()];
    for (index, nodes) in all.iter().enumerate() {
        let outer = nodes.iter().map(|&node| radius(data.nodes[node])).fold(0.0, f64::max);
        let ring = radii.iter().position(|r| outer < r + 1e-6).expect("inside");
        elements[ring].push(index);
    }
    data.regions = elements.into_iter().enumerate().map(|(i, all)| (format!("p{i}"), all)).collect();
    data.surfaces.clear();
    let (last, inner) = radii.split_last().expect("rings");
    for (i, r) in inner.iter().enumerate() {
        add_faces(&mut data, &format!("s{i}"), |x| (radius(x) - r).abs() < 0.02 * r / sectors as f64);
    }
    add_outer_faces(&mut data, "outside", |x| radius(x) > 0.98 * last);
    data
}

/// Oval cones hold each other, from the outermost one that is fixed to the innermost. So many parts cannot be judged at once.
#[test]
fn parts_hold_each_other_in_turn() {
    let radii: Vec<_> = (0..=25).map(|i| 1.0 + 0.1 * f64::from(i)).collect();
    let data = rings(&radii, &[0.0, 0.5, 1.0], 48);
    let data = moved(data, |[x, y, z]| placed([x * (1.0 + 0.3 * z), 0.6 * y * (1.0 + 0.3 * z), z]));
    let names: Vec<_> = (0..25).map(|i| format!("s{i}")).collect();
    let mesh = split(&data, &names.iter().map(String::as_str).collect::<Vec<_>>());
    let mut of = model(&mesh, [("outside", Support::fixed())], &[]);
    of.joints = names.iter().map(|name| (name.clone(), SLIDES)).collect();
    check(&mesh, &of).expect("every ring is held by the next");
    // Without the support, all move together, and nothing blames the seats.
    of.supports.clear();
    of.supports.insert("outside".into(), along(&[placed_axis()]));
    let result = check(&mesh, &of);
    assert!(matches!(result, Err(ElasticError::Free { .. })), "{result:?}");
}

/// A plate without a support is free, whatever sits in it.
#[test]
fn a_free_part_is_not_blamed_on_a_seat_in_it() {
    let mut data = rings(&[1.0, 2.0], &[0.0, 1.0, 2.0], 24);
    add_outer_faces(&mut data, "under", |x| x[2] == 0.0 && x[0].hypot(x[1]) > 0.97);
    let mesh = split(&moved(data, placed), &["s0"]);
    let result = check(&mesh, &model(&mesh, [("under", along(&[placed_axis()]))], &["s0"]));
    let Err(ElasticError::Free { regions, motions, .. }) = result else { panic!("{result:?}") };
    // The shaft comes first. It moves with the plate, turns with it or alone, and slides.
    assert_eq!((regions, motions.len()), (vec!["p0".to_owned()], 4));
}

/// Number of free motions that the check finds, certain or in doubt.
fn found(result: Result<(), ElasticError>) -> usize {
    match result {
        Ok(()) => 0,
        Err(ElasticError::CurvedSeat { motions, .. } | ElasticError::Free { motions, .. }) => motions.len(),
        Err(error) => panic!("{error}"),
    }
}

/// A nut on a helical face keeps the screw motion. In a regular mesh, quadratic facets agree at all nodes and are wrong in between.
#[test]
fn a_nut_turns_on_its_screw() {
    for (degree, rows) in DEGREES.into_iter().flat_map(|degree| [1, 2, 4].map(|rows| (degree, rows))) {
        for (per_turn, pitch) in [(12, 0.1), (24, 0.4), (32, 0.1)] {
            let angles: Vec<_> = (0..=per_turn / 2)
                .map(|i| std::f64::consts::TAU * f64::from(i) / f64::from(per_turn))
                .collect();
            let radii: Vec<_> = (0..=rows).map(|i| 0.7 + 0.3 * f64::from(i) / f64::from(rows)).collect();
            let data = grid(degree, [&radii, &angles, &[-0.2, 0.0, 0.2]]);
            let data = divide(data, ["nut", "screw"], "seat", |x| x[2] < 0.0);
            let rise = pitch / std::f64::consts::TAU;
            let data = moved(data, |[r, a, z]| placed([r * a.cos(), r * a.sin(), z + rise * a]));
            let mesh = split(&data, &["seat"]);
            let motions = found(check(&mesh, &model(&mesh, [("z0", Support::fixed())], &["seat"])));
            assert!(motions >= 1, "{degree:?}, {per_turn} per turn, {rows} rows, pitch {pitch}");
        }
    }
}

/// A journal of radius 1 ends in a fillet that touches nothing, and then in a shoulder that sits flat on the bearing.
/// The mesh of the fillet must not make the shoulder hold the turn.
#[test]
fn a_shoulder_beside_a_fillet_does_not_hold_the_turn() {
    for (degree, sectors) in DEGREES.into_iter().flat_map(|degree| [16_u32, 48].map(|n| (degree, n))) {
        let width = std::f64::consts::TAU / f64::from(sectors);
        let stretch = (width / width.sin()).sqrt();
        // Radius of the ring through a point, on the chords too.
        let ring = |x: Vector| {
            let off = (x[1].atan2(x[0]).rem_euclid(width) - 0.5 * width).cos() / (0.5 * width).cos();
            x[0].hypot(x[1]) * off / stretch
        };
        let (radii, heights) = ([0.5, 1.0, 1.15, 1.3, 1.9, 2.5], [0.0, 1.0, 2.0, 2.15, 2.3, 3.3]);
        for has_journal in [true, false] {
            let data = cylinder(degree, &radii, &heights, sectors as usize);
            let data = validation::ties::without(&data, |x| {
                x[2] < 2.3 && ring(x) > 1.0 && ring(x) < 1.3 && (x[2] > 2.0 || !has_journal)
            });
            let mut data = divide(data, ["shaft", "bearing"], "seat", |x| ring(x) > 1.0 && x[2] < 2.3);
            add_outer_faces(&mut data, "rim", |x| x[2] == 0.0 && ring(x) > 0.9);
            data.surfaces.retain(|(name, _)| name == "seat" || name == "rim");
            // The steps of the fillet lie on an arc around the radius 1.3 and the height 2.
            let data = moved(data, |x| {
                let near = |a: f64, b: f64| (a - b).abs() < 1e-6;
                let r = x[0].hypot(x[1]) / stretch;
                let angle = match () {
                    () if near(r, 1.0) && near(x[2], 2.15) => 22.5_f64,
                    () if near(r, 1.0) && near(x[2], 2.3) => 45.0,
                    () if near(r, 1.15) && near(x[2], 2.3) => 67.5,
                    () => return x,
                };
                let (sin, cos) = angle.to_radians().sin_cos();
                let grown = (1.3 - 0.3 * cos) / r;
                [grown * x[0], grown * x[1], 2.0 + 0.3 * sin]
            });
            let mut data = data;
            if let Elements::Tet10(elements) = &data.elements {
                for nodes in elements {
                    for (edge, ends) in EDGES.into_iter().enumerate() {
                        let [a, b] = ends.map(|end| data.nodes[nodes[end]]);
                        data.nodes[nodes[4 + edge]] = std::array::from_fn(|k| f64::midpoint(a[k], b[k]));
                    }
                }
            }
            let tip = data.nodes.iter().position(|x| x[0].hypot(x[1]) < 1e-9 && x[2] == 3.3);
            let mut data = moved(data, placed);
            data.node_sets = vec![("tip".into(), vec![tip.expect("on the axis")])];
            let mesh = split(&data, &["seat"]);
            let case = format!("{degree:?}, {sectors} sectors, journal {has_journal}");
            let motions = found(check(&mesh, &model(&mesh, [("rim", Support::fixed())], &["seat"])));
            assert_eq!(motions, if has_journal { 1 } else { 3 }, "{case}");
            // Held across the axis at one node, only the turn is left.
            let origin = placed([0.0; 3]);
            let across = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].map(|x| {
                let end = placed(x);
                let axis: Vector = std::array::from_fn(|k| end[k] - origin[k]);
                axis.map(|a| a / length(axis))
            });
            let supports = [("rim", Support::fixed()), ("tip", along(&across))];
            assert_eq!(found(check(&mesh, &model(&mesh, supports, &["seat"]))), 1, "{case}, tip held");
        }
    }
}

/// Cones, threads and curved bodies of revolution in regular quadratic meshes, where all facets have the same error and agree at their nodes.
/// The middle nodes lie in the middle of the parameters or next to the middle of the chord, as mesh programs place them.
#[test]
fn regular_quadratic_meshes_leave_the_motion_along_the_surface_free() {
    // Pitch, rise over the radius, bend of the profile, and width of the seat.
    let profiles = [
        (0.4, 0.0, 0.0, 0.3),
        (0.3, 0.577, 0.0, 0.3),
        (0.0, 2.75, 0.0, 0.2),
        (0.0, 1.0, 0.0, 0.5),
        (0.0, 0.577, 0.0, 0.5),
        (0.0, 0.5, 1.0, 0.4),
    ];
    let cases: Vec<_> = (0..profiles.len() * 2 * 3 * 2 * 2).collect();
    cases.into_par_iter().for_each(|case| {
        let (pitch, rise, bend, width) = profiles[case / 24];
        let (is_near, shear) = (case / 12 % 2 == 1, [-0.5, 0.0, 0.5][case / 4 % 3]);
        let (per_turn, rows) = ([24_u32, 48][case / 2 % 2], [2_u32, 4][case % 2]);
        let step = std::f64::consts::TAU / f64::from(per_turn);
        let point = |[r, a, z]: Vector| -> Vector {
            let t = r - 0.6;
            let height = rise * t + 0.5 * bend * t * t + pitch * a / std::f64::consts::TAU;
            [r * a.cos(), r * a.sin(), z + height]
        };
        let angles: Vec<_> = (0..=per_turn / 2).map(|i| f64::from(i) * step).collect();
        let radii: Vec<_> = (0..=rows).map(|i| 0.6 + width * f64::from(i) / f64::from(rows)).collect();
        let data = grid(Degree::Quadratic, [&radii, &angles, &[-0.1, 0.0, 0.1]]);
        let data = divide(data, ["nut", "screw"], "seat", |x| x[2] < 0.0);
        let row = width / f64::from(rows);
        let mut data = moved(data, |[r, a, z]| [r, a + shear * step * (r - 0.6) / row, z]);
        let parameters = data.nodes.clone();
        data.nodes.iter_mut().for_each(|x| *x = point(*x));
        let Elements::Tet10(elements) = &data.elements else { panic!("quadratic elements") };
        for nodes in elements.iter().filter(|_| is_near) {
            for (edge, ends) in EDGES.into_iter().enumerate() {
                let [a, b] = ends.map(|end| nodes[end]);
                let middle = nodes[4 + edge];
                if parameters[a][2] != parameters[b][2] {
                    continue;
                }
                let goal: Vector = std::array::from_fn(|k| f64::midpoint(data.nodes[a][k], data.nodes[b][k]));
                // Newton's method for the nearest point, with derivatives by central differences.
                let mut at = parameters[middle];
                for _ in 0..6 {
                    let [dr, da] = [0, 1].map(|i| -> Vector {
                        let side = |distance: f64| {
                            let mut at = at;
                            at[i] += distance;
                            point(at)
                        };
                        let (after, before) = (side(1e-6), side(-1e-6));
                        std::array::from_fn(|k| (after[k] - before[k]) / 2e-6)
                    });
                    let here = point(at);
                    let gap: Vector = std::array::from_fn(|k| goal[k] - here[k]);
                    let (rr, ra, aa) = (dot(dr, dr), dot(dr, da), dot(da, da));
                    let determinant = rr * aa - ra * ra;
                    at[0] += (aa * dot(gap, dr) - ra * dot(gap, da)) / determinant;
                    at[1] += (rr * dot(gap, da) - ra * dot(gap, dr)) / determinant;
                }
                data.nodes[middle] = point(at);
            }
        }
        let mesh = split(&moved(data, placed), &["seat"]);
        let motions = found(check(&mesh, &model(&mesh, [("z0", Support::fixed())], &["seat"])));
        let (pitch, rise, bend, _) = profiles[case / 24];
        let shown = format!("pitch {pitch}, rise {rise}, bend {bend}, near {is_near}, shear {shear}");
        let case = format!("{shown}, {per_turn} per turn, {rows} rows");
        // The narrow steep cone and a coarse bowl leave tilts in doubt too.
        if rise < 2.0 && (bend == 0.0 || per_turn == 48) {
            assert_eq!(motions, 1, "{case}");
        } else {
            assert!(motions >= 1, "{case}");
        }
    });
}

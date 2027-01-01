//! Motions that supports leave free. The expected motions follow from the statics of a rigid body.

use std::collections::BTreeMap;

use thermo_fem::elastic::{
    ElasticError, ElasticLoads, ElasticModel, Elastostatics, RigidMotion, Support, VectorValue,
};
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::Elasticity;
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::Value;
use validation::meshes::{Degree, block, divide, grid};

type Vector = [f64; 3];

const SIZE: Vector = [0.1, 0.08, 0.06];
const X: Vector = [1.0, 0.0, 0.0];
const Y: Vector = [0.0, 1.0, 0.0];
const Z: Vector = [0.0, 0.0, 1.0];
const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];

fn named<'a, T>(pairs: impl IntoIterator<Item = (&'a str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

fn along(directions: &[Vector]) -> Support {
    Support::along(directions).expect("independent directions")
}

fn cross(a: Vector, b: Vector) -> Vector {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: Vector, b: Vector) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn unit(v: Vector) -> Vector {
    v.map(|c| c / dot(v, v).sqrt())
}

/// Adds the node closest to `at` as a node set.
fn add_point(data: &mut MeshData, name: &str, at: Vector) {
    let distance = |x: &Vector| (0..3).map(|d| (x[d] - at[d]).powi(2)).sum::<f64>();
    let closest =
        (0..data.nodes.len()).min_by(|&a, &b| distance(&data.nodes[a]).total_cmp(&distance(&data.nodes[b])));
    let closest = closest.expect("a node");
    assert!(distance(&data.nodes[closest]) < 1e-20, "no node at {at:?}");
    data.node_sets.push((name.into(), vec![closest]));
}

/// The block with a node set for each corner, called `c` and a 0 or 1 for each axis.
fn block_with_corners(degree: Degree, cells: [usize; 3], distortion: f64) -> MeshData {
    let mut data = block(degree, SIZE, cells, distortion);
    for corner in 0..8 {
        let end: [usize; 3] = std::array::from_fn(|d| corner >> d & 1);
        let at = std::array::from_fn(|d| SIZE[d] * end[d] as f64);
        add_point(&mut data, &format!("c{}{}{}", end[0], end[1], end[2]), at);
    }
    data
}

fn check(mesh: &Mesh, supports: BTreeMap<String, Support>) -> Result<(), ElasticError> {
    let elasticity = Elasticity::isotropic(70e9, 0.33).expect("valid");
    let elasticities =
        mesh.regions().iter().map(|region| (region.name().to_owned(), elasticity.clone())).collect();
    let model = ElasticModel { elasticities, supports, ..Default::default() };
    Elastostatics::new(mesh, &model, &SparseCholesky).map(|_| ())
}

#[track_caller]
fn free_motions(result: Result<(), ElasticError>, case: &str) -> Vec<RigidMotion> {
    match result {
        Err(ElasticError::Free { motions, .. }) => motions,
        other => panic!("{case}: {other:?}"),
    }
}

#[track_caller]
fn assert_parallel(found: Vector, expected: Vector, case: &str) {
    assert!((dot(found, found) - 1.0).abs() < 1e-12, "{case}: {found:?} is no unit vector");
    let sine = dot(cross(found, unit(expected)), cross(found, unit(expected))).sqrt();
    assert!(sine < 1e-9, "{case}: {found:?} instead of {expected:?}");
}

/// Whether `through` lies on the axis through `point`.
#[track_caller]
fn assert_on_axis(through: Vector, point: Vector, axis: Vector, case: &str) {
    let from: Vector = std::array::from_fn(|d| through[d] - point[d]);
    let off = cross(from, unit(axis));
    assert!(dot(off, off).sqrt() < 1e-9 * SIZE[0], "{case}: the axis passes {through:?}, not {point:?}");
}

#[track_caller]
fn assert_translation(motion: &RigidMotion, expected: Vector, case: &str) {
    match motion {
        RigidMotion::Translation { direction } => assert_parallel(*direction, expected, case),
        other => panic!("{case}: {other:?}"),
    }
}

#[track_caller]
fn assert_rotation(motion: &RigidMotion, expected: Vector, point: Option<Vector>, case: &str) {
    match motion {
        RigidMotion::Rotation { axis, through } => {
            assert_parallel(*axis, expected, case);
            if let Some(point) = point {
                assert_on_axis(*through, point, expected, case);
            }
        }
        other => panic!("{case}: {other:?}"),
    }
}

fn blocks() -> impl Iterator<Item = (String, Mesh)> {
    DEGREES.into_iter().flat_map(|degree| {
        [([2, 2, 2], 0.0), ([3, 2, 4], 0.15)].into_iter().map(move |(cells, distortion)| {
            let mesh = Mesh::new(block_with_corners(degree, cells, distortion)).expect("valid mesh");
            (format!("{degree:?}, {cells:?}"), mesh)
        })
    })
}

#[test]
fn missing_supports_are_reported_as_free_motions() {
    for (case, mesh) in blocks() {
        let free = free_motions(check(&mesh, BTreeMap::new()), &case);
        assert_eq!(free.len(), 6, "{case}: {free:?}");
        for axis in [X, Y, Z] {
            let parallel = |v: &Vector| dot(*v, axis).abs() > 1.0 - 1e-12;
            let is_translation =
                |m: &&RigidMotion| matches!(m, RigidMotion::Translation { direction } if parallel(direction));
            let is_rotation =
                |m: &&RigidMotion| matches!(m, RigidMotion::Rotation { axis, .. } if parallel(axis));
            assert_eq!(free.iter().filter(is_translation).count(), 1, "{case}: {free:?}");
            assert_eq!(free.iter().filter(is_rotation).count(), 1, "{case}: {free:?}");
        }

        // One point held: rotations about it.
        let free = free_motions(check(&mesh, named([("c110", Support::fixed())])), &case);
        assert_eq!(free.len(), 3, "{case}: {free:?}");
        for motion in &free {
            let RigidMotion::Rotation { axis, through } = motion else { panic!("{case}: {motion:?}") };
            assert_on_axis(*through, [SIZE[0], SIZE[1], 0.0], *axis, &case);
        }

        // Two points held: a hinge.
        for (second, end) in
            [("c100", [SIZE[0], 0.0, 0.0]), ("c111", SIZE), ("c011", [0.0, SIZE[1], SIZE[2]])]
        {
            let supports = named([("c000", Support::fixed()), (second, Support::fixed())]);
            let free = free_motions(check(&mesh, supports), &case);
            assert_eq!(free.len(), 1, "{case}: {free:?}");
            assert_rotation(&free[0], end, Some([0.0; 3]), &format!("{case}, hinge to {second}"));
        }

        // A guide in the corner of two faces, and a flat table.
        let free = free_motions(check(&mesh, named([("y0", along(&[Y])), ("z0", along(&[Z]))])), &case);
        assert_eq!(free.len(), 1, "{case}: {free:?}");
        assert_translation(&free[0], X, &case);
        let free = free_motions(check(&mesh, named([("z0", along(&[Z]))])), &case);
        assert_eq!(free.len(), 3, "{case}: {free:?}");
        let rotations: Vec<_> = free.iter().filter(|m| matches!(m, RigidMotion::Rotation { .. })).collect();
        assert_eq!(rotations.len(), 1, "{case}: {free:?}");
        assert_rotation(rotations[0], Z, None, &case);

        // Three directions at one point, two at a second and one at a third hold a body, and each of them is needed.
        let parts = [("c000", X), ("c000", Y), ("c000", Z), ("c100", Y), ("c100", Z), ("c010", Z)];
        let with = |kept: &dyn Fn(usize) -> bool| {
            let mut directions: BTreeMap<&str, Vec<Vector>> = BTreeMap::new();
            for (i, (name, direction)) in parts.into_iter().enumerate() {
                if kept(i) {
                    directions.entry(name).or_default().push(direction);
                }
            }
            directions.into_iter().map(|(name, all)| (name.to_owned(), along(&all))).collect()
        };
        assert_eq!(check(&mesh, with(&|_| true)), Ok(()), "{case}");
        // The motion that the other five leave. Without z at the second point, the line from the first to the third one is a hinge.
        let origin = Some([0.0; 3]);
        for (missing, axis, point) in [(0, X, None), (3, Z, origin), (4, Y, origin), (5, X, origin)] {
            let free = free_motions(check(&mesh, with(&|i| i != missing)), &case);
            assert_eq!(free.len(), 1, "{case}, without {missing}: {free:?}");
            let case = format!("{case}, without {missing}");
            if missing == 0 {
                assert_translation(&free[0], axis, &case)
            } else {
                assert_rotation(&free[0], axis, point, &case)
            }
        }
        // Without y at the first point, the second one still holds y, and the body turns about a vertical axis through it and along x through the first:
        // the point (0.1, 0) moves along x only, and (0, 0) along y only, so the axis passes (0, 0) + s y = (0.1, 0) + r x, at y = 0 and x = 0.1.
        let free = free_motions(check(&mesh, with(&|i| i != 1)), &case);
        assert_eq!(free.len(), 1);
        // The first point is held along x: the axis lies on y = 0. The second is held along y: it lies on x = 0.1.
        assert_rotation(
            &free[0],
            Z,
            Some([SIZE[0], 0.0, 0.0]),
            &format!("{case}, without y at the first point"),
        );
    }
}

/// A guide whose two planes are not exactly at right angles to a global plane. The free direction is at right angles to both: y and (t, 0, 1) leave
/// (1, 0, -t). Pivots of a factorization do not show this for t between about 1e-6 and 1e-2.
#[test]
fn a_tilted_guide_is_free() {
    for (case, mesh) in blocks() {
        for tilt in [1e-7, 1e-6, 3e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 0.1, 1.0] {
            let case = format!("{case}, tilt {tilt:e}");
            let supports = named([("y0", along(&[Y])), ("z0", along(&[[tilt, 0.0, 1.0]]))]);
            let free = free_motions(check(&mesh, supports), &case);
            assert_eq!(free.len(), 1, "{case}: {free:?}");
            assert_translation(&free[0], [1.0, 0.0, -tilt], &case);
        }
    }
}

/// Four corners that can only move along helices about one axis. A rotation by φ about the axis `a` through `p` with the lead `s` per turn moves the point x by
/// `φ (a × (x - p) + s a / 2π)`.
#[test]
fn a_helical_guide_leaves_a_screw() {
    const LEAD: f64 = 0.02;
    let axis = unit([1.0, 2.0, 2.0]);
    let point = [0.05, 0.03, 0.02];
    for (case, mesh) in blocks() {
        let corners = [("c000", [0, 0, 0]), ("c110", [1, 1, 0]), ("c101", [1, 0, 1]), ("c011", [0, 1, 1])];
        let supports = named(corners.map(|(name, end)| {
            let from: Vector = std::array::from_fn(|d| SIZE[d] * f64::from(end[d]) - point[d]);
            let turning = cross(axis, from);
            let motion = unit(std::array::from_fn(|d| turning[d] + LEAD / std::f64::consts::TAU * axis[d]));
            let first = unit(cross(motion, if motion[0].abs() < 0.6 { X } else { Y }));
            (name, along(&[first, cross(motion, first)]))
        }));
        let free = free_motions(check(&mesh, supports), &case);
        assert_eq!(free.len(), 1, "{case}: {free:?}");
        match &free[0] {
            RigidMotion::Screw { axis: found, through, lead } => {
                assert_parallel(*found, axis, &case);
                assert_on_axis(*through, point, axis, &case);
                assert!((lead - LEAD).abs() < 1e-9 * LEAD, "{case}: lead {lead} m");
            }
            other => panic!("{case}: {other:?}"),
        }
    }
}

/// Elements whose centroid `keep` accepts, in the region `left` or `right` of x = 0.05 m, and the surface `x0`.
fn only(mut data: MeshData, keep: impl Fn(Vector) -> bool) -> MeshData {
    let centroid = |nodes: &[usize]| -> Vector {
        std::array::from_fn(|d| nodes[..4].iter().map(|&n| data.nodes[n][d]).sum::<f64>() / 4.0)
    };
    let kept: Vec<usize> =
        (0..data.elements.len()).filter(|&e| keep(centroid(data.elements.nodes(e)))).collect();
    let (left, right): (Vec<_>, Vec<_>) =
        (0..kept.len()).partition(|&i| centroid(data.elements.nodes(kept[i]))[0] < 0.05);
    let mut new = vec![usize::MAX; data.nodes.len()];
    let mut used: Vec<_> = kept.iter().flat_map(|&e| data.elements.nodes(e).to_vec()).collect();
    used.sort_unstable();
    used.dedup();
    used.iter().enumerate().for_each(|(i, &n)| new[n] = i);
    data.nodes = used.iter().map(|&n| data.nodes[n]).collect();
    data.node_tags = used.iter().map(|&n| data.node_tags[n]).collect();
    data.element_tags = kept.iter().map(|&e| data.element_tags[e]).collect();
    data.elements = match &data.elements {
        Elements::Tet4(all) => Elements::Tet4(kept.iter().map(|&e| all[e].map(|n| new[n])).collect()),
        Elements::Tet10(all) => Elements::Tet10(kept.iter().map(|&e| all[e].map(|n| new[n])).collect()),
    };
    data.regions = [("left", left), ("right", right)].map(|(name, all)| (name.to_owned(), all)).into();
    data.surfaces.retain(|(name, _)| name == "x0");
    for (_, triangles) in &mut data.surfaces {
        let is_used = |t: &[usize]| t.iter().all(|&n| new[n] != usize::MAX);
        match triangles {
            Triangles::Tri3(all) => {
                all.retain(|t| is_used(t));
                all.iter_mut().for_each(|t| *t = t.map(|n| new[n]));
            }
            Triangles::Tri6(all) => {
                all.retain(|t| is_used(t));
                all.iter_mut().for_each(|t| *t = t.map(|n| new[n]));
            }
        }
    }
    data.node_sets.clear();
    data
}

/// Two parts that share only an edge, or nothing. The left one is fixed.
#[test]
fn parts_that_share_no_face_are_checked_separately() {
    for degree in DEGREES {
        let whole = || block(degree, SIZE, [4, 2, 2], 0.0);
        // Two quarters of the block that touch along the line x = 0.05 m, z = 0.03 m.
        let hinged = only(whole(), |c| (c[0] < 0.05) == (c[2] < 0.03));
        let separate = only(whole(), |c| c[0] < 0.025 || c[0] > 0.075);
        for (data, count) in [(&hinged, 1), (&separate, 6)] {
            let case = format!("{degree:?}, {count} motions");
            let mut data = data.clone();
            let hinge = [0.05, 0.0, 0.03];
            add_point(&mut data, "tip", if count == 1 { SIZE } else { [SIZE[0], 0.0, 0.0] });
            let mesh = Mesh::new(data).expect("valid mesh");
            let result = check(&mesh, named([("x0", Support::fixed())]));
            match &result {
                Err(ElasticError::Free { regions, centre, motions }) => {
                    assert_eq!(regions, &["right"], "{case}");
                    assert!(centre[0] > 0.05, "{case}: {centre:?}");
                    assert_eq!(motions.len(), count, "{case}: {motions:?}");
                    if count == 1 {
                        assert_rotation(&motions[0], Y, Some(hinge), &case);
                    }
                }
                other => panic!("{case}: {other:?}"),
            }
            // Nothing is held: the first part has all six motions.
            assert_eq!(free_motions(check(&mesh, BTreeMap::new()), &case).len(), 6, "{case}");
            // One direction at the tip stops the hinge.
            let result = check(&mesh, named([("x0", Support::fixed()), ("tip", along(&[Z]))]));
            if count == 1 {
                assert_eq!(result, Ok(()), "{case}");
            } else {
                assert_eq!(free_motions(result, &case).len(), 5, "{case}");
            }
        }
    }
}

/// The message names the part and the motion.
#[test]
fn free_motions_are_described() {
    let mesh = Mesh::new(block(Degree::Linear, SIZE, [2, 2, 2], 0.0)).expect("valid mesh");
    let message = |supports| check(&mesh, supports).expect_err("free").to_string();
    assert_eq!(
        message(named([("y0", along(&[Y])), ("z0", along(&[Z]))])),
        "the supports leave the part of `body` with its centre at (0.050000, 0.040000, 0.030000) m free to move: translation along x"
    );
    let edge = message(named([("x0", along(&[X, Y]))]));
    assert!(edge.ends_with("free to move: translation along z"), "{edge}");
}

/// The stiffness does not matter: a hinge through a stiff body with a soft layer, for which the factorization can end with a small positive pivot.
#[test]
fn free_motions_do_not_depend_on_the_material() {
    for (young, poisson, cells) in [(1e6, 0.49, 6), (1e4, 0.49, 6), (3e9, 0.499999, 3)] {
        for degree in DEGREES {
            let planes = [0, 1, 2]
                .map(|d| (0..=cells).map(|i| SIZE[d] * f64::from(i) / f64::from(cells)).collect::<Vec<_>>());
            let mut data = grid(degree, [&planes[0], &planes[1], &planes[2]]);
            add_point(&mut data, "a", [0.0; 3]);
            add_point(&mut data, "b", [SIZE[0], 0.0, 0.0]);
            let in_layer = |x: Vector| x[2] > SIZE[2] / 3.0 && x[2] < 2.0 * SIZE[2] / 3.0;
            let mesh = Mesh::new(divide(data, ["stiff", "soft"], "joint", in_layer)).expect("valid mesh");
            let model = ElasticModel {
                elasticities: named([
                    ("stiff", Elasticity::isotropic(200e9, 0.3).expect("valid")),
                    ("soft", Elasticity::isotropic(young, poisson).expect("valid")),
                ]),
                supports: named([("a", Support::fixed()), ("b", Support::fixed())]),
                ..Default::default()
            };
            let result = Elastostatics::new(&mesh, &model, &SparseCholesky).map(|_| ());
            let case = format!("{degree:?}, {young:e} Pa");
            let free = free_motions(result, &case);
            assert_eq!(free.len(), 1, "{case}: {free:?}");
            assert_rotation(&free[0], X, Some([0.0; 3]), &case);
        }
    }
}

/// The lower face of a block under pressure, divided at x = 0.05 into two supports whose directions differ by a small angle. Nodes on their common edge
/// would be held along x as well, which neither support asks for, by opposite forces that grow as the inverse of the angle.
#[test]
fn almost_equal_directions_are_an_error() {
    let mut data = block(Degree::Quadratic, SIZE, [4, 3, 2], 0.0);
    validation::meshes::add_part(&mut data, "z0", "left", |c| c[0] < 0.05);
    validation::meshes::add_part(&mut data, "z0", "right", |c| c[0] > 0.05);
    let mesh = Mesh::new(data).expect("valid mesh");
    let model = |names: [(&str, Vector); 2]| ElasticModel {
        elasticities: named([("body", Elasticity::isotropic(70e9, 0.33).expect("valid"))]),
        supports: named(
            [("x0", along(&[X])), ("y0", along(&[Y]))]
                .into_iter()
                .chain(names.map(|(n, d)| (n, along(&[d])))),
        ),
        ..Default::default()
    };
    let pressed = ElasticLoads { pressures: named([("z1", Value::Uniform(1e6))]), ..Default::default() };
    for angle in [1e-7, 9e-6, 1.1e-5, 1e-4, 9e-4, 2e-3, 1e-2] {
        for [first, second] in [[Z, [angle, 0.0, 1.0]], [[angle, 0.0, 1.0], Z]] {
            let model = model([("left", first), ("right", second)]);
            let problem = Elastostatics::new(&mesh, &model, &SparseCholesky);
            if (1e-5..1e-3).contains(&angle) {
                match problem.err() {
                    Some(ElasticError::NearlyParallel { first, second, at }) => {
                        assert_eq!([first.as_str(), second.as_str()], ["left", "right"]);
                        assert_eq!([at[0], at[2]], [0.05, 0.0]);
                    }
                    other => panic!("{angle:e}: {other:?}"),
                }
                continue;
            }
            let found = problem.expect("valid model").solve(&pressed).expect("valid loads");
            // 1 MPa on 0.1 x 0.08 m².
            let held = found.forces.supports["left"][2] + found.forces.supports["right"][2];
            assert!((held - 8e3).abs() < 1e-3, "{angle:e}: {held} N");
            if angle < 1e-5 {
                let larger =
                    found.forces.supports["left"][2].abs().max(found.forces.supports["right"][2].abs());
                assert!(larger < 8e3, "{angle:e}: {larger} N");
            }
        }
    }
}

/// Only the components along the directions of supports matter, also for the size of a difference that counts as rounding.
#[test]
fn displacements_along_free_directions_do_not_hide_a_conflict() {
    let mut data = block(Degree::Linear, SIZE, [2, 2, 2], 0.0);
    validation::meshes::add_part(&mut data, "z0", "left", |c| c[0] < 0.05);
    validation::meshes::add_part(&mut data, "z0", "right", |c| c[0] > 0.05);
    let mesh = Mesh::new(data).expect("valid mesh");
    let model = ElasticModel {
        elasticities: named([("body", Elasticity::isotropic(70e9, 0.33).expect("valid"))]),
        supports: named([
            ("x0", along(&[X])),
            ("y0", along(&[Y])),
            ("left", along(&[Z])),
            ("right", along(&[Z])),
        ]),
        ..Default::default()
    };
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    for sideways in [0.0, 20.0] {
        let displacements = named([
            ("left", VectorValue::Uniform([sideways, 0.0, 1e-8])),
            ("right", VectorValue::Uniform([0.0, 0.0, 2e-8])),
        ]);
        let result = problem.solve(&ElasticLoads { displacements, ..Default::default() });
        assert!(matches!(result, Err(ElasticError::Conflict { .. })), "{sideways}: {result:?}");
    }
}

/// Thousands of nodes held in the same two oblique directions leave the translation at right angles to both, and one direction leaves two
/// translations and the rotation about it. Rounding errors of a sum over all nodes would hide this.
#[test]
fn many_held_nodes_do_not_hide_a_free_motion() {
    let mesh = Mesh::new(block(Degree::Linear, [0.1, 0.08, 0.01], [80, 80, 1], 0.0)).expect("valid mesh");
    let mut random = 1_u64;
    let mut number = || {
        random = random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (random >> 33) as f64 / f64::from(1_u32 << 30) - 1.0
    };
    for _ in 0..20 {
        let [a, b]: [Vector; 2] = std::array::from_fn(|_| unit(std::array::from_fn(|_| number())));
        let case = format!("{a:?}, {b:?}");
        let free = free_motions(check(&mesh, named([("z0", along(&[a, b]))])), &case);
        assert_eq!(free.len(), 1, "{case}: {free:?}");
        assert_translation(&free[0], cross(a, b), &case);
        let free = free_motions(check(&mesh, named([("z0", along(&[a]))])), &case);
        let translations = free.iter().filter(|m| matches!(m, RigidMotion::Translation { .. })).count();
        assert_eq!((translations, free.len()), (2, 3), "{case}: {free:?}");
        assert_rotation(&free[2], a, None, &case);
    }
}

/// A point of a block of 1 m is fixed, and a second one beside it is held across the line between them. This always leaves the rotation about the line. If the points are
/// 2 µm apart, they do not prevent the other rotations either, because a play of 2 nm there would let the far side move by 1 mm. What counts is the size of the whole block, not of the part with supports.
#[test]
fn points_close_together_do_not_hold_a_large_part() {
    for (distance, expected) in [(0.2, 1), (2e-6, 3)] {
        let along_x = [0.0, 0.5 - distance / 2.0, 0.5 + distance / 2.0, 1.0];
        let across = [0.0, 0.5, 1.0];
        let mut data = grid(Degree::Linear, [&along_x, &across, &across]);
        add_point(&mut data, "fixed", [along_x[1], 0.5, 0.5]);
        add_point(&mut data, "guided", [along_x[2], 0.5, 0.5]);
        let mesh = Mesh::new(data).expect("valid mesh");
        let supports = named([("fixed", along(&[X, Y, Z])), ("guided", along(&[Y, Z]))]);
        let case = format!("{distance:e} m");
        let free = free_motions(check(&mesh, supports), &case);
        assert_eq!(free.len(), expected, "{case}: {free:?}");
        assert!(free.iter().all(|motion| matches!(motion, RigidMotion::Rotation { .. })), "{case}: {free:?}");
    }
}

/// Two supports without a common node, one along z and the other at the angle t to it, hold a guided block along x only by this angle. Whether that
/// counts must not depend on the mesh.
#[test]
fn the_smallest_angle_does_not_depend_on_the_mesh() {
    for cells in [[10, 2, 1], [20, 16, 1], [60, 50, 1]] {
        let mut data = block(Degree::Linear, [0.1, 0.08, 0.03], cells, 0.0);
        let on = |from: f64, to: f64| -> Vec<usize> {
            let inside = |x: &Vector| x[2] == 0.0 && x[0] >= from && x[0] <= to;
            (0..data.nodes.len()).filter(|&n| inside(&data.nodes[n])).collect()
        };
        let sets = [("left".to_owned(), on(0.0, 0.041)), ("right".to_owned(), on(0.059, 0.1))];
        data.node_sets.extend(sets);
        let mesh = Mesh::new(data).expect("valid mesh");
        for (angle, is_free) in [(1e-7, true), (1e-6, true), (5e-6, true), (5e-5, false), (1e-3, false)] {
            let case = format!("{cells:?}, {angle:e}");
            let supports =
                named([("y0", along(&[Y])), ("left", along(&[Z])), ("right", along(&[[angle, 0.0, 1.0]]))]);
            let result = check(&mesh, supports);
            if is_free {
                let free = free_motions(result, &case);
                assert_eq!(free.len(), 1, "{case}: {free:?}");
                match free[0] {
                    RigidMotion::Translation { direction } => {
                        assert!(direction[0] > 1.0 - 1e-9, "{case}: {free:?}")
                    }
                    _ => panic!("{case}: {free:?}"),
                }
            } else {
                assert!(!matches!(result, Err(ElasticError::Free { .. })), "{case}: {result:?}");
            }
        }
    }
}

/// Supports along z, along almost the same direction, and along x hold the plane y = 0, whatever their names are. The direction in the middle is off
/// this plane by rounding only. Its small angle to z must not turn that into a direction held.
#[test]
fn names_of_supports_do_not_matter() {
    let mut data = block(Degree::Linear, SIZE, [3, 3, 3], 0.0);
    for name in ["a", "b", "c"] {
        add_point(&mut data, name, [0.0; 3]);
    }
    add_point(&mut data, "second", [SIZE[0], 0.0, 0.0]);
    add_point(&mut data, "third", [0.0, SIZE[1], 0.0]);
    let mesh = Mesh::new(data).expect("valid mesh");
    for almost in [[2e-3, 3e-6, 1.0], [1.2e-3, 1e-6, 1.0], [1e-2, 1e-6, 1.0], [2e-2, 5e-7, 1.0]] {
        for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            let case = format!("{almost:?}, {order:?}");
            let directions = order.map(|i| [Z, almost, X][i]);
            assert_eq!(Support::along(&directions), Err(ElasticError::Directions), "{case}");
            let mut supports = named(["a", "b", "c"].into_iter().zip(directions.map(|d| along(&[d]))));
            supports.insert("second".into(), along(&[Y, Z]));
            supports.insert("third".into(), along(&[Z]));
            // Nothing holds y at the origin, so the block turns about the vertical line where y = 0 is held along x and x = 0.1 along y.
            let free = free_motions(check(&mesh, supports), &case);
            assert_eq!(free.len(), 1, "{case}: {free:?}");
            match free[0] {
                RigidMotion::Rotation { axis, .. } => assert!(axis[2] > 1.0 - 1e-9, "{case}: {free:?}"),
                _ => panic!("{case}: {free:?}"),
            }
        }
    }
}

/// The same displacement for all supports of a node is never a conflict, also if it has no component along any of them except by rounding.
#[test]
fn a_common_displacement_is_no_conflict() {
    let mut data = block(Degree::Linear, SIZE, [2, 2, 2], 0.0);
    for name in ["a", "b", "c"] {
        add_point(&mut data, name, [0.0; 3]);
    }
    let mesh = Mesh::new(data).expect("valid mesh");
    for turn in 1..1000 {
        // Three directions in a plane, two of them 1.01e-3 rad apart, and a displacement normal to it.
        let normal = unit([(f64::from(turn)).sin(), (1.7 * f64::from(turn)).cos(), 0.3]);
        let first = unit(cross(normal, [0.2, 0.5, 1.0]));
        let second = cross(normal, first);
        let at = |angle: f64| -> Vector {
            std::array::from_fn(|d| angle.cos() * first[d] + angle.sin() * second[d])
        };
        let model = ElasticModel {
            elasticities: named([("body", Elasticity::isotropic(70e9, 0.33).expect("valid"))]),
            supports: named([
                ("a", along(&[at(0.0)])),
                ("b", along(&[at(1.01e-3)])),
                ("c", along(&[at(1.5)])),
                ("x1", Support::fixed()),
            ]),
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let shift = VectorValue::Uniform(normal.map(|n| 1e-3 * n));
        let displacements = named(["a", "b", "c"].map(|name| (name, shift)));
        let result = problem.solve(&ElasticLoads { displacements, ..Default::default() });
        assert!(result.is_ok(), "{turn}: {result:?}");
    }
}

/// Cubes of 1 mm along a diagonal, each joined to the next by an edge parallel to y.
fn staircase(steps: usize) -> MeshData {
    let size = 1e-3 * steps as f64;
    let data = block(Degree::Linear, [size, 1e-3, size], [steps, 1, steps], 0.0);
    only(data, |c| (c[0] / 1e-3).floor() == (c[2] / 1e-3).floor())
}

#[test]
fn chains_of_hinged_parts_are_checked() {
    const STEPS: usize = 60;
    let data = staircase(STEPS);
    let sides = |x: &Vector| x[1] == 0.0;
    let mut held = data.clone();
    held.node_sets.push(("side".into(), (0..data.nodes.len()).filter(|&n| sides(&data.nodes[n])).collect()));
    let mesh = Mesh::new(held).expect("valid mesh");
    // The first cube is fixed, and the others can turn about the edges between them.
    let supports = named([("x0", Support::fixed()), ("side", along(&[Y]))]);
    let free = free_motions(check(&mesh, supports), "chain");
    assert_eq!(free.len(), 1, "{free:?}");
    assert_rotation(&free[0], Y, Some([1e-3, 0.0, 1e-3]), "chain");
    // All corners held.
    assert_eq!(check(&mesh, named([("side", Support::fixed())])).err().map(|e| e.to_string()), None);
}

/// Octants of a block that differ in two axes share an edge that ends at the centre. Three of them, each joined to both others, cannot move: after the turns about the first
/// and the second edge, the third one would have to cancel them, but the three axes are independent. Opposite octants share only the centre.
#[test]
fn octants_hang_together_at_edges_and_at_the_centre() {
    for degree in DEGREES {
        let centre = [0.05, 0.04, 0.03];
        let octants = |chosen: &[[bool; 3]]| {
            let octant = |c: Vector| -> [bool; 3] { std::array::from_fn(|d| c[d] > centre[d]) };
            Mesh::new(only(block(degree, SIZE, [2, 2, 2], 0.0), |c| chosen.contains(&octant(c))))
                .expect("valid mesh")
        };
        let fixed = || named([("x0", Support::fixed())]);
        let first = [false; 3];
        let three = octants(&[first, [true, true, false], [true, false, true]]);
        assert_eq!(check(&three, fixed()), Ok(()), "{degree:?}");
        let free = free_motions(check(&octants(&[first, [true; 3]]), fixed()), "opposite");
        assert_eq!(free.len(), 3, "{degree:?}: {free:?}");
        for (motion, axis) in free.iter().zip([X, Y, Z]) {
            assert_rotation(motion, axis, Some(centre), &format!("{degree:?}"));
        }
    }
}

/// The same three octants as one body, with the six supports of a statically determinate body divided between them, so that none is held on its own.
/// Without the last support, the body turns about the line through the other two points. Very small and very large bodies give the same result.
#[test]
fn octants_hold_each_other() {
    for scale in [1e-5, 1.0, 1e4] {
        for degree in DEGREES {
            let case = format!("{degree:?}, scale {scale:e}");
            let chosen = [[false; 3], [true, true, false], [true, false, true]];
            let octant = |c: Vector| -> [bool; 3] { std::array::from_fn(|d| c[d] > [0.05, 0.04, 0.03][d]) };
            let mut data = only(block(degree, SIZE, [2, 2, 2], 0.0), |c| chosen.contains(&octant(c)));
            add_point(&mut data, "first", [0.0; 3]);
            add_point(&mut data, "second", [SIZE[0], SIZE[1], 0.0]);
            add_point(&mut data, "third", [SIZE[0], 0.0, SIZE[2]]);
            data.surfaces.clear();
            data.nodes.iter_mut().flatten().for_each(|x| *x *= scale);
            let mesh = Mesh::new(data).expect("valid mesh");
            let mut supports =
                named([("first", Support::fixed()), ("second", along(&[X, Z])), ("third", along(&[Z]))]);
            assert_eq!(check(&mesh, supports.clone()), Ok(()), "{case}");
            supports.remove("third");
            let free = free_motions(check(&mesh, supports), &case);
            assert_eq!(free.len(), 1, "{case}: {free:?}");
            match free[0] {
                RigidMotion::Rotation { axis, through } => {
                    let line = [SIZE[0], SIZE[1], 0.0];
                    assert_parallel(axis, line, &case);
                    assert_on_axis(through.map(|x| x / scale), [0.0; 3], line, &case);
                }
                _ => panic!("{case}: {free:?}"),
            }
        }
    }
}

/// Bridges and blocks in a row, each joined to the next by three edges that are not parallel, which hold it. Only the first part is supported, so each part is
/// held by the one before. Without one of the three directions at the start, the whole row moves.
#[test]
fn parts_hold_each_other_in_a_row() {
    const PARTS: usize = 12;
    const CELL: f64 = 0.01;
    for degree in DEGREES {
        let mut data = block(degree, [CELL * PARTS as f64, 3.0 * CELL, 2.0 * CELL], [PARTS, 3, 2], 0.0);
        data.surfaces.clear();
        let mut data = only(data, |c| {
            let [x, y, z] = c.map(|c| (c / CELL).floor() as usize);
            if x % 2 == 0 { y != 1 || z == 1 } else { y == 1 && z == 0 }
        });
        let start = (0..data.nodes.len()).filter(|&n| data.nodes[n][0] == 0.0).collect();
        data.node_sets.push(("start".into(), start));
        let mesh = Mesh::new(data).expect("valid mesh");
        assert_eq!(check(&mesh, named([("start", Support::fixed())])), Ok(()), "{degree:?}");
        let free = free_motions(check(&mesh, named([("start", along(&[X, Y]))])), "row");
        assert_eq!(free.len(), 1, "{degree:?}: {free:?}");
        assert_translation(&free[0], Z, "row");
    }
}

/// A plate whose lower face is held along y and z at thousands of nodes needs just one more support along x, at the first node or at the last one.
#[test]
fn one_of_many_constraints_can_decide() {
    let size = [0.1, 0.08, 0.01];
    for decisive in [[0.0; 3], size] {
        let mut data = block(Degree::Linear, size, [80, 80, 1], 0.0);
        add_point(&mut data, "point", decisive);
        let mesh = Mesh::new(data).expect("valid mesh");
        let plane = || along(&[Y, Z]);
        let result = check(&mesh, named([("z0", plane()), ("point", along(&[X]))]));
        assert_eq!(result, Ok(()), "{decisive:?}");
        let free = free_motions(check(&mesh, named([("z0", plane())])), "without the point");
        assert_eq!(free.len(), 1, "{free:?}");
        assert_translation(&free[0], X, "without the point");
    }
}

/// A checkerboard of 800 cubes that touch at edges. Cubes that are held on their own need no common check, others do, which has a limit.
#[test]
fn very_many_dependent_parts_are_an_error() {
    let mut data = block(Degree::Linear, [0.08, 2e-3, 0.08], [40, 1, 40], 0.0);
    data.surfaces.clear();
    data = only(data, |c| ((c[0] / 2e-3).floor() + (c[2] / 2e-3).floor()) % 2.0 == 0.0);
    data.node_sets
        .push(("side".into(), (0..data.nodes.len()).filter(|&n| data.nodes[n][1] == 0.0).collect()));
    let mesh = Mesh::new(data).expect("valid mesh");
    assert_eq!(check(&mesh, named([("side", Support::fixed())])), Ok(()));
    let result = check(&mesh, named([("side", along(&[Y]))]));
    assert_eq!(result, Err(ElasticError::DependentParts { count: 800, limit: 500 }));
}

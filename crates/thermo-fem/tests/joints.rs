//! Joints that give way: energy of a single face by hand, combinations with other surfaces at which the mesh is split, and invalid input.

use std::collections::BTreeMap;

use thermo_fem::elastic::{
    Displacement, ElasticError, ElasticJoint, ElasticLoads, ElasticModel, Elastostatics, Formulation,
    RigidMotion, Support, VectorValue,
};
use thermo_fem::linsolve::{ConjugateGradients, LinearSolver, Multigrid, SparseCholesky};
use thermo_fem::material::Elasticity;
use thermo_fem::mesh::{Elements, Mesh, MeshData, TiedSurfaces, Triangles};

type Vector = [f64; 3];

const SOFT: ElasticJoint = ElasticJoint { normal: 4e9, tangential: 1e9 };

fn named<T>(pairs: impl IntoIterator<Item = (&'static str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

/// Cells of a grid along x, y and z, each a region and made of six tetrahedra. Neighbours share faces. `skip` leaves cells out.
/// Every face between cells is in the surface `x1`, `x2`, …, `y1`, … of its plane, and the outer ones in `x0`, … and `xn`, ….
struct Grid {
    cells: [usize; 3],
    skip: Vec<[usize; 3]>,
}

fn grid(cells: [usize; 3]) -> Grid {
    Grid { cells, skip: Vec::new() }
}

impl Grid {
    /// Cells of 10 mm. `region` names the region of a cell.
    fn data(&self, region: impl Fn([usize; 3]) -> &'static str) -> MeshData {
        let [nx, ny, nz] = self.cells;
        let index = |[i, j, k]: [usize; 3]| i + (nx + 1) * (j + (ny + 1) * k);
        let (mut elements, mut regions) = (Vec::new(), BTreeMap::<_, Vec<usize>>::new());
        let mut surfaces = BTreeMap::<String, BTreeMap<[usize; 3], [usize; 3]>>::new();
        let all = (0..nx * ny * nz).map(|c| [c % nx, c / nx % ny, c / nx / ny]);
        for cell in all.filter(|cell| !self.skip.contains(cell)) {
            // The paths along the edges from the lowest to the highest corner: neighbours divide their common face in the same way.
            for (path, is_even) in [
                ([0, 1, 2], true),
                ([1, 2, 0], true),
                ([2, 0, 1], true),
                ([0, 2, 1], false),
                ([2, 1, 0], false),
                ([1, 0, 2], false),
            ] {
                let mut corner = cell;
                let mut nodes = [index(corner); 4];
                let mut places = [corner; 4];
                for (step, axis) in path.into_iter().enumerate() {
                    corner[axis] += 1;
                    (nodes[step + 1], places[step + 1]) = (index(corner), corner);
                }
                if !is_even {
                    nodes.swap(2, 3);
                    places.swap(2, 3);
                }
                regions.entry(region(cell)).or_default().push(elements.len());
                elements.push(nodes);
                for face in [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]] {
                    for axis in 0..3 {
                        let at = places[face[0]][axis];
                        if face.iter().all(|&n| places[n][axis] == at) {
                            let letter = ["x", "y", "z"][axis];
                            let plane = if at == self.cells[axis] { "n".into() } else { at.to_string() };
                            let triangle = face.map(|n| nodes[n]);
                            let mut key = triangle;
                            key.sort_unstable();
                            let surface = surfaces.entry(format!("{letter}{plane}")).or_default();
                            surface.entry(key).or_insert(triangle);
                        }
                    }
                }
            }
        }
        // Without the nodes of cells that are left out.
        let mut used: Vec<_> = elements.iter().flatten().copied().collect();
        used.sort_unstable();
        used.dedup();
        let new = |node: usize| used.partition_point(|&other| other < node);
        let place = |node: usize| {
            [node % (nx + 1), node / (nx + 1) % (ny + 1), node / (nx + 1) / (ny + 1)].map(|i| 0.01 * i as f64)
        };
        let count = elements.len() as u64;
        MeshData {
            nodes: used.iter().map(|&node| place(node)).collect(),
            node_tags: used.iter().map(|&node| node as u64 + 1).collect(),
            elements: Elements::Tet4(elements.iter().map(|nodes| nodes.map(new)).collect()),
            element_tags: (1..=count).collect(),
            regions: regions.into_iter().map(|(name, elements)| (name.to_owned(), elements)).collect(),
            surfaces: surfaces
                .into_iter()
                .map(|(name, all)| (name, Triangles::Tri3(all.into_values().map(|t| t.map(new)).collect())))
                .collect(),
            node_sets: Vec::new(),
        }
    }
}

fn model(
    regions: &[&'static str],
    supports: impl IntoIterator<Item = (&'static str, Support)>,
    joints: impl IntoIterator<Item = (&'static str, ElasticJoint)>,
) -> ElasticModel {
    let elasticity = || Elasticity::isotropic(70e9, 0.3).expect("possible");
    ElasticModel {
        elasticities: regions.iter().map(|&name| (name.to_owned(), elasticity())).collect(),
        supports: named(supports),
        joints: named(joints),
        ..Default::default()
    }
}

fn along<const N: usize>(directions: [Vector; N]) -> Support {
    Support::along(&directions).expect("independent")
}

fn pull(name: &'static str, traction: Vector) -> ElasticLoads<'static> {
    ElasticLoads { tractions: named([(name, VectorValue::Uniform(traction))]), ..Default::default() }
}

fn solve(mesh: &Mesh, model: &ElasticModel, loads: &ElasticLoads<'_>) -> Displacement {
    let problem = Elastostatics::new(mesh, model, &SparseCholesky).expect("valid");
    problem.solve(loads).expect("solvable")
}

fn refused(mesh: &Mesh, model: &ElasticModel) -> ElasticError {
    Elastostatics::new(mesh, model, &SparseCholesky).expect_err("invalid")
}

fn assert_near(found: Vector, expected: Vector, limit: f64, case: &str) {
    let error = found.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(error <= limit, "{case}: {found:?} instead of {expected:?}");
}

fn split(data: MeshData, surfaces: &[&str]) -> Mesh {
    Mesh::new(data).expect("valid").split(surfaces).expect("inside the body")
}

/// Left and right half of a bar along x with a joint in the middle.
fn bar() -> Mesh {
    split(grid([2, 1, 1]).data(|[i, ..]| ["left", "right"][i]), &["x1"])
}

const PARTS: [&str; 2] = ["left", "right"];

/// Moves the halves as blocks. The force of the joint is then `K` times the displacement and its area.
#[test]
fn force_between_rigid_halves() {
    let mesh = bar();
    let model = model(&PARTS, [("x0", Support::fixed()), ("xn", Support::fixed())], [("x1", SOFT)]);
    // So soft that the halves hardly deform: 1e-3 N/m³ against 70e9 Pa over 10 mm.
    let joint = ElasticJoint { normal: 4e-3, tangential: 1e-3 };
    let model = ElasticModel { joints: named([("x1", joint)]), ..model };
    let moved = [1e-4, 2e-4, -3e-4];
    let loads =
        ElasticLoads { displacements: named([("xn", VectorValue::Uniform(moved))]), ..Default::default() };
    let found = solve(&mesh, &model, &loads);
    let force = [4e-3 * 1e-4 * moved[0], 1e-3 * 1e-4 * moved[1], 1e-3 * 1e-4 * moved[2]];
    // Each half pulls the other one along. The surface belongs to the element that the mesh lists first, which is on the left.
    assert_near(found.forces.joints["x1"], force, 1e-9 * 4e-11, "force on the left half");
    let (tags, at) = (mesh.node_tags(), |node: usize| mesh.nodes()[node][0]);
    for (node, u) in found.values.iter().enumerate() {
        let is_copy = tags[..node].contains(&tags[node]);
        let expected = if at(node) > 0.015 || is_copy { moved } else { [0.0; 3] };
        assert_near(*u, expected, 1e-15, &format!("node {node} at x = {} m", at(node)));
    }
}

/// Two joints and a bonded surface meet along a line. The bonded surface must move as if the mesh had been split at the joints only.
#[test]
fn bonded_surfaces_do_not_open() {
    let cell = |[i, j, _]: [usize; 3]| [["a", "b"], ["c", "d"]][i][j];
    let mut data = grid([2, 2, 2]).data(cell);
    // The plane x = 10 mm is a joint for y < 10 mm and bonded above, and the plane y = 10 mm is a joint.
    let (name, Triangles::Tri3(faces)) =
        data.surfaces.remove(data.surfaces.iter().position(|(name, _)| name == "x1").expect("a plane"))
    else {
        unreachable!("linear elements")
    };
    assert_eq!(name, "x1");
    let is_low = |face: &[usize; 3]| face.iter().all(|&node| data.nodes[node][1] < 0.0101);
    let (low, high): (Vec<_>, Vec<_>) = faces.into_iter().partition(is_low);
    data.surfaces.extend([("low".into(), Triangles::Tri3(low)), ("high".into(), Triangles::Tri3(high))]);

    let supports = [("x0", Support::fixed())];
    let joints = [("low", SOFT), ("y1", ElasticJoint { normal: 1e10, tangential: 3e9 })];
    let model = model(&["a", "b", "c", "d"], supports, joints);
    let whole = Mesh::new(data).expect("valid");
    let only_joints = whole.split(&["low", "y1"]).expect("inside");
    let all = whole.split(&["low", "high", "y1"]).expect("inside");
    assert!(all.nodes().len() > only_joints.nodes().len());
    let loads = pull("xn", [1e6, -2e6, 3e6]);
    let expected = solve(&only_joints, &model, &loads);
    let found = solve(&all, &model, &loads);
    let largest = assert_same([&all, &only_joints], [&found, &expected]);
    for (name, force) in &expected.forces.joints {
        assert_near(found.forces.joints[name], *force, 1e-8 * 1e3, name);
    }
    // The joints matter: they move by more than a tenth of the largest displacement.
    let bonded = solve(&all, &ElasticModel { joints: BTreeMap::new(), ..model }, &loads);
    let change = bonded.values.iter().flatten().zip(found.values.iter().flatten());
    assert!(change.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) > 0.1 * largest);
}

/// Compares displacements on two meshes with the same elements but different nodes, and returns the largest one.
fn assert_same(meshes: [&Mesh; 2], found: [&Displacement; 2]) -> f64 {
    let largest = found[1].values.iter().flatten().fold(0.0, |max: f64, v| max.max(v.abs()));
    for element in 0..meshes[0].elements().len() {
        let [first, second] = meshes.map(|mesh| mesh.elements().nodes(element));
        for (a, b) in first.iter().zip(second) {
            let case = format!("element {element}");
            assert_near(found[0].values[*a], found[1].values[*b], 1e-10 * largest, &case);
        }
    }
    largest
}

/// Two parts hang together only at an edge, and a bonded surface at which the mesh is split ends there, so that the mesh gives them nodes of their own. They must stay together, because the joint is elsewhere.
#[test]
fn parts_stay_together_at_an_edge_away_from_the_joint() {
    let cells = [[0, 0, 0], [0, 0, 1], [1, 1, 0], [2, 1, 0]];
    let all = (0..12).map(|c| [c % 3, c / 3 % 2, c / 6]);
    let skip = all.filter(|cell| !cells.contains(cell)).collect();
    let region = |[i, _, k]: [usize; 3]| [["low", "high"][k], "middle", "end"][i];
    let mut data = Grid { cells: [3, 2, 2], skip }.data(region);
    divide(&mut data, "z1", ["contact", "free"], 0, 0.01);
    let whole = Mesh::new(data).expect("valid");
    let expected_mesh = whole.split(&["x2"]).expect("inside");
    let mesh = whole.split(&["contact", "x2"]).expect("inside");
    // Four nodes of the contact, and one more for the part that touches it at the edge.
    assert_eq!(mesh.nodes().len() - expected_mesh.nodes().len(), 5);
    // The edge is a hinge, so the parts behind it need a support of their own.
    let supports = [("x0", Support::fixed()), ("yn", along([[0.0, 1.0, 0.0]]))];
    let wanted = model(&["low", "high", "middle", "end"], supports, [("x2", SOFT)]);
    let loads = pull("xn", [1e6, 0.0, 2e5]);
    let (found, expected) = (solve(&mesh, &wanted, &loads), solve(&expected_mesh, &wanted, &loads));
    assert_same([&mesh, &expected_mesh], [&found, &expected]);
}

/// The two faces of a joint meet at 45 degrees. Both parts move as blocks, so that each face gives `K` times the displacement and its area, with its own normal also at the nodes of the fold.
#[test]
fn a_folded_joint_has_the_normal_of_each_face() {
    for is_quadratic in [false, true] {
        let mut data = grid([2, 2, 1]).data(|[i, j, _]| PARTS[i * j]);
        // The faces of the last cell towards its neighbours.
        divide(&mut data, "x1", ["inside_x", "upright"], 1, 0.01);
        divide(&mut data, "y1", ["inside_y", "slanted"], 0, 0.01);
        let (mut fold, mut others) = (Vec::new(), Vec::new());
        for (name, triangles) in data.surfaces {
            match triangles {
                Triangles::Tri3(faces) if ["upright", "slanted"].contains(&name.as_str()) => {
                    fold.extend(faces);
                }
                triangles => others.push((name, triangles)),
            }
        }
        data.surfaces = others;
        data.surfaces.push(("fold".into(), Triangles::Tri3(fold)));
        for (whole, parts, axis) in [("xn", ["left_x", "right_x"], 1), ("yn", ["left_y", "right_y"], 0)] {
            divide(&mut data, whole, parts, axis, 0.01);
        }
        if is_quadratic {
            quadratic(&mut data);
        }
        // Planes of constant y become slanted by 45 degrees, and those of constant x stay.
        data.nodes.iter_mut().for_each(|x| x[1] += x[0]);
        let mesh = split(data, &["fold"]);
        // So soft that the parts hardly deform.
        let (normal, tangential) = (4e-3, 1e-3);
        let held = ["x0", "y0", "left_x", "left_y", "right_x", "right_y"];
        let joints = [("fold", ElasticJoint { normal, tangential })];
        let model = model(&PARTS, held.map(|name| (name, Support::fixed())), joints);
        let moved = [1e-4, 2e-4, -3e-4];
        let loads = ElasticLoads {
            displacements: named(["right_x", "right_y"].map(|name| (name, VectorValue::Uniform(moved)))),
            ..Default::default()
        };
        let found = solve(&mesh, &model, &loads);
        let half = 0.5_f64.sqrt();
        let mut expected = [0.0; 3];
        for (area, n) in [(1e-4, [1.0, 0.0, 0.0]), (1e-4 / half, [-half, half, 0.0])] {
            let across: f64 = moved.iter().zip(n).map(|(u, n)| u * n).sum();
            for i in 0..3 {
                expected[i] += area * (tangential * moved[i] + (normal - tangential) * across * n[i]);
            }
        }
        assert_near(found.forces.joints["fold"], expected, 1e-9 * 1e-10, &format!("{is_quadratic}"));
    }
}

/// What a joint transmits is the whole load of a bar, along and across the axis.
#[test]
fn a_joint_transmits_the_load() {
    let mesh = bar();
    for tangential in [1e9, 0.0] {
        let guides = along([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let supports = [("x0", Support::fixed()), ("xn", guides)];
        let model = model(&PARTS, supports, [("x1", ElasticJoint { tangential, ..SOFT })]);
        let found = solve(&mesh, &model, &pull("xn", [1e6, 0.0, 0.0]));
        assert!((found.forces.joints["x1"][0] - 100.0).abs() < 1e-7, "{:?}", found.forces.joints);
        assert!(found.forces.imbalance().iter().all(|f| f.abs() < 1e-7));
    }
}

/// With 3993 unknowns, too many for multigrid to solve all of it directly.
#[test]
fn iterative_and_direct_solvers_agree() {
    let mesh = split(grid([10, 10, 10]).data(|[i, ..]| PARTS[i / 5]), &["x5"]);
    for joint in [SOFT, ElasticJoint { normal: 1e15, tangential: 0.0 }] {
        let guide = along([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let model = model(&PARTS, [("x0", Support::fixed()), ("xn", guide)], [("x5", joint)]);
        let loads = pull("yn", [2e6, 1e6, 0.0]);
        let direct = solve(&mesh, &model, &loads);
        let largest = direct.values.iter().flatten().fold(0.0, |max: f64, v| max.max(v.abs()));
        let solvers: [&dyn LinearSolver; 2] = [&ConjugateGradients::default(), &Multigrid::default()];
        for solver in solvers {
            let problem = Elastostatics::new(&mesh, &model, solver).expect("valid");
            let found = problem.solve(&loads).expect("converges");
            for (node, (found, expected)) in found.values.iter().zip(&direct.values).enumerate() {
                assert_near(*found, *expected, 1e-7 * largest, &format!("node {node}, {joint:?}"));
            }
        }
    }
}

/// A body without supports is one body if its joints resist all motions.
#[test]
fn free_bodies_with_joints() {
    let mesh = bar();
    let of = |tangential| {
        let model = model(&PARTS, [], [("x1", ElasticJoint { tangential, ..SOFT })]);
        ElasticModel { densities: named([("left", 1000.0), ("right", 3000.0)]), ..model }
    };
    let problem = Elastostatics::unsupported(&mesh, &of(1e9), &SparseCholesky).expect("one body");
    let found = problem.solve(&pull("xn", [1e6, 0.0, 0.0])).expect("solvable");
    // A quarter of the mass is on the left, so a quarter of the 100 N passes the joint.
    assert_near(found.forces.joints["x1"], [25.0, 0.0, 0.0], 1e-7, "force on the left half");
    let error = Elastostatics::unsupported(&mesh, &of(0.0), &SparseCholesky).expect_err("slides");
    assert!(matches!(error, ElasticError::Separate { .. }), "{error}");
}

#[test]
fn a_part_on_a_joint_without_friction_can_slide_and_turn() {
    let mesh = bar();
    let slides = ElasticJoint { tangential: 0.0, ..SOFT };
    let of = |joint| model(&PARTS, [("x0", Support::fixed())], [("x1", joint)]);
    let ElasticError::Free { regions, motions, .. } = refused(&mesh, &of(slides)) else {
        panic!("the right half is free")
    };
    assert_eq!(regions, ["right"]);
    let is_slide = |motion: &&RigidMotion| matches!(motion, RigidMotion::Translation { direction: [x, ..] } if x.abs() < 1e-9);
    let is_turn = |motion: &&RigidMotion| matches!(motion, RigidMotion::Rotation { axis: [x, ..], .. } if (x.abs() - 1.0).abs() < 1e-9);
    assert_eq!((motions.len(), motions.iter().filter(is_slide).count()), (3, 2), "{motions:?}");
    assert_eq!(motions.iter().filter(is_turn).count(), 1, "{motions:?}");
    assert!(Elastostatics::new(&mesh, &of(SOFT), &SparseCholesky).is_ok());
}

#[test]
fn joints_are_checked() {
    let mesh = bar();
    let of = |joints: &[(&'static str, ElasticJoint)]| {
        model(&PARTS, [("x0", Support::fixed())], joints.iter().copied())
    };
    for (name, normal, tangential) in [
        ("normal", 0.0, 1.0),
        ("normal", -1.0, 1.0),
        ("normal", f64::NAN, 1.0),
        ("normal", f64::INFINITY, 1.0),
        ("tangential", 1.0, -1.0),
        ("tangential", 1.0, f64::NAN),
        ("tangential", 1.0, f64::INFINITY),
    ] {
        let error = refused(&mesh, &of(&[("x1", ElasticJoint { normal, tangential })]));
        let ElasticError::JointStiffness { name: joint, direction, .. } = &error else { panic!("{error}") };
        assert_eq!((&joint[..], *direction), ("x1", name));
        assert!(error.to_string().contains(name), "{error}");
    }
    let unknown = refused(&mesh, &of(&[("x9", SOFT)]));
    assert!(matches!(&unknown, ElasticError::UnknownName { name, .. } if name == "x9"), "{unknown}");
    assert_eq!(refused(&mesh, &of(&[("y0", SOFT)])), ElasticError::NotSplit("y0".into()));

    let mut data = grid([2, 1, 1]).data(|[i, ..]| PARTS[i]);
    let same = data.surfaces.iter().find(|(name, _)| name == "x1").expect("the joint").1.clone();
    data.surfaces.push(("again".into(), same));
    let twice = split(data, &["x1", "again"]);
    let overlap = ElasticError::OverlappingJoints { first: "again".into(), second: "x1".into() };
    assert_eq!(refused(&twice, &of(&[("x1", SOFT), ("again", SOFT)])), overlap);
}

/// Forces on a joint have no side, neither on its surface nor on nodes that are there twice.
#[test]
fn a_joint_takes_no_loads() {
    let mut data = grid([2, 1, 1]).data(|[i, ..]| PARTS[i]);
    let node = data.nodes.iter().position(|x| x[0] == 0.01).expect("on the joint");
    data.node_sets.push(("corner".into(), vec![node]));
    let mesh = split(data, &["x1"]);
    let model = model(&PARTS, [("x0", Support::fixed())], [("x1", SOFT)]);
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid");
    let force = named([("corner", VectorValue::Uniform([1.0, 0.0, 0.0]))]);
    let force = ElasticLoads { forces: force, ..Default::default() };
    for (name, loads) in [("x1", pull("x1", [1e6, 0.0, 0.0])), ("corner", force)] {
        let expected = ElasticError::JointLoad { name: name.into(), joint: "x1".into() };
        assert_eq!(problem.solve(&loads).expect_err("no side"), expected);
    }
}

/// A support on the surface of a joint holds both sides.
#[test]
fn supports_at_a_joint() {
    let mesh = bar();
    let both = model(&PARTS, [("x1", Support::fixed())], [("x1", SOFT)]);
    let found = solve(&mesh, &both, &pull("xn", [1e6, 0.0, 0.0]));
    for (x, u) in mesh.nodes().iter().zip(&found.values).filter(|(x, _)| x[0] == 0.01) {
        assert_eq!(*u, [0.0; 3], "{x:?}");
    }
    assert_near(found.forces.joints["x1"], [0.0; 3], 0.0, "nothing passes");
}

/// A surface of one part that reaches the joint holds this part alone.
#[test]
fn a_support_can_hold_one_side() {
    let mut data = grid([2, 1, 1]).data(|[i, ..]| PARTS[i]);
    divide(&mut data, "y0", ["low_left", "low_right"], 0, 0.01);
    let mesh = split(data, &["x1"]);
    let held = model(&PARTS, [("low_left", Support::fixed())], [("x1", SOFT)]);
    let found = solve(&mesh, &held, &pull("xn", [1e6, 0.0, 0.0]));
    let at_edge = mesh.nodes().iter().zip(&found.values).filter(|(x, _)| x[0] == 0.01 && x[1] == 0.0);
    let (mut fixed, mut moving) = (0, 0);
    for (_, u) in at_edge {
        // The joint opens by 1 MPa / 4e9 N/m³ on average.
        if *u == [0.0; 3] {
            fixed += 1
        } else if u[0] > 1e-4 {
            moving += 1
        }
    }
    assert_eq!((fixed, moving), (2, 2));
}

/// Replaces a surface by its parts below and above a coordinate along an axis.
fn divide(data: &mut MeshData, whole: &str, parts: [&str; 2], axis: usize, at: f64) {
    let position = data.surfaces.iter().position(|(name, _)| name == whole).expect("a surface");
    let (_, Triangles::Tri3(faces)) = data.surfaces.remove(position) else { unreachable!("linear elements") };
    let centre = |face: &[usize; 3]| face.iter().map(|&n| data.nodes[n][axis]).sum::<f64>() / 3.0;
    let (low, high): (Vec<_>, Vec<_>) = faces.into_iter().partition(|face| centre(face) < at);
    for (name, faces) in parts.into_iter().zip([low, high]) {
        data.surfaces.push((name.to_owned(), Triangles::Tri3(faces)));
    }
}

/// Turns a point around the z axis and then around the x axis.
fn turned(x: Vector) -> Vector {
    let (s, c) = 0.7_f64.sin_cos();
    let y = [x[0] * c - x[1] * s, x[0] * s + x[1] * c, x[2]];
    let (s, c) = 0.4_f64.sin_cos();
    [y[0], y[1] * c - y[2] * s, y[1] * s + y[2] * c]
}

fn times(matrix: [Vector; 3], x: Vector) -> Vector {
    matrix.map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
}

/// Uniform stress with all components. Oblique supports hold each side at the joint at its own exact displacement, so that both have their own turned axes there.
#[test]
fn oblique_supports_on_both_sides_of_a_tilted_joint() {
    const STRESS: [Vector; 3] = [[3e6, 1e6, -2e6], [1e6, -2e6, 0.5e6], [-2e6, 0.5e6, 1e6]];
    let (young, poisson, trace) = (70e9, 0.3, 2e6);
    let strain: [Vector; 3] = std::array::from_fn(|i| {
        let part = |j| (1.0 + poisson) * STRESS[i][j] - if i == j { poisson * trace } else { 0.0 };
        std::array::from_fn(|j| part(j) / young)
    });
    let normal = turned([1.0, 0.0, 0.0]);
    let traction = times(STRESS, normal);
    let pressed: f64 = traction.iter().zip(normal).map(|(t, n)| t * n).sum();
    let stiffness = ElasticJoint { normal: 1e12, tangential: 3e11 };
    let jump: Vector =
        std::array::from_fn(|i| pressed * normal[i] / 1e12 + (traction[i] - pressed * normal[i]) / 3e11);
    let on_left = move |x: Vector| times(strain, x);
    let on_right = move |x: Vector| std::array::from_fn(|i| times(strain, x)[i] + jump[i]);

    for is_quadratic in [false, true] {
        let mut data = grid([4, 2, 2]).data(|[i, ..]| PARTS[i / 2]);
        divide(&mut data, "y0", ["low_left", "low_right"], 0, 0.02);
        if is_quadratic {
            quadratic(&mut data);
        }
        data.nodes.iter_mut().for_each(|x| *x = turned(*x));
        let mesh = split(data, &["x2"]);
        let oblique = || along([[1.0, 0.3, -0.2], [0.1, 1.0, 0.5]]);
        let supports = [("x0", Support::fixed()), ("low_left", oblique()), ("low_right", oblique())];
        let model = model(&PARTS, supports, [("x2", stiffness)]);
        let down = [0.0, -1.0, 0.0];
        let faces = [
            ("xn", [1.0, 0.0, 0.0]),
            ("low_left", down),
            ("low_right", down),
            ("yn", [0.0, 1.0, 0.0]),
            ("z0", [0.0, 0.0, -1.0]),
            ("zn", [0.0, 0.0, 1.0]),
        ];
        let loads = ElasticLoads {
            tractions: named(faces.map(|(name, n)| (name, VectorValue::Uniform(times(STRESS, turned(n)))))),
            displacements: named([
                ("x0", VectorValue::Function(&on_left)),
                ("low_left", VectorValue::Function(&on_left)),
                ("low_right", VectorValue::Function(&on_right)),
            ]),
            ..Default::default()
        };
        let found = solve(&mesh, &model, &loads);
        for (element, &region) in mesh.element_regions().iter().enumerate() {
            let is_left = mesh.regions()[region].name() == "left";
            for &node in mesh.elements().nodes(element) {
                let x = mesh.nodes()[node];
                let expected = if is_left { on_left(x) } else { on_right(x) };
                // The sides move by 5 µm against each other.
                assert_near(found.values[node], expected, 1e-10 * 5e-6, &format!("{is_left} {x:?}"));
            }
        }
        // The right half pulls the left one over 20 x 20 mm².
        assert_near(found.forces.joints["x2"], traction.map(|t| 4e-4 * t), 1e-9 * 1.6e3, "force");
    }
}

/// So many faces that the check of free motions has to condense their conditions on the way.
#[test]
fn free_motions_at_a_joint_with_many_faces() {
    let mut data = grid([2, 40, 40]).data(|[i, ..]| PARTS[i]);
    data.nodes.iter_mut().for_each(|x| *x = turned(*x));
    let mesh = split(data, &["x1"]);
    let of = |tangential| {
        let joint = ElasticJoint { normal: 1e10, tangential };
        model(&PARTS, [("x0", Support::fixed())], [("x1", joint)])
    };
    let ElasticError::Free { regions, motions, .. } = refused(&mesh, &of(0.0)) else {
        panic!("the right half is free")
    };
    assert_eq!((regions, motions.len()), (vec!["right".to_owned()], 3));
    assert!(Elastostatics::new(&mesh, &of(1e9), &SparseCholesky).is_ok());
}

/// The faces of a joint inside one part have no common direction, so a sum of their forces would mean nothing.
#[test]
fn a_joint_inside_one_part_has_no_force() {
    let mesh = split(grid([2, 1, 1]).data(|_| "left"), &["x1"]);
    let model = model(&["left"], [("x0", Support::fixed())], [("x1", SOFT)]);
    let found = solve(&mesh, &model, &pull("xn", [1e6, 0.0, 0.0]));
    assert!(found.forces.joints.is_empty(), "{:?}", found.forces.joints);
    assert!(found.values.iter().any(|u| u[0] > 2e-4), "it gives way");
}

#[test]
fn unsuitable_neighbours_are_refused() {
    // A nearly incompressible region at the joint.
    let mut data = grid([2, 1, 1]).data(|[i, ..]| PARTS[i]);
    quadratic(&mut data);
    let mesh = split(data, &["x1"]);
    let mut wanted = model(&PARTS, [("x0", Support::fixed())], [("x1", SOFT)]);
    wanted.formulations = named([("right", Formulation::NearlyIncompressible)]);
    let expected = ElasticError::JointFormulation { joint: "x1".into(), region: "right".into() };
    assert_eq!(refused(&mesh, &wanted), expected);
    wanted.formulations.clear();
    assert!(Elastostatics::new(&mesh, &wanted, &SparseCholesky).is_ok());

    // A tied surface across the edge of the joint, below another block.
    let bar = grid([4, 2, 2]).data(|[i, ..]| PARTS[i / 2]);
    let mut lid = grid([2, 2, 1]).data(|_| "lid");
    lid.nodes.iter_mut().for_each(|x| *x = [2.0 * x[0], x[1], x[2] + 0.02]);
    for (name, _) in &mut lid.surfaces {
        name.insert_str(0, "lid_");
    }
    let parts = MeshData::join([bar, lid]).expect("different names");
    let tied = Mesh::with_ties(parts, &[TiedSurfaces::new("seal", "lid_z0", "zn")]).expect("they fit");
    let mesh = tied.split(&["x2"]).expect("inside");
    let wanted = model(&["left", "right", "lid"], [("x0", Support::fixed())], [("x2", SOFT)]);
    let expected = ElasticError::JointAtTie { joint: "x2".into(), tie: "seal".into() };
    assert_eq!(refused(&mesh, &wanted), expected);
    let error = refused(&mesh, &ElasticModel { joints: named([("seal", SOFT)]), ..wanted });
    assert!(error.to_string().contains("seal"), "{error}");
}

/// Only the faces below the chip matter: a joint elsewhere in the tied surface changes nothing, whichever side depends.
#[test]
fn a_joint_can_cross_a_tied_surface_away_from_the_tie() {
    let parts = |is_cut: bool| {
        let mut board = grid([6, 2, 1]).data(|[i, ..]| PARTS[i / 5]);
        if is_cut {
            divide(&mut board, "zn", ["below", "rest"], 0, 0.03);
        }
        let mut chip = grid([1, 1, 1]).data(|_| "chip");
        chip.nodes.iter_mut().for_each(|[x, y, z]| {
            (*x, *y, *z) = (0.002 + 1.2 * *x, 0.003 + 1.4 * *y, 0.01 + *z);
        });
        for (name, _) in &mut chip.surfaces {
            name.insert_str(0, "chip_");
        }
        MeshData::join([board, chip]).expect("different names")
    };
    let wanted = model(&["left", "right", "chip"], [("x0", Support::fixed())], [("x5", SOFT)]);
    for is_reversed in [false, true] {
        let run = |is_cut: bool, board: &str| {
            let [dependent, independent] = if is_reversed { [board, "chip_z0"] } else { ["chip_z0", board] };
            let tie = TiedSurfaces::new("seal", dependent, independent);
            let mesh = Mesh::with_ties(parts(is_cut), &[tie]).expect("they fit");
            let mesh = mesh.split(&["x5"]).expect("inside");
            let mut loads = pull("xn", [1e6, 2e5, -3e5]);
            loads.tractions.insert("chip_zn".into(), VectorValue::Uniform([1e6, 0.0, 2e6]));
            solve(&mesh, &wanted, &loads).values
        };
        let (found, expected) = (run(false, "zn"), run(true, "below"));
        let largest = expected.iter().flatten().fold(0.0, |max: f64, v| max.max(v.abs()));
        for (node, (found, expected)) in found.iter().zip(&expected).enumerate() {
            assert_near(*found, *expected, 1e-9 * largest, &format!("{is_reversed}, node {node}"));
        }
    }
}

/// Three parts meet along a line. The first two have a joint between them, and the third is bonded to the second, although the mesh is split there. The nodes of the third part on the line then lie on no face of the joint, but
/// a tie that holds them would hold the first part, whose nodes kept their numbers.
#[test]
fn a_tie_that_reaches_a_joint_through_a_bonded_part_is_refused() {
    let cell = |[i, j, _]: [usize; 3]| ["first", "second", "third"][i + j];
    let mut parts = Grid { cells: [2, 2, 1], skip: vec![[0, 1, 0]] }.data(cell);
    divide(&mut parts, "x1", ["joint", "side"], 1, 0.01);
    divide(&mut parts, "y1", ["free", "contact"], 0, 0.01);
    let mut lid = grid([1, 1, 1]).data(|_| "lid");
    lid.nodes.iter_mut().for_each(|[x, y, z]| {
        (*x, *y, *z) = (0.004 + 0.6 * *x, 0.012 + 0.6 * *y, 0.002 + 0.6 * *z);
    });
    for (name, _) in &mut lid.surfaces {
        name.insert_str(0, "lid_");
    }
    let parts = MeshData::join([parts, lid]).expect("different names");
    let tied = Mesh::with_ties(parts, &[TiedSurfaces::new("seal", "lid_xn", "side")]).expect("they fit");
    let wanted = model(&["first", "second", "third", "lid"], [("x0", Support::fixed())], [("joint", SOFT)]);
    for surfaces in [&["joint"][..], &["joint", "contact"]] {
        let mesh = tied.split(surfaces).expect("inside");
        let expected = ElasticError::JointAtTie { joint: "joint".into(), tie: "seal".into() };
        assert_eq!(refused(&mesh, &wanted), expected, "split at {surfaces:?}");
    }
}

/// Adds the middles of all edges.
fn quadratic(data: &mut MeshData) {
    let Elements::Tet4(elements) = &data.elements else { unreachable!("linear elements") };
    let mut middles = BTreeMap::new();
    let (nodes, tags) = (&mut data.nodes, &mut data.node_tags);
    let first = tags.iter().max().expect("nodes") + 1;
    let mut middle = |a: usize, b: usize| {
        *middles.entry([a.min(b), a.max(b)]).or_insert_with(|| {
            let (x, y) = (nodes[a], nodes[b]);
            nodes.push(std::array::from_fn(|i| 0.5 * (x[i] + y[i])));
            tags.push(first + nodes.len() as u64);
            nodes.len() - 1
        })
    };
    let of_element = |&[a, b, c, d]: &[usize; 4]| {
        let edges = [[a, b], [b, c], [c, a], [a, d], [b, d], [c, d]].map(|[a, b]| middle(a, b));
        let [e, f, g, h, i, j] = edges;
        [a, b, c, d, e, f, g, h, i, j]
    };
    let all: Vec<_> = elements.iter().map(of_element).collect();
    for (_, triangles) in &mut data.surfaces {
        let Triangles::Tri3(faces) = &*triangles else { unreachable!("linear elements") };
        let of_face = |&[a, b, c]: &[usize; 3]| [a, b, c, middle(a, b), middle(b, c), middle(c, a)];
        *triangles = Triangles::Tri6(faces.iter().map(of_face).collect());
    }
    data.elements = Elements::Tet10(all);
}

/// Next to a bonded surface at which the mesh is split too, a strip of the joint can have all its nodes in common with the other side.
#[test]
fn a_joint_needs_nodes_of_its_own() {
    // The joint is one element wide, and bonded faces surround it.
    let mut data = grid([2, 3, 3]).data(|[i, ..]| PARTS[i]);
    let position = data.surfaces.iter().position(|(name, _)| name == "x1").expect("the plane");
    let (_, Triangles::Tri3(faces)) = data.surfaces.remove(position) else { unreachable!("linear") };
    let inside = |v: f64| (0.0099..0.0201).contains(&v);
    let is_middle =
        |face: &[usize; 3]| face.iter().all(|&n| inside(data.nodes[n][1]) && inside(data.nodes[n][2]));
    let (middle, rest): (Vec<_>, Vec<_>) = faces.into_iter().partition(is_middle);
    data.surfaces
        .extend([("middle".into(), Triangles::Tri3(middle)), ("rest".into(), Triangles::Tri3(rest))]);
    let mesh = split(data, &["middle", "rest"]);
    let wanted = model(&PARTS, [("x0", Support::fixed())], [("middle", SOFT)]);
    assert_eq!(refused(&mesh, &wanted), ElasticError::ClosedJoint("middle".into()));
}

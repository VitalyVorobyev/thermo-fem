//! Splitting a mesh at internal surfaces: which elements still share a node, compared with a search for connected
//! elements around every node, and the number of nodes, counted by hand.

use std::collections::{BTreeSet, HashMap, HashSet};

use thermo_fem::element::TET4_FACES;
use thermo_fem::mesh::{Elements, Mesh, MeshData, MeshError, Triangles};
use thermo_fem_io::{NodalError, nodal_rows};
use validation::meshes::{Degree, add_faces, grid};

const DEGREES: [(Degree, usize); 2] = [(Degree::Linear, 1), (Degree::Quadratic, 2)];

type Select = fn([f64; 3]) -> bool;

/// Unit cube with `cells` per direction and the given internal surfaces. The coordinates of its planes are multiples of
/// powers of 1/2, so they can be compared exactly.
fn cube(degree: Degree, cells: [usize; 3], surfaces: &[(&str, Select)]) -> MeshData {
    let planes = cells.map(|n| (0..=n).map(|i| i as f64 / n as f64).collect::<Vec<_>>());
    let mut data = grid(degree, [&planes[0], &planes[1], &planes[2]]);
    for (name, select) in surfaces {
        add_faces(&mut data, name, select);
    }
    data
}

fn sorted(mut nodes: [usize; 3]) -> [usize; 3] {
    nodes.sort_unstable();
    nodes
}

/// Position of the first entry of the class of `i`.
fn root(parents: &[usize], mut i: usize) -> usize {
    while parents[i] != i {
        i = parents[i];
    }
    i
}

/// For every node of every element, in order, a number that two elements have in common if they still share the node after
/// the split: if one can go from one to the other through faces that contain the node, without crossing a split surface.
/// Nodes away from the split surfaces stay shared in any case.
fn expected_copies(data: &MeshData, split: &[&str]) -> Vec<usize> {
    let elements: Vec<_> = (0..data.elements.len()).map(|e| data.elements.nodes(e)).collect();
    let size = elements[0].len();
    let mut barrier = HashSet::new();
    let mut on_barrier: HashSet<usize> = HashSet::new();
    for (_, triangles) in data.surfaces.iter().filter(|(name, _)| split.contains(&name.as_str())) {
        match triangles {
            Triangles::Tri3(all) => all.iter().for_each(|t| {
                barrier.insert(sorted(*t));
                on_barrier.extend(t);
            }),
            Triangles::Tri6(all) => all.iter().for_each(|t| {
                barrier.insert(sorted([t[0], t[1], t[2]]));
                on_barrier.extend(t);
            }),
        }
    }
    let mut parents: Vec<_> = (0..elements.len() * size).collect();
    let mut join = |a: usize, b: usize| {
        let (a, b) = (root(&parents, a), root(&parents, b));
        parents[a.max(b)] = a.min(b);
    };
    // The nodes of a face are those that two elements have in common, because both contain all of them.
    let mut faces: HashMap<[usize; 3], usize> = HashMap::new();
    let mut first_use = HashMap::new();
    for (e, nodes) in elements.iter().enumerate() {
        for face in TET4_FACES.map(|face| sorted(face.map(|c| nodes[c]))) {
            if barrier.contains(&face) {
                continue;
            }
            if let Some(other) = faces.insert(face, e) {
                for (i, node) in nodes.iter().enumerate() {
                    if let Some(j) = elements[other].iter().position(|n| n == node) {
                        join(e * size + i, other * size + j);
                    }
                }
            }
        }
        for (i, node) in nodes.iter().enumerate().filter(|(_, node)| !on_barrier.contains(node)) {
            join(*first_use.entry(*node).or_insert(e * size + i), e * size + i);
        }
    }
    (0..parents.len()).map(|i| root(&parents, i)).collect()
}

/// Checks a split mesh completely, and that it has `added` nodes more than before.
#[track_caller]
fn assert_split(data: &MeshData, split: &Mesh, surfaces: &[&str], added: usize, case: &str) {
    let mesh = Mesh::new(data.clone()).expect("valid mesh");
    let old = mesh.nodes().len();
    assert_eq!(split.nodes().len() - old, added, "{case}: new nodes");
    assert_eq!(split.nodes()[..old], *mesh.nodes(), "{case}: the existing nodes come first");
    assert_eq!(split.node_tags()[..old], *mesh.node_tags(), "{case}");

    // One node for each expected copy and the other way round, at the old place and with the old tag.
    let copies = expected_copies(data, surfaces);
    let (mut node_of, mut copy_of) = (HashMap::new(), HashMap::new());
    let mut position = 0;
    for e in 0..data.elements.len() {
        for (&before, &after) in mesh.elements().nodes(e).iter().zip(split.elements().nodes(e)) {
            assert_eq!(split.nodes()[after], mesh.nodes()[before], "{case}: element {e} moved");
            assert_eq!(split.node_tags()[after], mesh.node_tags()[before], "{case}: element {e}");
            let copy = copies[position];
            assert_eq!(*node_of.entry(copy).or_insert(after), after, "{case}: open at tag {}", before + 1);
            assert_eq!(*copy_of.entry(after).or_insert(copy), copy, "{case}: joined at tag {}", before + 1);
            position += 1;
        }
    }
    assert_eq!(node_of.len(), split.nodes().len(), "{case}: every node belongs to an element");

    assert_eq!(split.surfaces(), mesh.surfaces(), "{case}");
    for surface in split.surfaces() {
        assert_eq!(split.area(surface), mesh.area(surface), "{case}: area of {}", surface.name());
        assert_eq!(split.is_split(surface), surfaces.contains(&surface.name()), "{case}: {}", surface.name());
        assert!(!mesh.is_split(surface), "{case}: {} before", surface.name());
    }
    assert_eq!(split.regions(), mesh.regions(), "{case}");
    assert_eq!(split.volume(&split.regions()[0]), mesh.volume(&mesh.regions()[0]), "{case}");
    for (before, after) in mesh.node_sets().iter().zip(split.node_sets()) {
        let tags: HashSet<_> = before.nodes().iter().map(|&n| mesh.node_tags()[n]).collect();
        let expected: Vec<_> =
            (0..split.nodes().len()).filter(|&n| tags.contains(&split.node_tags()[n])).collect();
        let mut found = after.nodes().to_vec();
        found.sort_unstable();
        assert_eq!(found, expected, "{case}: node set {}", after.name());
    }
    assert_eq!(mesh.node_sets().len(), split.node_sets().len(), "{case}");
}

/// Splits a cube of 2 x 4 x 4 cells at some of its surfaces, at once and one after the other. A node set holds the nodes
/// on the line x = y = 1/2.
fn check(name: &str, surfaces: &[(&str, Select)], added: impl Fn([usize; 3]) -> usize) {
    const CELLS: [usize; 3] = [2, 4, 4];
    let names: Vec<_> = surfaces.iter().map(|(name, _)| *name).collect();
    for (degree, order) in DEGREES {
        let mut data = cube(degree, CELLS, surfaces);
        // An internal surface that stays whole, although it crosses or touches some of the others.
        add_faces(&mut data, "whole", |[_, _, z]| z == 0.25);
        let line = (0..data.nodes.len()).filter(|&n| data.nodes[n][..2] == [0.5, 0.5]).collect();
        data.node_sets.push(("line".into(), line));
        let mesh = Mesh::new(data.clone()).expect("valid mesh");
        // Points of the lattice along each axis: corners, and with quadratic elements also the middles of all edges,
        // which are the points halfway between.
        let points = CELLS.map(|n| order * n + 1);
        let case = format!("{degree:?}, {name}");
        let together = mesh.split(&names).expect("internal surfaces");
        assert_split(&data, &together, &names, added(points), &case);
        let mut one_by_one = mesh;
        for name in &names {
            one_by_one = one_by_one.split(&[name]).expect("internal surface");
        }
        assert_split(&data, &one_by_one, &names, added(points), &format!("{case}, one after the other"));
    }
}

/// Every node of the plane has one more copy.
#[test]
fn plane_through_the_body() {
    check("plane", &[("a", |[x, ..]| x == 0.5)], |[_, ny, nz]| ny * nz);
}

/// The nodes on the edge at y = 1/2, where the surface ends inside the body, stay shared. On the outside of the body its
/// edges open.
#[test]
fn plane_that_ends_inside_the_body() {
    check("half", &[("a", |[x, y, _]| x == 0.5 && y <= 0.5)], |[_, ny, nz]| (ny - 1) / 2 * nz);
}

/// Of a window with 2 x 2 cells only the points inside open: 1 of 3 x 3, or 9 of 5 x 5. Some of its triangles have all
/// nodes on the edge.
#[test]
fn window_inside_the_body() {
    let inside: Select = |[x, y, z]| x == 0.5 && (0.25..=0.75).contains(&y) && (0.25..=0.75).contains(&z);
    check("window", &[("a", inside)], |[_, ny, _]| ((ny - 1) / 2 - 1).pow(2));
}

/// Two halves of one plane that meet at the line y = 1/2. Each alone leaves this line shared.
#[test]
fn halves_of_a_plane() {
    check(
        "two halves",
        &[("a", |[x, y, _]| x == 0.5 && y <= 0.5), ("b", |[x, y, _]| x == 0.5 && y >= 0.5)],
        |[_, ny, nz]| ny * nz,
    );
}

/// Two planes make four parts, so the points of the common line have four copies: with `n + 1` coordinates along each
/// split axis, there are `(nx + 1) (ny + 1) nz` nodes.
#[test]
fn crossing_planes() {
    check("crossing", &[("a", |[x, ..]| x == 0.5), ("b", |[_, y, _]| y == 0.5)], |[nx, ny, nz]| {
        ((nx + 1) * (ny + 1) - nx * ny) * nz
    });
}

/// A plane that ends at another one: two copies on each, three on the common line.
#[test]
fn plane_that_ends_at_another() {
    check(
        "T-shaped",
        &[("a", |[x, ..]| x == 0.5), ("b", |[x, y, _]| y == 0.5 && x <= 0.5)],
        |[nx, ny, nz]| (ny - 1) * nz + (nx - 1) / 2 * nz + 2 * nz,
    );
}

/// Eight parts, which all meet at the centre.
#[test]
fn three_planes() {
    check(
        "three planes",
        &[("a", |[x, ..]| x == 0.5), ("b", |[_, y, _]| y == 0.5), ("c", |[_, _, z]| z == 0.5)],
        |[nx, ny, nz]| (nx + 1) * (ny + 1) * (nz + 1) - nx * ny * nz,
    );
}

/// All nodes of a window of one cell lie on its rim if the elements are linear, so that nothing can open and heat would pass as if there
/// was no joint. With quadratic elements, the node on the diagonal of the cell is inside.
#[test]
fn a_surface_that_cannot_open_is_an_error() {
    let window: Select = |[x, y, z]| z == 0.5 && (0.25..=0.5).contains(&x) && (0.25..=0.5).contains(&y);
    let split = |degree| {
        let mesh = Mesh::new(cube(degree, [4, 4, 2], &[("window", window)])).expect("valid mesh");
        mesh.split(&["window"]).map(|split| split.nodes().len() - mesh.nodes().len())
    };
    assert_eq!(split(Degree::Linear).expect_err("no node inside"), MeshError::CannotOpen("window".into()));
    assert_eq!(split(Degree::Quadratic).expect("one node inside"), 1);
}

/// The same window next to a joint that opens: under one name, the open part must not hide the closed one.
#[test]
fn every_patch_of_a_surface_must_open() {
    let patches: Select =
        |[x, y, z]| z == 0.5 && (x >= 0.625 || (0.125..=0.25).contains(&x) && (0.125..=0.25).contains(&y));
    let split = |degree| {
        let mesh = Mesh::new(cube(degree, [8, 8, 2], &[("pads", patches)])).expect("valid mesh");
        mesh.split(&["pads"]).map(|_| ())
    };
    assert_eq!(split(Degree::Linear), Err(MeshError::CannotOpen("pads".into())));
    assert_eq!(split(Degree::Quadratic), Ok(()));
}

/// Cube of 2 x 2 x 2 cells whose elements belong to the region that `region` gives for the sides of x = 1/2 and z = 1/2
/// they are on, split at both planes or only at the second one.
fn regions(names: &[&str], surfaces: &[(&str, Select)], region: fn([bool; 2]) -> usize) -> Mesh {
    let mut data = cube(Degree::Linear, [2, 2, 2], surfaces);
    let mut elements = vec![Vec::new(); names.len()];
    for e in 0..data.elements.len() {
        let corners = &data.elements.nodes(e)[..4];
        let is_above = |d: usize| corners.iter().map(|&n| data.nodes[n][d]).sum::<f64>() > 2.0;
        elements[region([0, 2].map(is_above))].push(e);
    }
    data.regions = names.iter().map(|name| (*name).to_owned()).zip(elements).collect();
    let split: Vec<_> = surfaces.iter().map(|(name, _)| *name).collect();
    Mesh::new(data).and_then(|mesh| mesh.split(&split)).expect("valid mesh")
}

/// Two bonded parts `a` and `b` on a joint to `c`: the copy of a node at the line where all three meet is a result of both.
#[test]
fn nodal_rows_name_every_region_of_a_copy() {
    let floor: Select = |[_, _, z]| z == 0.5;
    let mesh = regions(&["a", "b", "c"], &[("floor", floor)], |[x, z]| if z { x.into() } else { 2 });
    let rows = nodal_rows(&mesh).expect("different regions");
    let at = |position: [f64; 3]| -> BTreeSet<_> {
        rows.iter().filter(|(node, _)| mesh.nodes()[*node] == position).map(|(_, region)| *region).collect()
    };
    assert_eq!(at([0.5, 0.0, 0.5]), [Some("a"), Some("b"), Some("c")].into());
    assert_eq!(at([0.0, 0.0, 0.5]), [Some("a"), Some("c")].into());
    assert_eq!(at([1.0, 0.0, 0.5]), [Some("b"), Some("c")].into());
    assert_eq!(at([0.5, 0.0, 1.0]), [None].into());
    // 9 nodes away from the joint on each side, 3 nodes of the joint in three regions, and 6 in two.
    assert_eq!(rows.len(), 18 + 9 + 12);
    let keys: HashSet<_> = rows.iter().map(|(node, region)| (mesh.node_tags()[*node], region)).collect();
    assert_eq!(keys.len(), rows.len());
}

/// Four blocks a, b, b, a around a line, all with joints between them: both copies of `a` at the line have the same name.
#[test]
fn nodal_rows_that_look_the_same_are_an_error() {
    let floor: Select = |[_, _, z]| z == 0.5;
    let wall: Select = |[x, _, _]| x == 0.5;
    let surfaces = [("floor", floor), ("wall", wall)];
    let mesh = regions(&["a", "b"], &surfaces, |[x, z]| usize::from(x != z));
    assert!(matches!(nodal_rows(&mesh), Err(NodalError::Ambiguous { .. })));
    let mesh = regions(&["a", "b", "c", "d"], &surfaces, |[x, z]| 2 * usize::from(x) + usize::from(z));
    assert!(nodal_rows(&mesh).is_ok());
}

/// A window in a plane, and the rest of the plane. The window alone leaves its rim shared, also at linear facets in its corners, whose nodes
/// are all on the rim. The second surface must not find a way through them.
#[test]
fn a_window_and_the_plane_around_it() {
    const WINDOW: std::ops::RangeInclusive<f64> = 0.25..=0.75;
    let window: Select = |[x, y, z]| x == 0.5 && WINDOW.contains(&y) && WINDOW.contains(&z);
    let mut data = cube(Degree::Linear, [2, 4, 4], &[("window", window), ("plane", |[x, ..]| x == 0.5)]);
    // `rest` holds the faces of the plane that are not in the window.
    let faces = |name: &str| match &data.surfaces.iter().find(|(n, _)| n == name).expect("a surface").1 {
        Triangles::Tri3(all) => all.iter().map(|t| sorted(*t)).collect::<HashSet<_>>(),
        Triangles::Tri6(_) => panic!("linear elements"),
    };
    let rest: Vec<_> = faces("plane").difference(&faces("window")).copied().collect();
    data.surfaces[1] = ("rest".into(), Triangles::Tri3(rest));
    let mesh = Mesh::new(data.clone()).expect("valid mesh");
    for order in [["window", "rest"], ["rest", "window"]] {
        let [first, second] = order;
        let split = mesh.split(&[first]).and_then(|mesh| mesh.split(&[second])).expect("internal surfaces");
        assert_split(&data, &split, &order, 25, &format!("{first}, then {second}"));
    }
    assert_split(
        &data,
        &mesh.split(&["window", "rest"]).expect("internal surfaces"),
        &["window", "rest"],
        25,
        "at once",
    );
}

/// Two parts on both sides of the plane x = 1/2 for y <= 1/2, and in each layer of cells one element that touches only
/// their edge x = y = 1/2, with an edge of its own. It belongs to neither side, whatever the order of the elements.
///
/// The joint has 2 x 3 nodes, or 3 x 5 with those of the edges, each with one more copy. Each of the two elements adds a copy of
/// its 2, or 3, nodes on the line.
#[test]
fn parts_at_the_edge_of_a_joint_belong_to_no_side() {
    for (degree, added) in [(Degree::Linear, 6 + 4), (Degree::Quadratic, 15 + 6)] {
        let whole = cube(degree, [2, 2, 2], &[]);
        let is_kept = |e: &usize| {
            let corners = whole.elements.nodes(*e)[..4].iter().map(|&n| whole.nodes[n]);
            let is_at_joint = corners.clone().all(|[_, y, _]| y <= 0.5);
            let on_line = corners.clone().filter(|p| p[..2] == [0.5, 0.5]).count();
            let on_plane = corners.clone().filter(|p| p[1] == 0.5).count();
            is_at_joint || on_line == 2 && on_plane == 2 && corners.clone().all(|[x, ..]| x >= 0.5)
        };
        let mut kept: Vec<_> = (0..whole.elements.len()).filter(is_kept).collect();
        for reversed in [false, true] {
            if reversed {
                kept.reverse();
            }
            let mut index = HashMap::new();
            let mut nodes = Vec::new();
            let mut number = |n: usize| {
                *index.entry(n).or_insert_with(|| {
                    nodes.push(whole.nodes[n]);
                    nodes.len() - 1
                })
            };
            let elements = match &whole.elements {
                Elements::Tet4(all) => {
                    Elements::Tet4(kept.iter().map(|&e| all[e].map(&mut number)).collect())
                }
                Elements::Tet10(all) => {
                    Elements::Tet10(kept.iter().map(|&e| all[e].map(&mut number)).collect())
                }
            };
            let mut data = MeshData {
                node_tags: (1..=nodes.len() as u64).collect(),
                nodes,
                elements,
                element_tags: (1..=kept.len() as u64).collect(),
                regions: vec![("body".into(), (0..kept.len()).collect())],
                surfaces: vec![],
                node_sets: vec![],
            };
            add_faces(&mut data, "joint", |[x, y, _]| x == 0.5 && y <= 0.5);
            let split = Mesh::new(data.clone()).and_then(|mesh| mesh.split(&["joint"])).expect("valid mesh");
            assert_split(&data, &split, &["joint"], added, &format!("{degree:?}, reversed: {reversed}"));
        }
    }
}

//! Construction checks of the mesh on two tetrahedra that share a face.

use thermo_fem::element::{GeometryError, ReferenceElement, Tet10};
use thermo_fem::mesh::{Elements, Face, GroupKind, Mesh, MeshData, MeshError, Triangles};

/// Elements 101 (volume 1/6) and 102 (volume 1/3) share the face with node tags 20, 30, 40.
fn linear() -> MeshData {
    MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0; 3]],
        node_tags: vec![10, 20, 30, 40, 50],
        elements: Elements::Tet4(vec![[0, 1, 2, 3], [1, 2, 3, 4]]),
        element_tags: vec![101, 102],
        regions: vec![("lower".into(), vec![0]), ("upper".into(), vec![1])],
        // Node order deliberately not that of the element face.
        surfaces: vec![
            ("bottom".into(), Triangles::Tri3(vec![[0, 1, 2]])),
            ("joint".into(), Triangles::Tri3(vec![[3, 1, 2]])),
        ],
        node_sets: vec![("tip".into(), vec![4])],
    }
}

/// The same body with straight quadratic elements; nodes 5 to 13 are mid-edge nodes.
fn quadratic() -> MeshData {
    let mut data = linear();
    let edges = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3], [1, 4], [2, 4], [3, 4]];
    for (i, [a, b]) in edges.into_iter().enumerate() {
        data.nodes.push(std::array::from_fn(|d| 0.5 * (data.nodes[a][d] + data.nodes[b][d])));
        data.node_tags.push(60 + 10 * i as u64);
    }
    data.elements =
        Elements::Tet10(vec![[0, 1, 2, 3, 5, 6, 7, 8, 9, 10], [1, 2, 3, 4, 6, 10, 9, 11, 12, 13]]);
    data.surfaces = vec![
        ("bottom".into(), Triangles::Tri6(vec![[0, 1, 2, 5, 6, 7]])),
        ("joint".into(), Triangles::Tri6(vec![[3, 1, 2, 9, 6, 10]])),
    ];
    data
}

fn tet4(data: &mut MeshData) -> &mut Vec<[usize; 4]> {
    match &mut data.elements {
        Elements::Tet4(elements) => elements,
        Elements::Tet10(_) => panic!("linear mesh expected"),
    }
}

fn tet10(data: &mut MeshData) -> &mut Vec<[usize; 10]> {
    match &mut data.elements {
        Elements::Tet10(elements) => elements,
        Elements::Tet4(_) => panic!("quadratic mesh expected"),
    }
}

#[test]
fn groups_and_measures_of_a_valid_mesh() {
    for data in [linear(), quadratic()] {
        let mesh = Mesh::new(data).expect("valid mesh");
        assert_eq!(mesh.element_regions(), [0, 1]);
        for (name, volume) in [("lower", 1.0 / 6.0), ("upper", 1.0 / 3.0)] {
            assert!((mesh.volume(mesh.region(name).expect("region")) - volume).abs() < 1e-12);
        }
        assert_eq!(mesh.node_set("tip").expect("node set").nodes(), [4]);
        assert!(mesh.region("bottom").is_none() && mesh.surface("lower").is_none());

        // The normal comes from the element, not from the node order of the triangle.
        let bottom = mesh.surface("bottom").expect("surface");
        assert_eq!(bottom.facets()[0].opposite, None);
        assert_eq!(mesh.area_vector(bottom), Some([0.0, 0.0, -0.5]));
        assert_eq!(mesh.face_nodes(bottom.facets()[0].face).take(3).collect::<Vec<_>>(), [0, 2, 1]);
    }
}

/// The normal of an internal surface points out of the region that is listed first, whatever the
/// order of the elements.
#[test]
fn internal_surface_has_two_sides_ordered_by_region() {
    let lower = Face { element: 0, local: 2 };
    let upper = Face { element: 1, local: 0 };
    let mut reversed = linear();
    reversed.regions.reverse();
    for (data, first, second, sign) in [(linear(), lower, upper, 1.0), (reversed, upper, lower, -1.0)] {
        let mesh = Mesh::new(data).expect("valid mesh");
        let joint = mesh.surface("joint").expect("surface");
        assert_eq!((joint.facets()[0].face, joint.facets()[0].opposite), (first, Some(second)));
        assert_eq!(mesh.area_vector(joint), Some([0.5 * sign; 3]));
    }
}

/// Inside one region nothing distinguishes the two sides, so there is no normal to integrate.
#[test]
fn internal_surface_within_one_region_has_no_direction() {
    let mut data = linear();
    data.regions = vec![("all".into(), vec![0, 1])];
    let mesh = Mesh::new(data).expect("valid mesh");
    let joint = mesh.surface("joint").expect("surface");
    assert_eq!(mesh.area_vector(joint), None);
    // Half the length of (-1, 1, 0) x (-1, 0, 1) = (1, 1, 1).
    assert!((mesh.area(joint) - 0.75_f64.sqrt()).abs() < 1e-12);
}

#[test]
fn invalid_data_is_reported_with_tags_and_names() {
    type Change = fn(&mut MeshData);
    let name = || "tip".to_owned();
    let cases: Vec<(MeshData, Change, MeshError)> = vec![
        (linear(), |d| tet4(d).clear(), MeshError::NoElements),
        (
            linear(),
            |d| d.node_tags.truncate(3),
            MeshError::LengthMismatch { what: "node tags", expected: 5, found: 3 },
        ),
        (linear(), |d| d.element_tags[1] = 101, MeshError::DuplicateTag { what: "element", tag: 101 }),
        (linear(), |d| d.nodes[2][1] = f64::NAN, MeshError::CoordinateNotFinite { node: 30 }),
        (
            linear(),
            |d| tet4(d)[1][3] = 5,
            MeshError::IndexOutOfRange { context: "element 102".into(), what: "node", index: 5, count: 5 },
        ),
        (
            linear(),
            |d| {
                d.nodes.push([2.0; 3]);
                d.node_tags.push(60);
            },
            MeshError::UnusedNode { node: 60 },
        ),
        (
            linear(),
            |d| tet4(d)[1].swap(0, 1),
            MeshError::BadElement {
                element: 102,
                region: "upper".into(),
                source: GeometryError::NonPositiveJacobian { determinant: -2.0 },
            },
        ),
        (
            linear(),
            |d| {
                d.nodes.push([2.0; 3]);
                d.node_tags.push(60);
                tet4(d).push([1, 2, 3, 5]);
                d.element_tags.push(103);
                d.regions[1].1.push(2);
            },
            MeshError::OverlappingElements { elements: [102, 103] },
        ),
        (
            // Two elements at one face, but both on the same side of it.
            linear(),
            |d| {
                d.nodes.push([0.3, 0.3, 0.5]);
                d.node_tags.push(60);
                tet4(d).push([0, 1, 2, 5]);
                d.element_tags.push(103);
                d.regions[1].1.push(2);
            },
            MeshError::OverlappingElements { elements: [101, 103] },
        ),
        (
            // One element listed twice.
            quadratic(),
            |d| {
                let first = tet10(d)[0];
                tet10(d).push(first);
                d.element_tags.push(103);
                d.regions[0].1.push(2);
            },
            MeshError::OverlappingElements { elements: [101, 103] },
        ),
        (
            // The second element has its own copy of node 40, so the joint is open.
            linear(),
            |d| {
                d.nodes.push(d.nodes[3].map(|x| x + 1e-9));
                d.node_tags.push(60);
                tet4(d)[1][2] = 5;
            },
            MeshError::CoincidentNodes { nodes: [40, 60] },
        ),
        (linear(), |d| d.regions[0].0.clear(), MeshError::EmptyName { kind: GroupKind::Region }),
        (
            linear(),
            |d| d.surfaces[1].0 = "bottom".into(),
            MeshError::DuplicateName { kind: GroupKind::Surface, name: "bottom".into() },
        ),
        (
            linear(),
            |d| d.node_sets[0].1.clear(),
            MeshError::EmptyGroup { kind: GroupKind::NodeSet, name: name() },
        ),
        (
            linear(),
            |d| d.surfaces[0].1 = Triangles::Tri3(vec![]),
            MeshError::EmptyGroup { kind: GroupKind::Surface, name: "bottom".into() },
        ),
        (
            linear(),
            |d| d.node_sets[0].1 = vec![4, 4],
            MeshError::DuplicateMember { kind: GroupKind::NodeSet, name: name(), member: "node 50".into() },
        ),
        (
            linear(),
            |d| d.surfaces[0].1 = Triangles::Tri3(vec![[0, 1, 2], [1, 2, 0]]),
            MeshError::DuplicateMember {
                kind: GroupKind::Surface,
                name: "bottom".into(),
                member: "the triangle with nodes [20, 30, 10]".into(),
            },
        ),
        (linear(), |d| d.regions.truncate(1), MeshError::NoRegion { element: 102 }),
        (
            linear(),
            |d| d.regions[1].1 = vec![1, 0],
            MeshError::TwoRegions { element: 101, first: "lower".into(), second: "upper".into() },
        ),
        (
            quadratic(),
            |d| d.surfaces[0].1 = Triangles::Tri3(vec![[0, 1, 2]]),
            MeshError::MixedDegree { surface: "bottom".into() },
        ),
        (
            linear(),
            |d| d.surfaces[0].1 = Triangles::Tri3(vec![[0, 1, 4]]),
            MeshError::FacetNotOnElement { surface: "bottom".into(), nodes: vec![10, 20, 50] },
        ),
        (
            // Right corners, but two mid-edge nodes exchanged.
            quadratic(),
            |d| d.surfaces[0].1 = Triangles::Tri6(vec![[0, 1, 2, 5, 7, 6]]),
            MeshError::FacetNotOnElement { surface: "bottom".into(), nodes: vec![10, 20, 30, 60, 80, 70] },
        ),
    ];
    for (mut data, change, expected) in cases {
        change(&mut data);
        assert_eq!(Mesh::new(data), Err(expected));
    }
}

/// A crack along a shared edge or a hanging node gives a plausible but wrong solution, so
/// neighbouring quadratic elements must agree about every mid-edge node.
#[test]
fn quadratic_neighbours_must_share_mid_edge_nodes() {
    let node_of = |change: fn(&mut MeshData)| {
        let mut data = quadratic();
        change(&mut data);
        match Mesh::new(data) {
            Err(MeshError::NotConforming { node, .. }) => node,
            other => panic!("not rejected as non-conforming: {other:?}"),
        }
    };
    // A second node at the same place on the shared edge 20-30.
    let doubled = node_of(|d| {
        d.nodes.push(d.nodes[6]);
        d.node_tags.push(200);
        tet10(d)[1][4] = 14;
    });
    assert_eq!(doubled, 200);
    // A third element whose corner, or the middle of its first edge, is the middle of edge 40-50 at
    // (0.5, 0.5, 1).
    let hanging =
        node_of(|d| attach(d, [[0.5, 0.5, 1.0], [1.5, 0.5, 2.0], [0.5, 1.5, 2.0], [0.5, 0.5, 3.0]], 0));
    assert_eq!(hanging, 140);
    let crossing =
        node_of(|d| attach(d, [[-1.0, 0.5, 1.0], [2.0, 0.5, 1.0], [0.5, 3.0, 1.5], [0.5, 1.0, 3.0]], 4));
    assert_eq!(crossing, 140);
}

/// Adds element 103 with its own nodes, except that local node `shared` is node 13.
fn attach(d: &mut MeshData, corners: [[f64; 3]; 4], shared: usize) {
    let edges = [(0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)];
    let element = std::array::from_fn(|i| {
        if i == shared {
            return 13;
        }
        let (a, b) = edges[i];
        d.nodes.push(std::array::from_fn(|k| 0.5 * (corners[a][k] + corners[b][k])));
        d.node_tags.push(300 + i as u64);
        d.nodes.len() - 1
    });
    tet10(d).push(element);
    d.element_tags.push(103);
    d.regions[1].1.push(2);
}

/// Moving the middle of edge 0-1 by δ along the edge gives det J = 1 + 4 δ (L0 - L1). For δ = 0.3 this is
/// positive at every quadrature point, but -0.2 at node 1, where the element folds.
#[test]
fn folds_at_a_node_are_rejected() {
    let mut data = quadratic();
    data.nodes[5][0] += 0.3;
    match Mesh::new(data) {
        Err(MeshError::BadElement {
            element: 101,
            source: GeometryError::NonPositiveJacobian { determinant },
            ..
        }) => {
            assert!((determinant + 0.2).abs() < 1e-12);
        }
        other => panic!("fold not found: {other:?}"),
    }
}

/// One quadratic element with the corners of the reference element, whose mid-edge nodes are moved.
fn bent(shifts: [[f64; 3]; 6]) -> MeshData {
    let mut nodes = Tet10::NODES.to_vec();
    for (node, shift) in nodes[4..].iter_mut().zip(shifts) {
        node.iter_mut().zip(shift).for_each(|(x, shift)| *x += shift);
    }
    MeshData {
        nodes,
        node_tags: (1..=10).collect(),
        elements: Elements::Tet10(vec![[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]),
        element_tags: vec![1],
        regions: vec![("body".into(), vec![0])],
        surfaces: vec![],
        node_sets: vec![],
    }
}

/// Determinant of the Jacobian, from the definition.
fn determinant(nodes: &[[f64; 3]], xi: [f64; 3]) -> f64 {
    let gradients = Tet10::gradients(xi);
    let [a, b, c]: [[f64; 3]; 3] = std::array::from_fn(|d| {
        std::array::from_fn(|i| nodes.iter().zip(&gradients).map(|(x, g)| x[i] * g[d]).sum())
    });
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

/// The middle nodes of the face z = 0 are moved within its plane. The determinant is positive at all nodes and quadrature points, but
/// not in a part of the face, where the normal would point into the element.
#[test]
fn folds_between_the_nodes_are_rejected() {
    let data =
        bent([[0.18, -0.043, 0.0], [-0.062, -0.202, 0.0], [-0.16, 0.227, 0.0], [0.0; 3], [0.0; 3], [0.0; 3]]);
    assert!(Tet10::NODES.iter().all(|&xi| determinant(&data.nodes, xi) > 0.0));
    assert!(determinant(&data.nodes, [0.68, 0.32, 0.0]) < 0.0);
    assert!(matches!(Mesh::new(data), Err(MeshError::BadElement { element: 1, .. })));
}

/// The corners of a [`bent`] element in another order of the same orientation, with the middle nodes of the same edges.
fn renumbered(data: &MeshData, corners: [usize; 4]) -> MeshData {
    const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];
    let middle = |edge: [usize; 2]| {
        let [a, b] = edge.map(|corner| corners[corner]);
        4 + EDGES.iter().position(|e| *e == [a.min(b), a.max(b)]).expect("an edge")
    };
    let order: Vec<_> = corners.into_iter().chain(EDGES.map(middle)).collect();
    MeshData { nodes: order.iter().map(|&node| data.nodes[node]).collect(), ..data.clone() }
}

/// Folds that only some of the coefficients or parts of the element show, in all numberings. In the first one, the determinant is -0.19 at the
/// given point, and negative only between the middles of the edges. All values at nodes are positive.
#[test]
fn folds_are_found_in_every_part_of_an_element() {
    let folded = [
        [
            [0.29, -0.28, 0.33],
            [-0.19, -0.18, -0.35],
            [-0.23, 0.25, 0.19],
            [-0.27, -0.27, 0.18],
            [-0.16, 0.21, -0.06],
            [0.13, -0.02, 0.16],
        ],
        [
            [-0.12, -0.4, 0.01],
            [0.06, -0.39, 0.01],
            [0.2, -0.26, -0.26],
            [-0.4, 0.33, 0.22],
            [0.06, -0.22, -0.23],
            [0.11, -0.34, 0.39],
        ],
        [
            [-0.06, 0.06, 0.14],
            [-0.04, -0.18, 0.13],
            [0.18, -0.16, 0.19],
            [-0.01, -0.05, -0.14],
            [0.13, -0.03, -0.15],
            [0.01, 0.19, -0.15],
        ],
    ];
    let value = determinant(&bent(folded[0]).nodes, [0.375, 0.3125, 0.0]);
    assert!((value + 0.19).abs() < 0.01, "{value}");
    let even = [
        [0, 1, 2, 3],
        [0, 2, 3, 1],
        [0, 3, 1, 2],
        [1, 0, 3, 2],
        [1, 2, 0, 3],
        [1, 3, 2, 0],
        [2, 0, 1, 3],
        [2, 1, 3, 0],
        [2, 3, 0, 1],
        [3, 0, 2, 1],
        [3, 1, 0, 2],
        [3, 2, 1, 0],
    ];
    for shifts in folded {
        let data = bent(shifts);
        assert!(Tet10::NODES.iter().all(|&xi| determinant(&data.nodes, xi) > 0.0));
        for corners in even {
            let result = Mesh::new(renumbered(&data, corners));
            assert!(
                matches!(result, Err(MeshError::BadElement { element: 1, .. })),
                "{corners:?}: {shifts:?}"
            );
        }
    }
}

/// The mapping `x = (ξ - c)²/2 - δ η, y = (ξ - c) η + ξ, z = ζ` has the determinant `(ξ - c)² + δ (η + 1)`, which is as small as δ along a whole plane.
#[test]
fn small_determinants_are_told_from_folds() {
    let valley = |c: f64, depth: f64| {
        let mut data = bent([[0.0; 3]; 6]);
        for node in &mut data.nodes {
            let [xi, eta, zeta] = *node;
            *node = [(xi - c).powi(2) / 2.0 - depth * eta, (xi - c) * eta + xi, zeta];
        }
        data
    };
    let data = valley(1.0 / 3.0, 0.01);
    assert!((determinant(&data.nodes, [0.5, 0.25, 0.1]) - 1.0 / 36.0 - 0.0125).abs() < 1e-15);
    assert!(Mesh::new(valley(1.0 / 3.0, 1e-5)).is_ok());
    for depth in [1e-8, -1e-8] {
        assert!(matches!(Mesh::new(valley(1.0 / 3.0, depth)), Err(MeshError::BadElement { .. })), "{depth}");
    }
}

/// Flat elements of 1 mm at 1 m from the origin. Rounding of the coordinates gives them a determinant that is not zero, of either sign.
#[test]
fn flat_elements_are_rejected_in_any_orientation() {
    let corners = [[0.0, 0.0], [1e-3, 0.0], [0.2e-3, 1e-3], [0.9e-3, 0.8e-3]];
    let mut positive = 0;
    for i in 0..200 {
        // Two perpendicular unit vectors.
        let (a, b) = (0.1 + 0.03 * f64::from(i), 0.2 + 0.07 * f64::from(i));
        let u = [a.cos() * b.cos(), a.sin() * b.cos(), b.sin()];
        let v = [-a.sin(), a.cos(), 0.0];
        let mut data = bent([[0.0; 3]; 6]);
        for node in &mut data.nodes {
            let l = [1.0 - node.iter().sum::<f64>(), node[0], node[1], node[2]];
            let [s, t] = [0, 1].map(|k| l.iter().zip(corners).map(|(l, corner)| l * corner[k]).sum::<f64>());
            *node = [0, 1, 2].map(|k| 1.0 + s * u[k] + t * v[k]);
        }
        positive += usize::from(determinant(&data.nodes, [0.25; 3]) > 0.0);
        assert!(matches!(Mesh::new(data), Err(MeshError::BadElement { .. })), "{i}");
    }
    assert!(positive > 50, "{positive}");
}

/// Elements with random middle nodes against the determinant at 2925 points each.
#[test]
fn elements_are_accepted_if_they_fold_nowhere() {
    const DIVISIONS: usize = 24;
    let grid = (0..=DIVISIONS).flat_map(|i| {
        (0..=DIVISIONS - i).flat_map(move |j| {
            (0..=DIVISIONS - i - j).map(move |k| [i, j, k].map(|n| n as f64 / DIVISIONS as f64))
        })
    });
    let grid: Vec<_> = grid.collect();
    let mut state = 1_u64;
    let mut random = || {
        // Linear congruential generator of Knuth's MMIX.
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
    };
    let (mut accepted, mut only_between_nodes) = (0, 0);
    for _ in 0..6000 {
        let size = 0.6 * (random() + 0.5);
        let data = bent(std::array::from_fn(|_| std::array::from_fn(|_| size * random())));
        let nodes = data.nodes.clone();
        let smallest = grid.iter().map(|&xi| determinant(&nodes, xi)).fold(f64::INFINITY, f64::min);
        if Mesh::new(data).is_ok() {
            accepted += 1;
            assert!(smallest > 0.0, "accepted with {smallest}: {nodes:?}");
        } else {
            // The smallest value can lie between the points of the grid.
            assert!(smallest < 0.01, "rejected with {smallest}: {nodes:?}");
            let at_nodes = Tet10::NODES.iter().map(|&xi| determinant(&nodes, xi));
            only_between_nodes += usize::from(at_nodes.fold(f64::INFINITY, f64::min) > 0.0);
        }
    }
    assert!(accepted > 1000 && only_between_nodes > 20, "{accepted} accepted, {only_between_nodes}");
}

/// Mid-edge nodes read in the wrong order give elements that fold over.
#[test]
fn swapped_mid_edge_nodes_are_rejected() {
    let mut data = quadratic();
    tet10(&mut data)[0].swap(8, 9);
    assert!(matches!(Mesh::new(data), Err(MeshError::BadElement { element: 101, .. })));
}

/// Nodes of the lower and of the upper element at the joint of [`linear`] or [`quadratic`]. Nodes at the same place have
/// the same position in both lists.
fn joint_nodes(mesh: &Mesh) -> [Vec<usize>; 2] {
    // Numbers inside the elements of the nodes 1, 2, 3, then of 6, 10, 9 between them.
    let at_joint: [&[usize]; 2] = match mesh.elements() {
        Elements::Tet4(_) => [&[1, 2, 3], &[0, 1, 2]],
        Elements::Tet10(_) => [&[1, 2, 3, 5, 9, 8], &[0, 1, 2, 4, 5, 6]],
    };
    [0, 1].map(|e| at_joint[e].iter().map(|&local| mesh.elements().nodes(e)[local]).collect())
}

/// The joint has the nodes 20, 30, 40, and with quadratic elements the middles 70, 110, 100 of its edges. Each gets one
/// more copy, everything else stays as it is.
#[test]
fn split_duplicates_the_nodes_of_a_joint() {
    for (mut data, tags) in
        [(linear(), &[20_u64, 30, 40][..]), (quadratic(), &[20_u64, 30, 40, 70, 110, 100][..])]
    {
        // One node of the joint and one beside it.
        data.node_sets.push(("mixed".into(), vec![3, 0]));
        let mesh = Mesh::new(data).expect("valid mesh");
        let split = mesh.split(&["joint"]).expect("internal surface");

        let old = mesh.nodes().len();
        assert_eq!(split.nodes().len(), old + tags.len());
        assert_eq!(split.nodes()[..old], *mesh.nodes(), "the existing nodes come first");
        assert_eq!(split.node_tags()[..old], *mesh.node_tags());
        let mut added = split.node_tags()[old..].to_vec();
        added.sort_unstable();
        let mut expected = tags.to_vec();
        expected.sort_unstable();
        assert_eq!(added, expected);

        // The same place and tag for both elements, but not the same node.
        let [lower, upper] = joint_nodes(&split);
        for ((&a, &b), &tag) in lower.iter().zip(&upper).zip(tags) {
            assert_ne!(a, b);
            assert_eq!([split.node_tags()[a], split.node_tags()[b]], [tag; 2]);
            assert_eq!(split.nodes()[a], split.nodes()[b]);
        }
        for e in 0..2 {
            let tags = |mesh: &Mesh| -> Vec<_> {
                mesh.elements().nodes(e).iter().map(|&n| mesh.node_tags()[n]).collect()
            };
            assert_eq!(tags(&split), tags(&mesh), "element {e}");
        }

        assert_eq!(split.element_tags(), mesh.element_tags());
        assert_eq!(split.element_regions(), mesh.element_regions());
        assert_eq!(split.regions(), mesh.regions());
        assert_eq!(
            split.surfaces(),
            mesh.surfaces(),
            "surfaces consist of element faces, which are the same"
        );
        let joint = split.surface("joint").expect("surface");
        assert_eq!(split.area_vector(joint), Some([0.5; 3]), "still seen from the region listed first");
        for region in split.regions() {
            assert_eq!(split.volume(region), mesh.volume(region));
        }

        // Tag 40 belongs to two nodes now, tag 10 to one.
        let nodes_with = |tags: &[u64]| -> Vec<usize> {
            (0..split.nodes().len()).filter(|&n| tags.contains(&split.node_tags()[n])).collect()
        };
        for (name, tags, count) in [("mixed", &[10_u64, 40][..], 3), ("tip", &[50][..], 1)] {
            let mut nodes = split.node_set(name).expect("node set").nodes().to_vec();
            nodes.sort_unstable();
            assert_eq!(nodes.len(), count);
            assert_eq!(nodes, nodes_with(tags), "{name}");
        }

        let is_split = |mesh: &Mesh, name: &str| mesh.is_split(mesh.surface(name).expect("existing surface"));
        assert!(is_split(&split, "joint") && !is_split(&split, "bottom"));
        assert!(!is_split(&mesh, "joint"), "the original stays as it was");
    }
}

#[test]
fn split_needs_internal_surfaces() {
    let mut data = linear();
    // Partly inside the body: nothing could flow through the rest of it.
    data.surfaces.push(("mixed".into(), Triangles::Tri3(vec![[1, 2, 3], [0, 1, 2]])));
    let mesh = Mesh::new(data).expect("valid mesh");
    assert_eq!(mesh.split(&[]), Ok(mesh.clone()));
    // Regions and node sets are not surfaces.
    for name in ["nowhere", "lower", "tip"] {
        assert_eq!(mesh.split(&["joint", name]), Err(MeshError::NoSuchSurface(name.into())));
    }
    for name in ["bottom", "mixed"] {
        assert_eq!(mesh.split(&["joint", name]), Err(MeshError::SplitAtBoundary(name.into())));
    }
}

#[test]
fn parts_are_joined() {
    for data in [linear(), quadratic()] {
        let mut above = data.clone();
        above.nodes.iter_mut().for_each(|x| x[2] += 5.0);
        above.regions = vec![("third".into(), vec![1]), ("fourth".into(), vec![0])];
        above.surfaces.truncate(1);
        above.surfaces[0].0 = "top".into();
        above.node_sets[0].0 = "above".into();
        let joined = MeshData::join([data.clone(), above.clone()]).expect("the same degree");
        let last = data.node_tags.iter().max().expect("nodes");
        let tags: Vec<_> = above.node_tags.iter().map(|tag| tag + last).collect();
        assert_eq!(joined.node_tags, [data.node_tags.clone(), tags].concat());
        assert_eq!(joined.element_tags, [101, 102, 203, 204]);
        let mesh = Mesh::new(joined).expect("valid mesh");
        let part = Mesh::new(above).expect("valid mesh");
        for (name, element) in [("lower", 0), ("upper", 1), ("fourth", 2), ("third", 3)] {
            assert_eq!(mesh.region(name).expect("region").elements(), [element]);
        }
        for surface in part.surfaces() {
            let found = mesh.surface(surface.name()).expect("surface");
            assert_eq!(mesh.area_vector(found), part.area_vector(surface));
        }
        let [node, expected] =
            [&mesh, &part].map(|mesh| mesh.nodes()[mesh.node_set("above").expect("a set").nodes()[0]]);
        assert_eq!(node, expected);
    }
    // Tags that start at zero stay different.
    let mut zero_based = linear();
    zero_based.node_tags = (0..zero_based.nodes.len() as u64).collect();
    zero_based.element_tags = vec![0, 1];
    let joined = MeshData::join([zero_based.clone(), zero_based]).expect("the same degree");
    assert!((0..joined.nodes.len() as u64).eq(joined.node_tags));
    assert_eq!(joined.element_tags, [0, 1, 2, 3]);
    // An index after the last node must not become a node of the next part.
    let count = linear().nodes.len();
    let change: [fn(&mut MeshData, usize); 3] = [
        |data, index| data.node_sets[0].1[0] = index,
        |data, index| match &mut data.surfaces[0].1 {
            Triangles::Tri3(all) => all[0][0] = index,
            Triangles::Tri6(all) => all[0][0] = index,
        },
        |data, index| match &mut data.elements {
            Elements::Tet4(all) => all[0][0] = index,
            Elements::Tet10(all) => all[0][0] = index,
        },
    ];
    for change in change {
        let mut wrong = linear();
        change(&mut wrong, count);
        let error = MeshData::join([wrong, linear()]).expect_err("an index of the next part");
        assert!(matches!(error, MeshError::IndexOutOfRange { index, .. } if index == count), "{error}");
    }
    assert_eq!(MeshData::join([linear(), quadratic()]), Err(MeshError::MixedParts));
    assert_eq!(MeshData::join([]), Err(MeshError::NoElements));
    // The same names twice.
    let twice = MeshData::join([linear(), linear()]).expect("the same degree");
    assert!(matches!(Mesh::new(twice), Err(MeshError::DuplicateName { .. })));
}

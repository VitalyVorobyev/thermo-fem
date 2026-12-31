//! Construction checks of the mesh on two tetrahedra that share a face.

use thermo_fem::element::GeometryError;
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

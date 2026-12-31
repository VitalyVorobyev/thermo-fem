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
        assert_eq!(mesh.area_vector(bottom), [0.0, 0.0, -0.5]);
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
        assert_eq!(mesh.area_vector(joint), [0.5 * sign; 3]);
    }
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
            MeshError::OverlappingElements { elements: [101, 102, 103] },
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
    // A third element, apart from the others, whose corner is the middle of edge 40-50.
    let hanging = node_of(|d| {
        let corner = d.nodes[13];
        let corners = [corner, [1.5, 0.5, 2.0], [0.5, 1.5, 2.0], [0.5, 0.5, 3.0]];
        let first = d.nodes.len();
        d.nodes.extend(&corners[1..]);
        for (a, b) in [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)] {
            d.nodes.push(std::array::from_fn(|k| 0.5 * (corners[a][k] + corners[b][k])));
        }
        d.node_tags.extend(300..309);
        let mut element = std::array::from_fn(|i| first + i - usize::from(i > 0));
        element[0] = 13;
        tet10(d).push(element);
        d.element_tags.push(103);
        d.regions[1].1.push(2);
    });
    assert_eq!(hanging, 140);
}

/// Mid-edge nodes read in the wrong order give elements that fold over.
#[test]
fn swapped_mid_edge_nodes_are_rejected() {
    let mut data = quadratic();
    tet10(&mut data)[0].swap(8, 9);
    assert!(matches!(Mesh::new(data), Err(MeshError::BadElement { element: 101, .. })));
}

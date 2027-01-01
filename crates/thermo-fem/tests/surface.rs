//! Input errors of fields on surfaces, on two tetrahedra that share a face.

use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::surface::{SurfaceError, SurfacePoint, SurfaceView};

const CENTRE: SurfacePoint = SurfacePoint { facet: 0, xi: [0.25, 0.25] };

/// Quadratic elements 101 and 102 share the face with the corner tags 20, 30 and 40. The node with index i has the tag `10 (i + 1)`. Nodes 0 to 4 are
/// corners. The node set `cover` has the name of a surface, and `tip` has not.
fn mesh() -> Mesh {
    let mut nodes = vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0; 3]];
    for [a, b] in [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3], [1, 4], [2, 4], [3, 4]] {
        nodes.push(std::array::from_fn(|d| 0.5 * (nodes[a][d] + nodes[b][d])));
    }
    let data = MeshData {
        node_tags: (1..=nodes.len() as u64).map(|i| 10 * i).collect(),
        nodes,
        elements: Elements::Tet10(vec![[0, 1, 2, 3, 5, 6, 7, 8, 9, 10], [1, 2, 3, 4, 6, 10, 9, 11, 12, 13]]),
        element_tags: vec![101, 102],
        regions: vec![("lower".into(), vec![0]), ("upper".into(), vec![1])],
        surfaces: vec![
            ("joint".into(), Triangles::Tri6(vec![[1, 2, 3, 6, 10, 9]])),
            ("cover".into(), Triangles::Tri6(vec![[0, 1, 2, 5, 6, 7], [0, 1, 3, 5, 9, 8]])),
        ],
        node_sets: vec![("tip".into(), vec![4]), ("cover".into(), vec![4])],
    };
    Mesh::new(data).expect("valid mesh")
}

/// Names of other groups and other spellings are no surfaces. A node set with the name of a surface does not hide it.
#[test]
fn names_must_be_those_of_surfaces() {
    let mesh = mesh();
    for name in ["nowhere", "lower", "tip", "Cover", ""] {
        assert_eq!(SurfaceView::new(&mesh, name).err(), Some(SurfaceError::Unknown(name.into())), "{name}");
    }
    for (name, facets) in [("joint", 1), ("cover", 2)] {
        let view = SurfaceView::new(&mesh, name).expect("surface");
        assert_eq!(view.samples().len(), 7 * facets, "{name}");
    }
}

/// The error repeats the point, also if it contains values that are not equal to themselves.
#[track_caller]
fn assert_outside<T: std::fmt::Debug>(result: Result<T, SurfaceError>, point: SurfacePoint) {
    match result {
        Err(SurfaceError::Outside { facet, xi }) => {
            assert_eq!((facet, xi.map(f64::to_bits)), (point.facet, point.xi.map(f64::to_bits)));
        }
        other => panic!("{point:?}: {other:?}"),
    }
}

/// Every method that takes a point checks it, on both sides.
#[test]
fn points_must_lie_in_a_facet() {
    let mesh = mesh();
    let (values, vectors) = (vec![1.0; mesh.nodes().len()], vec![[1.0; 3]; mesh.nodes().len()]);
    let cover = SurfaceView::new(&mesh, "cover").expect("surface");
    let joint = SurfaceView::new(&mesh, "joint").expect("surface");
    let opposite = joint.opposite().expect("surface inside the body");
    for (view, facets) in [(cover, 2), (joint, 1), (opposite, 1)] {
        let outside = [facets, usize::MAX].map(|facet| SurfacePoint { facet, ..CENTRE }).into_iter().chain(
            [
                [-1e-12, 0.5],
                [0.5, -1e-12],
                [0.5, 0.5 + 1e-12],
                [1.0 + 1e-12, 0.0],
                [0.0, 1.0 + 1e-12],
                [2.0, -1.5],
                [f64::NAN, 0.2],
                [0.2, f64::NAN],
                [f64::INFINITY, 0.2],
                [0.2, f64::NEG_INFINITY],
                [f64::INFINITY, f64::NEG_INFINITY],
            ]
            .map(|xi| SurfacePoint { facet: facets - 1, xi }),
        );
        for point in outside {
            assert_outside(view.position(point), point);
            assert_outside(view.normal(point), point);
            assert_outside(view.value(&values, point), point);
            assert_outside(view.vector(&vectors, point), point);
        }
        // Corners and edges belong to the facet.
        let rounded = 1.0 - 0.9 - 0.1;
        assert!(rounded < 0.0, "{rounded}");
        for xi in [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.3],
            [0.3, 0.0],
            [0.3, 1.0 - 0.3],
            [0.1, 1.0 - 0.1],
            [0.9, rounded],
            [rounded, 0.9],
            [0.5, 0.5 + f64::EPSILON],
        ] {
            let point = SurfacePoint { facet: facets - 1, xi };
            let value = view.value(&values, point).expect("point of the facet");
            assert!((value - 1.0).abs() < 1e-12, "{point:?}: {value}");
        }
    }
}

/// One value for each node of the mesh, not of the surface.
#[test]
fn fields_need_a_value_for_every_node() {
    let mesh = mesh();
    let view = SurfaceView::new(&mesh, "cover").expect("surface");
    let expected = mesh.nodes().len();
    for found in [0, view.nodal_weights().len(), expected - 1, expected + 1] {
        let error = Some(SurfaceError::Size { expected, found });
        let (values, vectors) = (vec![1.0; found], vec![[1.0; 3]; found]);
        assert_eq!(view.value(&values, CENTRE).err(), error);
        assert_eq!(view.vector(&vectors, CENTRE).err(), error);
        assert_eq!(view.mean(&values).err(), error);
        assert_eq!(view.rigid_fit(&vectors).err(), error);
    }
}

/// Integrals use all nodes of the surface, and a value at a point those of its facet. A value there that is not finite is an error with the tag of
/// the node, also at the corners, whose weight in the mean value is zero. Values elsewhere are not used and do not matter, as in the unsolved part of
/// a model.
#[test]
fn values_must_be_finite_where_they_are_used() {
    let mesh = mesh();
    let count = mesh.nodes().len();
    let view = SurfaceView::new(&mesh, "cover").expect("surface");
    let surface = mesh.surface("cover").expect("surface");
    let facet_nodes: Vec<Vec<usize>> =
        surface.facets().iter().map(|facet| mesh.face_nodes(facet.face).collect()).collect();
    for node in 0..count {
        let error = SurfaceError::NotFinite(10 * (node as u64 + 1));
        let on_surface = facet_nodes.iter().any(|nodes| nodes.contains(&node));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut values = vec![2.0; count];
            values[node] = bad;
            match view.mean(&values) {
                Ok(mean) => assert!(!on_surface && (mean - 2.0).abs() < 1e-12, "node {node}: {mean}"),
                Err(found) => assert!(on_surface && found == error, "node {node}: {found:?}"),
            }
            for (facet, nodes) in facet_nodes.iter().enumerate() {
                // At the first corner, the shape functions of all other nodes are zero.
                for xi in [CENTRE.xi, [0.0, 0.0]] {
                    match view.value(&values, SurfacePoint { facet, xi }) {
                        Ok(value) => assert!(!nodes.contains(&node) && (value - 2.0).abs() < 1e-12),
                        Err(found) => assert!(nodes.contains(&node) && found == error, "{node}: {found:?}"),
                    }
                }
            }
            for component in 0..3 {
                let mut vectors = vec![[2.0; 3]; count];
                vectors[node][component] = bad;
                match view.rigid_fit(&vectors) {
                    Ok(fit) => assert!(!on_surface && fit.residual < 1e-12, "node {node}: {fit:?}"),
                    Err(found) => assert!(on_surface && found == error, "node {node}: {found:?}"),
                }
                let found = view.vector(&vectors, CENTRE);
                let expected = if facet_nodes[0].contains(&node) { Err(error.clone()) } else { Ok(()) };
                assert_eq!(found.map(|_| ()), expected, "node {node}");
            }
        }
    }
}

/// A cut through one region has no first side. The same triangle between two regions has one.
#[test]
fn sides_need_different_regions() {
    let mut data = MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0; 3]],
        node_tags: vec![10, 20, 30, 40, 50],
        elements: Elements::Tet4(vec![[0, 1, 2, 3], [1, 2, 3, 4]]),
        element_tags: vec![101, 102],
        regions: vec![("body".into(), vec![0, 1])],
        surfaces: vec![("cut".into(), Triangles::Tri3(vec![[1, 2, 3]]))],
        node_sets: Vec::new(),
    };
    let mesh = Mesh::new(data.clone()).expect("valid mesh");
    assert_eq!(SurfaceView::new(&mesh, "cut").err(), Some(SurfaceError::NoSides("cut".into())));
    data.regions = vec![("lower".into(), vec![0]), ("upper".into(), vec![1])];
    let mesh = Mesh::new(data).expect("valid mesh");
    assert!(SurfaceView::new(&mesh, "cut").is_ok());
}

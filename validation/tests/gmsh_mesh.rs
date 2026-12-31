//! Reads the committed Gmsh mesh of the freely expanding block (100 x 20 x 20 mm, Tet10).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use thermo_fem::mesh::{Elements, Mesh, MeshError};
use thermo_fem_io::{MshError, parse_msh, read_msh};
use validation::{read_nodal, reference_path};

const CASE: &str = "free_gradient_block";
/// Corners joined by the mid-edge nodes 4 to 9, from `docs/CONVENTIONS.md`.
const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];

fn mesh() -> Mesh {
    read_msh(reference_path(CASE, "mesh.msh")).expect("reference mesh")
}

fn data_path(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(file)
}

fn quadratic(mesh: &Mesh) -> &[[usize; 10]] {
    match mesh.elements() {
        Elements::Tet10(elements) => elements,
        Elements::Tet4(_) => panic!("quadratic mesh expected"),
    }
}

#[test]
fn geometry_and_groups_are_those_of_the_block() {
    let mesh = mesh();
    let close = |actual: f64, expected: f64, scale: f64| {
        assert!((actual - expected).abs() <= 1e-12 * scale, "{actual:e} is not {expected:e}");
    };
    close(mesh.volume(mesh.region("body").expect("region")), 4e-5, 4e-5);
    for (name, normal) in [("cold", -1.0), ("hot", 1.0)] {
        let surface = mesh.surface(name).expect("surface");
        close(mesh.area(surface), 4e-4, 4e-4);
        for (component, expected) in
            mesh.area_vector(surface).expect("outer surface").into_iter().zip([normal * 4e-4, 0.0, 0.0])
        {
            close(component, expected, 4e-4);
        }
    }
    for (name, position) in [("p_origin", [0.0; 3]), ("p_y", [0.0, 0.02, 0.0]), ("p_z", [0.0, 0.0, 0.02])] {
        let nodes = mesh.node_set(name).expect("node set").nodes();
        assert_eq!(nodes.iter().map(|&n| mesh.nodes()[n]).collect::<Vec<_>>(), [position]);
    }
}

/// CalculiX got its nodes through Gmsh's own `.inp` export and wrote them in single precision.
#[test]
fn nodes_agree_with_the_calculix_result_by_tag() {
    let mesh = mesh();
    let positions: HashMap<_, _> = mesh.node_tags().iter().zip(mesh.nodes()).collect();
    let records = read_nodal(CASE).expect("reference data");
    assert_eq!(records.len(), positions.len());
    for record in records {
        for (ours, theirs) in positions[&record.node].iter().zip(record.position) {
            assert!((ours - theirs).abs() < 1e-8, "node {}", record.node);
        }
    }
}

/// The block has flat faces, so all elements are straight and mid-edge nodes are edge midpoints.
#[test]
fn mid_edge_nodes_are_edge_midpoints() {
    let mesh = mesh();
    for element in quadratic(&mesh) {
        for (edge, &mid) in EDGES.iter().zip(&element[4..]) {
            let [a, b] = edge.map(|c| mesh.nodes()[element[c]]);
            for d in 0..3 {
                assert!((mesh.nodes()[mid][d] - 0.5 * (a[d] + b[d])).abs() < 1e-12);
            }
        }
    }
}

/// Exchanging the last two mid-edge nodes, which is the difference between the Gmsh and VTK orders,
/// moves a point by 2 L3 (L1 - L2) (x2 - x1). In reference coordinates this gives
/// det J = det J₀ (1 - 4 L3), which is -3 det J₀ at node 3 for every straight element. So one wrong
/// element is enough for the mesh to be rejected.
#[test]
fn swapped_mid_edge_nodes_are_rejected_in_every_element() {
    let text = std::fs::read_to_string(reference_path(CASE, "mesh.msh")).expect("reference mesh");
    let tetrahedra = text.find("\n3 1 11 ").expect("block of quadratic tetrahedra") + 1;
    let (before, block) = text.split_at(tetrahedra);
    let lines: Vec<&str> = block.lines().collect();
    let count = quadratic(&mesh()).len();
    for swapped in 1..=count {
        let mut fields: Vec<_> = lines[swapped].split_whitespace().collect();
        assert_eq!(fields.len(), 11);
        fields.swap(9, 10);
        let line = fields.join(" ");
        let mut changed = lines.clone();
        changed[swapped] = &line;
        match parse_msh(format!("{before}{}\n", changed.join("\n")).as_bytes()) {
            Err(MshError::Mesh(MeshError::BadElement { element, .. })) => {
                assert_eq!(element.to_string(), fields[0]);
            }
            other => panic!("element {} accepted: {:?}", fields[0], other.err()),
        }
    }
}

/// Two volumes in one region, two geometric surfaces in each named surface, one of them between the
/// regions, a named curve of two pieces, and parametric coordinates in the file.
#[test]
fn groups_can_span_several_geometric_entities() {
    let mesh = read_msh(data_path("two_parts.msh")).expect("valid file");
    let close = |actual: f64, expected: f64| {
        assert!((actual - expected).abs() <= 1e-12, "{actual:e} is not {expected:e}");
    };
    for (name, volume, [low, high]) in [("base", 2.0, [0.0, 1.0]), ("cover", 1.0, [1.0, 1.5])] {
        let region = mesh.region(name).expect("region");
        close(mesh.volume(region), volume);
        // The volume alone would not show elements assigned to the wrong region.
        for &n in region.elements().iter().flat_map(|&e| mesh.elements().nodes(e)) {
            let z = mesh.nodes()[n][2];
            assert!(z >= low - 1e-12 && z <= high + 1e-12, "{name}: node at z = {z}");
        }
    }
    for (name, normal, internal) in [("bottom", -2.0, false), ("joint", 2.0, true)] {
        let surface = mesh.surface(name).expect("surface");
        close(mesh.area(surface), 2.0);
        // The base comes first in the file, so the normal of the joint points up into the cover.
        for (component, expected) in
            mesh.area_vector(surface).expect("two sides").into_iter().zip([0.0, 0.0, normal])
        {
            close(component, expected);
        }
        assert!(surface.facets().iter().all(|f| f.opposite.is_some() == internal));
    }
    let on_edge = |n: &usize| mesh.nodes()[*n][1].abs() < 1e-12 && mesh.nodes()[*n][2].abs() < 1e-12;
    let mut edge = mesh.node_set("edge").expect("node set").nodes().to_vec();
    edge.sort_unstable();
    assert_eq!(edge, (0..mesh.nodes().len()).filter(on_edge).collect::<Vec<_>>());
}

/// `free_gradient_block_binary.msh` is the reference mesh converted by Gmsh itself:
/// `gmsh mesh.msh -save -bin -format msh41`.
#[test]
fn binary_and_ascii_files_give_the_same_mesh() {
    let binary = read_msh(data_path("free_gradient_block_binary.msh")).expect("binary mesh");
    let ascii = mesh();
    assert_eq!(binary.node_tags(), ascii.node_tags());
    assert_eq!(binary, ascii);
}

#[test]
fn a_missing_file_is_named() {
    let error = read_msh("no/such/file.msh").expect_err("missing file").to_string();
    assert!(error.starts_with("cannot read no/such/file.msh: "), "{error}");
}

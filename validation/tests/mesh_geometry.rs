//! Volumes, areas and normals of meshes against exact geometry.

use std::f64::consts::PI;

use thermo_fem::mesh::{Elements, Mesh, MeshData, MeshError};
use validation::meshes::{Degree, ball, block, elliptic_plate, hollow_cylinder, tapered_cylinder};

#[track_caller]
fn assert_close(actual: f64, expected: f64, scale: f64) {
    assert!((actual - expected).abs() <= 1e-12 * scale, "{actual:e} is not {expected:e}");
}

/// Distortion moves nodes inside the block and its faces only, so volume, areas and normals are exact.
#[test]
fn distorted_block_has_exact_volume_areas_and_outward_normals() {
    let size = [0.1, 0.02, 0.03];
    let volume = size[0] * size[1] * size[2];
    for degree in [Degree::Linear, Degree::Quadratic] {
        let mesh = Mesh::new(block(degree, size, [7, 4, 5], 0.15)).expect("valid mesh");
        assert_close(mesh.volume(mesh.region("body").expect("region")), volume, volume);
        for (axis, names) in [["x0", "x1"], ["y0", "y1"], ["z0", "z1"]].into_iter().enumerate() {
            let area = volume / size[axis];
            for (name, sign) in names.into_iter().zip([-1.0, 1.0]) {
                let surface = mesh.surface(name).expect("surface");
                assert_close(mesh.area(surface), area, area);
                for (d, component) in mesh.area_vector(surface).expect("one side").into_iter().enumerate() {
                    assert_close(component, if d == axis { sign * area } else { 0.0 }, area);
                }
            }
        }
    }
}

/// Without distortion the check above would not see a mapping that ignores the node positions.
#[test]
fn distortion_moves_interior_nodes() {
    let nodes = |distortion| block(Degree::Linear, [1.0; 3], [3; 3], distortion).nodes;
    let moved = nodes(0.0).iter().zip(nodes(0.15)).filter(|(a, b)| **a != *b).count();
    // All but the eight corners of the block have at least one free direction.
    assert_eq!(moved, 4 * 4 * 4 - 8);
}

/// Volume and area of a ball with mid-edge nodes on the sphere converge with order 4, one more than
/// the interpolation error of the surface suggests: for a triangle with corners x_i on the unit
/// sphere, |Σ L_i x_i|² = 1 - Σ L_a L_b l_ab², and moving the mid-edge nodes onto the sphere cancels
/// exactly this h² term without leaving one of order h³. So r - 1 = O(h⁴) on the whole face,
/// V_h - V ≈ ∮ (r - 1) dA and A_h - A ≈ 2 ∮ (r - 1) dA.
///
/// Linear elements inscribe a polyhedron, whose error is of order h².
#[test]
fn ball_volume_and_area_converge() {
    for (degree, order) in [(Degree::Linear, 2.0), (Degree::Quadratic, 4.0)] {
        let errors: Vec<[f64; 2]> = (1..=4)
            .map(|level| {
                let mesh = Mesh::new(ball(degree, level)).expect("valid mesh");
                let surface = mesh.surface("sphere").expect("surface");
                // The normals of a closed surface cancel.
                for component in mesh.area_vector(surface).expect("one side") {
                    assert_close(component, 0.0, 4.0 * PI);
                }
                let volume = mesh.volume(mesh.region("ball").expect("region"));
                [1.0 - volume / (4.0 * PI / 3.0), 1.0 - mesh.area(surface) / (4.0 * PI)]
            })
            .collect();
        let orders: Vec<_> = errors.windows(2).map(|e| [0, 1].map(|q| (e[0][q] / e[1][q]).log2())).collect();
        println!("{degree:?}: relative errors {errors:?}, orders {orders:.3?}");
        for observed in orders[orders.len() - 1] {
            assert!((observed - order).abs() < 0.15, "{degree:?}: orders {orders:?}");
        }
    }
}

/// Volumes, flat areas and points of curved bodies. Straight pieces in the section of the tapered body are `r = r₀ + m z`, and the spheres of radius R are cut by planes
/// through horizontal circles, so that the volume below a surface is `∫ r² dz` times π/4 for a quarter:
///
/// ```text
/// inside:   ∫ (1 - z²) dz from 0 to √½, and ½ (1.79 - √½)
/// outside:  ∫ (1.96 - z²) dz from 0 to 0.7, (r₁² + r₁ + 1) / 3 (1.39 - 0.7) with r₁ = 1.4 cos 30°, and 1.79 - 1.39
/// ```
///
/// Every face lies on a smooth piece of the surface, and the position of its nodes is exact, so the error of volumes has order 3 at least.
#[test]
fn curved_bodies_have_the_right_volume_and_faces() {
    let below = |radius: f64, z: f64| radius * radius * z - z.powi(3) / 3.0;
    let half = 0.5_f64.sqrt();
    let r = 1.4 * 0.75_f64.sqrt();
    let inside = below(1.0, half) + 0.5 * (1.79 - half);
    let outside = below(1.4, 0.7) + (r * r + r + 1.0) / 3.0 * 0.69 + 0.4;
    /// Name, mesh, volume, and flat faces with their areas.
    type Body = (&'static str, fn(usize) -> MeshData, f64, [(&'static str, f64); 2]);
    let quarter = 0.25 * PI;
    let bodies: [Body; 3] = [
        (
            "cylinder",
            |n| hollow_cylinder(Degree::Quadratic, [0.5, 1.5], 0.4, [n, 2 * n, 1]),
            quarter * 2.0 * 0.4,
            [("x0", 0.4), ("top", quarter * 2.0)],
        ),
        (
            "plate",
            |n| elliptic_plate(Degree::Quadratic, [n, 2 * n, 2], 3.0),
            quarter * (3.25 * 2.75 - 2.0) * 0.6,
            [("x0", 1.75 * 0.6), ("y0", 1.25 * 0.6)],
        ),
        (
            "tapered",
            |n| tapered_cylinder(Degree::Quadratic, [n, 2 * n, n], 3.0),
            quarter * (outside - inside),
            [("top", quarter * 0.5), ("bottom", quarter * 0.96)],
        ),
    ];
    for (name, body, volume, areas) in bodies {
        let errors = [2, 4].map(|n| {
            let mesh = Mesh::new(body(n)).expect("valid mesh");
            let area_errors = areas
                .map(|(face, area)| (mesh.area(mesh.surface(face).expect("surface")) / area - 1.0).abs());
            let volume = mesh.volume(mesh.region("body").expect("region")) / volume - 1.0;
            area_errors.into_iter().fold(volume.abs(), f64::max)
        });
        println!("{name}: relative errors {errors:?}");
        assert!(errors[1] < 1e-3 && errors[1] < errors[0] / 2.0_f64.powf(2.85), "{name}: {errors:?}");
    }

    let plate = elliptic_plate(Degree::Quadratic, [2, 3, 2], 3.0);
    let (_, rim) = plate.node_sets.iter().find(|(name, _)| name == "rim").expect("node set");
    assert_eq!(rim.len(), 7, "corners and middles of three edges");
    for x in rim.iter().map(|&n| plate.nodes[n]) {
        assert_close((x[0] / 3.25).powi(2) + (x[1] / 2.75).powi(2), 1.0, 1.0);
        assert_close(x[2], 0.3, 1.0);
    }
}

/// Two blocks of unit cells with separate nodes; the second is a single cell with its corner at `offset`.
fn two_blocks(cells: usize, offset: f64) -> MeshData {
    let mut data = block(Degree::Linear, [cells as f64; 3], [cells; 3], 0.0);
    let other = block(Degree::Linear, [1.0; 3], [1; 3], 0.0);
    let (nodes, elements) = (data.nodes.len(), data.elements.len());
    data.nodes.extend(other.nodes.iter().map(|x| x.map(|v| v + offset)));
    data.node_tags.extend(other.node_tags.iter().map(|t| t + nodes as u64));
    data.element_tags.extend(other.element_tags.iter().map(|t| t + elements as u64));
    data.regions.push(("inclusion".into(), (elements..elements + other.elements.len()).collect()));
    match (&mut data.elements, other.elements) {
        (Elements::Tet4(all), Elements::Tet4(new)) => all.extend(new.iter().map(|e| e.map(|n| n + nodes))),
        _ => unreachable!("both blocks are linear"),
    }
    data
}

/// An inclusion inside a block that was not cut out, and blocks that touch at one corner. The offsets
/// just inside the tolerance of 1e-6 place the nodes of a pair in different cells of the search grid.
#[test]
fn separate_parts_with_nodes_at_the_same_place_are_rejected() {
    for (cells, offset) in [(3, 1.0), (1, 1.0), (1, 1.0 + 5e-7), (1, 1.0 - 5e-7), (3, 1.0 - 5e-7)] {
        let result = Mesh::new(two_blocks(cells, offset));
        assert!(matches!(result, Err(MeshError::CoincidentNodes { .. })), "{cells} {offset}: {result:?}");
    }
    // A gap far below the element size is still a gap.
    assert!(Mesh::new(two_blocks(1, 1.0 + 1e-5)).is_ok());
}

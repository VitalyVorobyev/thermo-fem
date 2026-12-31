//! Volumes, areas and normals of meshes against exact geometry.

use std::f64::consts::PI;

use thermo_fem::mesh::Mesh;
use validation::meshes::{Degree, ball, block};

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

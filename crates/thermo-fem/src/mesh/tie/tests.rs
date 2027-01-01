//! Plane geometry and small systems behind ties, against hand calculations.

use super::weights::{linear_weights, solve};
use super::{clip, interpolate, locate, signed_area};
use crate::element::{ReferenceElement, Tri6};

/// Area by the shoelace formula, positive if the polygon runs counterclockwise.
fn area(polygon: &[[f64; 2]]) -> f64 {
    let next = polygon.iter().cycle().skip(1);
    polygon.iter().zip(next).map(|(a, b)| 0.5 * (a[0] * b[1] - a[1] * b[0])).sum()
}

#[test]
fn common_parts_of_triangles() {
    let triangle = [[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]];
    let cases = [
        // The same one, one inside, one around it, and one that shares an edge from outside.
        (triangle, 8.0),
        ([[1.0, 1.0], [2.0, 1.0], [1.0, 2.0]], 0.5),
        ([[-10.0, -10.0], [30.0, -10.0], [-10.0, 30.0]], 8.0),
        ([[4.0, 0.0], [0.0, 0.0], [0.0, -4.0]], 0.0),
        // Apart.
        ([[5.0, 5.0], [6.0, 5.0], [5.0, 6.0]], 0.0),
        // A star: the corners of the first one are cut off by triangles of 1/9 of its area.
        ([[8.0 / 3.0, 8.0 / 3.0], [-4.0 / 3.0, 8.0 / 3.0], [8.0 / 3.0, -4.0 / 3.0]], 8.0 * 6.0 / 9.0),
    ];
    for (other, expected) in cases {
        let common = clip(&triangle, &other);
        let found = if common.len() < 3 { 0.0 } else { area(&common) };
        assert!((found - expected).abs() < 1e-14 * 8.0, "{other:?}: {found}, not {expected}");
    }
    assert_eq!(signed_area(&triangle), 8.0);
}

#[test]
fn weights_extrapolate_linear_functions() {
    let linear = |x: [f64; 2]| 3.0 - 2.0 * x[0] + 0.7 * x[1];
    for points in [
        vec![[1.0, 0.0], [1.0, 1.0], [2.0, 0.5]],
        vec![[1.0, 0.0], [1.1, 1.0], [2.0, 0.5], [0.3, 1.7], [-1.0, 0.4]],
    ] {
        let (weights, is_linear) = linear_weights(&points, 0.05);
        assert!(is_linear);
        let value: f64 = weights.iter().zip(&points).map(|(w, x)| w * linear(*x)).sum();
        assert!((value - linear([0.0; 2])).abs() < 1e-14, "{value}");
    }
    // From a line beside the origin, only constants and functions along the line are known.
    let (weights, is_linear) = linear_weights(&[[1.0, 1.0], [1.0, 2.0], [1.0, 4.0]], 0.05);
    assert!(!is_linear);
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    let along: f64 = weights.iter().zip([1.0, 2.0, 4.0]).map(|(w, y)| w * y).sum();
    assert!(along.abs() < 1e-14, "{along}");
    assert_eq!(linear_weights(&[[0.5, 0.5]], 0.05), (vec![1.0], false));
}

/// Points of a curved face are found again from their projection.
#[test]
fn points_of_curved_faces_are_located() {
    let mut x = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, -0.06, 0.1],
        [0.54, 0.52, 0.1],
        [0.02, 0.5, -0.05],
    ];
    let flat = |x: [f64; 3]| [x[0], x[1]];
    for xi in [[0.0, 0.0], [0.2, 0.3], [0.05, 0.9], [0.5, 0.0], [1.0 / 3.0; 2]] {
        let target = flat(interpolate(&x, &Tri6::values(xi)));
        let found = locate::<Tri6, 6>(&x, &flat, target).expect("a moderately curved face");
        assert!((0..2).all(|d| (found[d] - xi[d]).abs() < 1e-14), "{xi:?}: {found:?}");
    }
    // Folded so far that the projection has no inverse.
    x[3] = [0.5, 3.0, 0.0];
    let found = locate::<Tri6, 6>(&x, &flat, [0.5, -3.0]);
    assert!(found.is_none_or(|xi| !(0.0..=1.0).contains(&xi[0]) || !(0.0..=1.0).contains(&xi[1])));
}

#[test]
fn small_systems_are_solved_with_pivoting() {
    // x = 1, y = -2, z = 3, and the first pivot is zero.
    let mut system = vec![vec![0.0, 1.0, 1.0, 1.0], vec![2.0, 0.0, 1.0, 5.0], vec![1.0, 1.0, 0.0, -1.0]];
    let solution = solve(&mut system).expect("regular");
    assert!(solution.iter().zip([1.0, -2.0, 3.0]).all(|(x, y)| (x - y).abs() < 1e-15), "{solution:?}");
    assert_eq!(solve(&mut [vec![1.0, 2.0, 1.0], vec![2.0, 4.0, 2.0]]), None);
    assert_eq!(solve(&mut []), Some(Vec::new()));
}

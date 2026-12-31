//! Quadrature of high degree on the tetrahedron, to measure errors more finely than the elements integrate.

use thermo_fem::element::quadrature::QuadraturePoint;
use thermo_fem::element::{ReferenceElement, Tet4, Tet10, map_volume};
use thermo_fem::mesh::{Elements, Mesh};

/// Degree of the rule in [`l2_error`]: the square of the leading error of a quadratic element has degree 6.
const ERROR_DEGREE: usize = 7;

/// Rule on the reference tetrahedron that is exact for every polynomial up to the total `degree`, with positive
/// weights and interior points.
///
/// The map `ξ = (u, v (1 - u), w (1 - u) (1 - v))` from the unit cube has the determinant `(1 - u)² (1 - v)`. It
/// turns a polynomial of degree `p` into one of degree at most `p + 2` in each of `u`, `v` and `w`, which the Gauss
/// rule with `n` points per direction integrates exactly if `2 n - 1 ≥ p + 2`.
pub fn tetrahedron(degree: usize) -> Vec<QuadraturePoint<3>> {
    let line = gauss_legendre(degree / 2 + 2);
    let mut points = Vec::with_capacity(line.len().pow(3));
    for &(u, weight_u) in &line {
        for &(v, weight_v) in &line {
            for &(w, weight_w) in &line {
                let determinant = (1.0 - u).powi(2) * (1.0 - v);
                points.push(QuadraturePoint {
                    xi: [u, v * (1.0 - u), w * (1.0 - u) * (1.0 - v)],
                    weight: weight_u * weight_v * weight_w * determinant,
                });
            }
        }
    }
    points
}

/// Points and weights of the Gauss-Legendre rule with `n` points on [0, 1], exact up to degree `2 n - 1`.
///
/// The points are the roots `x` of the Legendre polynomial `P_n`, moved from [-1, 1], with the weights
/// `2 / ((1 - x²) P_n'(x)²)`, halved for the shorter interval.
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    // P_n and its derivative from the recurrence (j + 1) P_{j+1} = (2 j + 1) x P_j - j P_{j-1}.
    let legendre = |x: f64| {
        let (mut previous, mut current) = (1.0, x);
        for j in 1..n {
            let j = j as f64;
            (previous, current) = (current, ((2.0 * j + 1.0) * x * current - j * previous) / (j + 1.0));
        }
        (current, n as f64 * (x * current - previous) / (x * x - 1.0))
    };
    (0..n)
        .map(|i| {
            // Newton's method converges quadratically from this estimate, so ten steps are more than enough.
            let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            for _ in 0..10 {
                let (value, slope) = legendre(x);
                x -= value / slope;
            }
            let slope = legendre(x).1;
            (0.5 * (1.0 + x), 1.0 / ((1.0 - x * x) * slope * slope))
        })
        .collect()
}

/// `(∫ (T_h - T)² dV)^½` over the mesh, for the field `T_h` with the given `values` at the nodes and the exact
/// field `T`.
///
/// # Panics
/// If `values` does not have one entry per node.
pub fn l2_error(mesh: &Mesh, values: &[f64], exact: impl Fn([f64; 3]) -> f64) -> f64 {
    l2_error_by_region(mesh, values, |_, x| exact(x))
}

/// Like [`l2_error`], for an exact field that also depends on the index of the region. A field that jumps between two
/// regions needs this, because the elements at a curved surface contain points on its other side.
///
/// # Panics
/// If `values` does not have one entry per node.
pub fn l2_error_by_region(mesh: &Mesh, values: &[f64], exact: impl Fn(usize, [f64; 3]) -> f64) -> f64 {
    assert_eq!(values.len(), mesh.nodes().len(), "one value per node");
    match mesh.elements() {
        Elements::Tet4(elements) => squared_error::<Tet4, 4>(mesh, elements, values, exact),
        Elements::Tet10(elements) => squared_error::<Tet10, 10>(mesh, elements, values, exact),
    }
    .sqrt()
}

fn squared_error<E: ReferenceElement<3, N>, const N: usize>(
    mesh: &Mesh,
    elements: &[[usize; N]],
    values: &[f64],
    exact: impl Fn(usize, [f64; 3]) -> f64,
) -> f64 {
    let rule: Vec<_> = tetrahedron(ERROR_DEGREE).into_iter().map(|p| (p, E::values(p.xi))).collect();
    let mut sum = 0.0;
    for (nodes, &region) in elements.iter().zip(mesh.element_regions()) {
        let corners = nodes.map(|n| mesh.nodes()[n]);
        for (point, shape) in &rule {
            let map = map_volume::<E, N>(&corners, point.xi).expect("elements of a checked mesh");
            let x = std::array::from_fn(|d| shape.iter().zip(&corners).map(|(n, x)| n * x[d]).sum());
            let value: f64 = shape.iter().zip(nodes).map(|(shape, &n)| shape * values[n]).sum();
            sum += point.weight * map.determinant * (value - exact(region, x)).powi(2);
        }
    }
    sum
}

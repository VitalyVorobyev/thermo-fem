//! Shape functions on the reference triangle and tetrahedron.

/// Shape functions of an element with `N` nodes on the reference simplex of dimension `DIM`:
/// all coordinates non-negative with a sum of at most one.
pub trait ReferenceElement<const DIM: usize, const N: usize> {
    /// Reference coordinates of the nodes.
    const NODES: [[f64; DIM]; N];

    /// Values of the shape functions at `xi`.
    fn values(xi: [f64; DIM]) -> [f64; N];

    /// Derivatives of the shape functions with respect to the reference coordinates at `xi`.
    fn gradients(xi: [f64; DIM]) -> [[f64; DIM]; N];
}

/// Linear tetrahedron.
#[derive(Debug, Clone, Copy)]
pub struct Tet4;

/// Quadratic tetrahedron; mid-edge nodes 4 to 9 lie on edges 0-1, 1-2, 0-2, 0-3, 1-3, 2-3.
#[derive(Debug, Clone, Copy)]
pub struct Tet10;

/// Linear triangle.
#[derive(Debug, Clone, Copy)]
pub struct Tri3;

/// Quadratic triangle; mid-edge nodes 3 to 5 lie on edges 0-1, 1-2, 0-2.
#[derive(Debug, Clone, Copy)]
pub struct Tri6;

/// Nodes of each [`Tet4`] face in [`Tri3`] order; the right-hand normal points out of the element.
pub const TET4_FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];

/// Nodes of each [`Tet10`] face in [`Tri6`] order; the right-hand normal points out of the element.
pub const TET10_FACES: [[usize; 6]; 4] =
    [[0, 2, 1, 6, 5, 4], [0, 1, 3, 4, 8, 7], [1, 2, 3, 5, 9, 8], [0, 3, 2, 7, 9, 6]];

/// Corners joined by each mid-edge node, in node order.
pub(crate) const TET_EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];
const TRI_EDGES: [[usize; 2]; 3] = [[0, 1], [1, 2], [0, 2]];

/// Barycentric coordinate of corner `i`: `λ_0 = 1 - Σ ξ`, `λ_i = ξ_{i-1}`.
fn barycentric<const DIM: usize>(xi: [f64; DIM], i: usize) -> f64 {
    if i == 0 { 1.0 - xi.iter().sum::<f64>() } else { xi[i - 1] }
}

/// Derivative of `λ_i` with respect to `ξ_d`.
fn barycentric_slope(i: usize, d: usize) -> f64 {
    if i == 0 {
        -1.0
    } else if i == d + 1 {
        1.0
    } else {
        0.0
    }
}

/// Corners `λ_i (2 λ_i - 1)`, mid-edge nodes `4 λ_a λ_b`.
fn quadratic_values<const DIM: usize, const N: usize>(xi: [f64; DIM], edges: &[[usize; 2]]) -> [f64; N] {
    let l = |i| barycentric(xi, i);
    std::array::from_fn(|n| match n.checked_sub(DIM + 1) {
        None => l(n) * (2.0 * l(n) - 1.0),
        Some(e) => 4.0 * l(edges[e][0]) * l(edges[e][1]),
    })
}

fn quadratic_gradients<const DIM: usize, const N: usize>(
    xi: [f64; DIM],
    edges: &[[usize; 2]],
) -> [[f64; DIM]; N] {
    let l = |i| barycentric(xi, i);
    std::array::from_fn(|n| {
        std::array::from_fn(|d| match n.checked_sub(DIM + 1) {
            None => (4.0 * l(n) - 1.0) * barycentric_slope(n, d),
            Some(e) => {
                let [a, b] = edges[e];
                4.0 * (barycentric_slope(a, d) * l(b) + l(a) * barycentric_slope(b, d))
            }
        })
    })
}

macro_rules! linear_element {
    ($element:ty, $dim:literal, $nodes:literal, $coordinates:expr) => {
        impl ReferenceElement<$dim, $nodes> for $element {
            const NODES: [[f64; $dim]; $nodes] = $coordinates;

            fn values(xi: [f64; $dim]) -> [f64; $nodes] {
                std::array::from_fn(|n| barycentric(xi, n))
            }

            fn gradients(_: [f64; $dim]) -> [[f64; $dim]; $nodes] {
                std::array::from_fn(|n| std::array::from_fn(|d| barycentric_slope(n, d)))
            }
        }
    };
}

macro_rules! quadratic_element {
    ($element:ty, $dim:literal, $nodes:literal, $edges:expr, $coordinates:expr) => {
        impl ReferenceElement<$dim, $nodes> for $element {
            const NODES: [[f64; $dim]; $nodes] = $coordinates;

            fn values(xi: [f64; $dim]) -> [f64; $nodes] {
                quadratic_values(xi, &$edges)
            }

            fn gradients(xi: [f64; $dim]) -> [[f64; $dim]; $nodes] {
                quadratic_gradients(xi, &$edges)
            }
        }
    };
}

linear_element!(Tri3, 2, 3, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
linear_element!(Tet4, 3, 4, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
quadratic_element!(
    Tri6,
    2,
    6,
    TRI_EDGES,
    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]
);
quadratic_element!(
    Tet10,
    3,
    10,
    TET_EDGES,
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
    ]
);

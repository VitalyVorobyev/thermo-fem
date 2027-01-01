//! Isoparametric mapping from reference to physical coordinates.

use super::{ReferenceElement, Tet10};

/// Smallest accepted determinant relative to the product of the tangent lengths.
///
/// The exact value of a flat element is zero, but round-off in the coordinates leaves about
/// `ε |x| / h` for elements of size `h` at a distance `|x|` from the origin: 1e-12 for `|x| = 10⁴ h`. Sound
/// elements are far above the limit; a layer 1000 times thinner than wide has 1e-3.
const FLATNESS_LIMIT: f64 = 1e-10;

/// The element mapping is not usable at a point.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum GeometryError {
    /// The Jacobian determinant is negative, not finite, or too close to zero somewhere: the element is
    /// flat, inverted or has misplaced nodes.
    #[error("flat, inverted or folded element (Jacobian determinant {determinant:e} m³)")]
    NonPositiveJacobian {
        /// Determinant in m³.
        determinant: f64,
    },
}

/// Volume mapping at one reference point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumeMap<const N: usize> {
    /// Determinant of `∂x/∂ξ` in m³; the volume element is `determinant · weight`.
    pub determinant: f64,
    /// Shape function gradients with respect to physical coordinates, in 1/m.
    pub gradients: [[f64; 3]; N],
}

/// Surface mapping at one reference point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceMap {
    /// `∂x/∂ξ × ∂x/∂η` in m²: direction of the right-hand normal, length equal to the area factor.
    pub area_vector: [f64; 3],
}

/// Maps a volume element with node coordinates `x` (metres) at reference point `xi`.
///
/// # Errors
/// If the element is flat, inverted or folded at this point.
pub fn map_volume<E, const N: usize>(x: &[[f64; 3]; N], xi: [f64; 3]) -> Result<VolumeMap<N>, GeometryError>
where
    E: ReferenceElement<3, N>,
{
    let reference = E::gradients(xi);
    let [a, b, c] = tangents(x, &reference);
    // Rows of the inverse Jacobian times the determinant.
    let cofactors = [cross(b, c), cross(c, a), cross(a, b)];
    let determinant = dot(a, cofactors[0]);
    // Written so that NaN is rejected too.
    let limit = FLATNESS_LIMIT * (dot(a, a) * dot(b, b) * dot(c, c)).sqrt();
    if !(determinant > limit && determinant.is_finite()) {
        return Err(GeometryError::NonPositiveJacobian { determinant });
    }
    let gradients = reference
        .map(|g| std::array::from_fn(|i| (0..3).map(|d| g[d] * cofactors[d][i]).sum::<f64>() / determinant));
    Ok(VolumeMap { determinant, gradients })
}

/// Maps a surface element with node coordinates `x` (metres) at reference point `xi`.
///
/// Nothing is checked here: the faces of an element that passes [`map_volume`] have independent
/// tangents. A triangle that is not such a face can give a zero area vector.
pub fn map_surface<E, const N: usize>(x: &[[f64; 3]; N], xi: [f64; 2]) -> SurfaceMap
where
    E: ReferenceElement<2, N>,
{
    let [a, b] = tangents(x, &E::gradients(xi));
    SurfaceMap { area_vector: cross(a, b) }
}

/// Checks that [`map_volume`] succeeds everywhere in a quadratic element, also between its nodes.
///
/// The Jacobian matrix is linear in the element, `J = Σ Lᵢ Jᵢ` with the values `Jᵢ` at the corners. Its determinant is therefore a cubic
/// polynomial, which lies between the smallest and the largest of its Bernstein coefficients. Where these do not decide,
/// the element is divided: the coefficients of the parts are closer to the determinant.
///
/// An element whose determinant falls below about 1e-6 of its largest value between the nodes may be rejected
/// although it is positive. This limit is higher in elements more than 1000 times wider than thick: 1e-4 at 100,000.
pub(crate) fn check_everywhere(x: &[[f64; 3]; 10]) -> Result<(), GeometryError> {
    // Each division reduces the gap between coefficients and determinant to about a quarter.
    const DIVISIONS: usize = 10;
    let corners = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let corners = corners.map(|xi| tangents(x, &Tet10::gradients(xi)));
    // Lengths of tangents are largest at corners, so this limit is at least that of `map_volume` at every point.
    let longest = |d: usize| corners.iter().map(|j| dot(j[d], j[d])).fold(0.0, f64::max);
    let limit = FLATNESS_LIMIT * (longest(0) * longest(1) * longest(2)).sqrt();

    let mut parts = vec![(corners, 0)];
    while let Some((corners, divisions)) = parts.pop() {
        let smallest = smallest_coefficient(&corners);
        if smallest > limit {
            continue;
        }
        let at_corners = corners.map(|[a, b, c]| dot(a, cross(b, c)));
        let determinant = at_corners.into_iter().fold(f64::INFINITY, f64::min);
        // Written so that NaN is rejected too.
        if !(determinant > limit && smallest.is_finite()) || divisions == DIVISIONS {
            return Err(GeometryError::NonPositiveJacobian { determinant });
        }
        parts.extend(divide(&corners).map(|part| (part, divisions + 1)));
    }
    Ok(())
}

/// Jacobian as its three columns.
type Columns = [[f64; 3]; 3];

/// Smallest Bernstein coefficient of the determinant of a matrix that is linear in a tetrahedron, from its values at the corners. The
/// coefficient of `Lᵢ Lⱼ Lₖ` is the mean of `det(aᵢ, bⱼ, cₖ)` over all orders of i, j and k.
fn smallest_coefficient(corners: &[Columns; 4]) -> f64 {
    let mut smallest = f64::INFINITY;
    for i in 0..4 {
        for j in i..4 {
            for k in j..4 {
                let orders = [[i, j, k], [j, k, i], [k, i, j], [i, k, j], [k, j, i], [j, i, k]];
                let of_order =
                    |[i, j, k]: [usize; 3]| dot(corners[i][0], cross(corners[j][1], corners[k][2]));
                let coefficient = orders.map(of_order).iter().sum::<f64>() / 6.0;
                // `f64::min` would drop it.
                if coefficient.is_nan() {
                    return coefficient;
                }
                smallest = smallest.min(coefficient);
            }
        }
    }
    smallest
}

/// Values at the corners of the eight parts of a tetrahedron divided at the middles of its edges.
fn divide(corners: &[Columns; 4]) -> [[Columns; 4]; 8] {
    let middle = |i: usize, j: usize| -> Columns {
        std::array::from_fn(|d| std::array::from_fn(|n| 0.5 * (corners[i][d][n] + corners[j][d][n])))
    };
    let [a, b, c, d] = *corners;
    let [ab, ac, ad] = [middle(0, 1), middle(0, 2), middle(0, 3)];
    let [bc, bd, cd] = [middle(1, 2), middle(1, 3), middle(2, 3)];
    [
        [a, ab, ac, ad],
        [ab, b, bc, bd],
        [ac, bc, c, cd],
        [ad, bd, cd, d],
        // The octahedron that is left, around its diagonal from ab to cd.
        [ab, cd, ac, ad],
        [ab, cd, ad, bd],
        [ab, cd, bd, bc],
        [ab, cd, bc, ac],
    ]
}

/// Columns `∂x/∂ξ_d` of the Jacobian.
fn tangents<const DIM: usize, const N: usize>(
    x: &[[f64; 3]; N],
    gradients: &[[f64; DIM]; N],
) -> [[f64; 3]; DIM] {
    std::array::from_fn(|d| std::array::from_fn(|i| x.iter().zip(gradients).map(|(x, g)| x[i] * g[d]).sum()))
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

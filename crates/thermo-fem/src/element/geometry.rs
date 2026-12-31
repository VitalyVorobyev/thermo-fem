//! Isoparametric mapping from reference to physical coordinates.

use super::ReferenceElement;

/// Smallest accepted determinant relative to the product of the tangent lengths.
///
/// The exact value of a flat element is zero, but round-off in the coordinates leaves about
/// `ε |x| / h` for elements of size `h` at a distance `|x|` from the origin: 1e-12 for `|x| = 10⁴ h`. Sound
/// elements are far above the limit; a layer 1000 times thinner than wide has 1e-3.
const FLATNESS_LIMIT: f64 = 1e-10;

/// The element mapping is not usable at a point.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum GeometryError {
    /// The Jacobian determinant is negative, not finite, or zero up to round-off: the element is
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

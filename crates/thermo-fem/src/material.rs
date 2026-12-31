//! Material tensors and their orientation.

/// Largest accepted deviation from perpendicular unit axes.
const ROTATION_TOLERANCE: f64 = 1e-5;

/// Directions of the material axes in global coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Orientation {
    /// Rotation matrix with the material axes as columns: `v_global = R v_material`.
    matrix: [[f64; 3]; 3],
}

/// Thermal conductivity tensor in global coordinates, in W/(m K).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Conductivity {
    tensor: [[f64; 3]; 3],
}

/// Material data are not usable.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MaterialError {
    /// A property that must be positive is not.
    #[error("{property} must be positive and finite, not {value}")]
    NotPositive {
        /// Name of the property.
        property: &'static str,
        /// Value given.
        value: f64,
    },
    /// The axes do not form a right-handed set of perpendicular unit vectors.
    #[error(
        "the orientation matrix is not a rotation: its columns must be perpendicular unit vectors, right-handed"
    )]
    NotARotation,
}

impl Orientation {
    /// Material axes equal to the global axes.
    pub const GLOBAL: Self = Self { matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] };

    /// Orientation from a matrix, given by rows, whose columns are the material axes in global coordinates.
    ///
    /// Lengths and products of the axes may deviate by 1e-5, so that entries may be rounded to six decimals. Such
    /// rounding changes a conductivity by about 2e-6 of its largest value, and the largest accepted deviation by
    /// about 3e-5, far less than material data are known to.
    pub fn from_matrix(matrix: [[f64; 3]; 3]) -> Result<Self, MaterialError> {
        let [a, b, c] = [0, 1, 2].map(|j| matrix.map(|row| row[j]));
        let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        let cross = |u: [f64; 3], v: [f64; 3]| {
            [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
        };
        // For unit vectors a and b at right angles, the third axis can only be their cross product.
        let deviations = [dot(a, a) - 1.0, dot(b, b) - 1.0, dot(a, b)];
        let third = cross(a, b);
        let is_small = |d: f64| d.abs() <= ROTATION_TOLERANCE;
        if deviations.into_iter().all(is_small) && (0..3).all(|i| is_small(c[i] - third[i])) {
            Ok(Self { matrix })
        } else {
            Err(MaterialError::NotARotation)
        }
    }

    /// The matrix `R` by rows.
    pub fn matrix(&self) -> [[f64; 3]; 3] {
        self.matrix
    }
}

impl Conductivity {
    /// The same conductivity in all directions.
    pub fn isotropic(value: f64) -> Result<Self, MaterialError> {
        Self::orthotropic([value; 3], &Orientation::GLOBAL)
    }

    /// Conductivities along the three material axes: `k = R diag(values) Rᵀ`.
    pub fn orthotropic(values: [f64; 3], orientation: &Orientation) -> Result<Self, MaterialError> {
        if let Some(&value) = values.iter().find(|v| !(**v > 0.0 && v.is_finite())) {
            return Err(MaterialError::NotPositive { property: "conductivity", value });
        }
        let r = orientation.matrix;
        // Factors in the same order for (i, j) and (j, i), so that the tensor is exactly symmetric.
        let entry = |i: usize, j: usize| (0..3).map(|m| r[i][m] * r[j][m] * values[m]).sum();
        Ok(Self { tensor: std::array::from_fn(|i| std::array::from_fn(|j| entry(i, j))) })
    }

    /// The symmetric tensor in global coordinates.
    pub fn tensor(&self) -> [[f64; 3]; 3] {
        self.tensor
    }
}

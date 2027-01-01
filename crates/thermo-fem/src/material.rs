//! Material tensors and their orientation.

use crate::table::Table;

/// Largest accepted deviation from perpendicular unit axes.
const ROTATION_TOLERANCE: f64 = 1e-5;

/// Smallest accepted determinant of the scaled compliance, which is 1 without Poisson effect and 0 for an incompressible material. Rounding
/// leaves about 1e-15.
const STABILITY_LIMIT: f64 = 1e-12;

/// Tensor components in Voigt order.
const VOIGT: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

/// Directions of the material axes in global coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Orientation {
    /// Rotation matrix with the material axes as columns: `v_global = R v_material`.
    matrix: [[f64; 3]; 3],
}

/// Thermal conductivity tensor in global coordinates, in W/(m K), which can depend on the temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct Conductivity {
    tensors: Table<3, 3>,
}

/// Heat capacity per volume `ρ c` in J/(m³ K), which can depend on the temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct HeatCapacity {
    values: Table<1, 1>,
}

/// Elasticity tensor in global coordinates, in Pa.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Elasticity {
    matrix: [[f64; 6]; 6],
}

/// Thermal expansion tensor in global coordinates, in 1/K. The coefficients are secant values from the stress-free temperature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Expansion {
    tensor: [[f64; 3]; 3],
}

/// Engineering constants along the material axes 1, 2 and 3.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineeringConstants {
    /// Young's moduli `E1, E2, E3` in Pa.
    pub young: [f64; 3],
    /// Poisson ratios `ν23, ν13, ν12`. `ν_ij` is the contraction along `j` under stress along `i`.
    pub poisson: [f64; 3],
    /// Shear moduli `G23, G13, G12` in Pa.
    pub shear: [f64; 3],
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
    /// A coefficient is not finite.
    #[error("{property} must be finite, not {value}")]
    NotFinite {
        /// Name of the property.
        property: &'static str,
        /// Value given.
        value: f64,
    },
    /// The elastic constants allow a deformation that releases energy.
    #[error("the elastic constants are not possible: a deformation would release energy, because {0}")]
    Unstable(&'static str),
    /// The axes do not form a right-handed set of perpendicular unit vectors.
    #[error(
        "the orientation matrix is not a rotation: its columns must be perpendicular unit vectors, right-handed"
    )]
    NotARotation,
    /// The temperatures of a table are not usable.
    #[error("a table needs at least two absolute temperatures in K, in ascending order")]
    Temperatures,
    /// A value in a table is a table itself.
    #[error("the values of a table must not depend on the temperature themselves")]
    NestedTable,
}

impl Orientation {
    /// Material axes equal to the global axes.
    pub const GLOBAL: Self = Self { matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] };

    /// Orientation from a matrix, given by rows, whose columns are the material axes in global coordinates.
    ///
    /// Lengths and products of the axes may deviate by 1e-5, so that entries may be rounded to six decimals. Such
    /// rounding changes a conductivity by about 2e-6 of its largest value, and the largest accepted deviation by
    /// about 3e-5, far less than material data are known to.
    ///
    /// # Errors
    /// [`MaterialError::NotARotation`] if the deviation is larger, or the axes are left-handed.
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

impl Orientation {
    /// Tensor `R diag(values) Rᵀ` in global coordinates.
    fn rotate(&self, values: [f64; 3]) -> [[f64; 3]; 3] {
        let r = self.matrix;
        // Factors in the same order for (i, j) and (j, i), so that the tensor is exactly symmetric.
        let entry = |i: usize, j: usize| (0..3).map(|m| r[i][m] * r[j][m] * values[m]).sum();
        std::array::from_fn(|i| std::array::from_fn(|j| entry(i, j)))
    }
}

impl Conductivity {
    /// The same conductivity in all directions.
    ///
    /// # Errors
    /// If it is not positive and finite.
    pub fn isotropic(value: f64) -> Result<Self, MaterialError> {
        Self::orthotropic([value; 3], &Orientation::GLOBAL)
    }

    /// Conductivities along the three material axes: `k = R diag(values) Rᵀ`.
    ///
    /// # Errors
    /// If one of them is not positive and finite.
    pub fn orthotropic(values: [f64; 3], orientation: &Orientation) -> Result<Self, MaterialError> {
        if let Some(&value) = values.iter().find(|v| !(**v > 0.0 && v.is_finite())) {
            return Err(MaterialError::NotPositive { property: "conductivity", value });
        }
        Ok(Self { tensors: Table::constant(orientation.rotate(values)) })
    }

    /// Conductivities at ascending absolute temperatures in K, linear in between.
    ///
    /// The table must cover all temperatures that occur: a solution outside it is an error.
    ///
    /// ```
    /// use thermo_fem::material::Conductivity;
    ///
    /// let copper = Conductivity::table([
    ///     (200.0, Conductivity::isotropic(413.0)?),
    ///     (300.0, Conductivity::isotropic(401.0)?),
    ///     (400.0, Conductivity::isotropic(393.0)?),
    /// ])?;
    /// assert_eq!(copper.tensor(250.0).map(|k| k[0][0]), Some(407.0));
    /// assert_eq!(copper.tensor(500.0), None);
    /// # Ok::<_, thermo_fem::material::MaterialError>(())
    /// ```
    ///
    /// # Errors
    /// If there are fewer than two temperatures, they do not ascend, or a conductivity depends on the temperature itself.
    pub fn table(points: impl IntoIterator<Item = (f64, Self)>) -> Result<Self, MaterialError> {
        let points =
            points.into_iter().map(|(temperature, conductivity)| (temperature, conductivity.tensors));
        Ok(Self { tensors: Table::join(points)? })
    }

    /// The symmetric tensor in global coordinates at an absolute temperature in K, or nothing outside the table. Without a table, the temperature does not matter.
    pub fn tensor(&self, temperature: f64) -> Option<[[f64; 3]; 3]> {
        self.tensors.covers(temperature).then(|| self.tensors.at(temperature).0)
    }

    pub(crate) fn tensors(&self) -> &Table<3, 3> {
        &self.tensors
    }
}

impl HeatCapacity {
    /// The same heat capacity at all temperatures.
    ///
    /// # Errors
    /// If it is not positive and finite.
    pub fn constant(value: f64) -> Result<Self, MaterialError> {
        if value > 0.0 && value.is_finite() {
            Ok(Self { values: Table::constant([[value]]) })
        } else {
            Err(MaterialError::NotPositive { property: "heat capacity", value })
        }
    }

    /// Heat capacities in J/(m³ K) at ascending absolute temperatures in K, linear in between.
    ///
    /// The table must cover all temperatures that occur: a solution outside it is an error. To describe the latent heat of a phase change, give a peak whose integral is this heat.
    ///
    /// # Errors
    /// If there are fewer than two temperatures, they do not ascend, or a heat capacity is not positive and finite.
    pub fn table(points: impl IntoIterator<Item = (f64, f64)>) -> Result<Self, MaterialError> {
        let point = |(temperature, value)| Ok((temperature, Self::constant(value)?.values));
        let points = points.into_iter().map(point).collect::<Result<Vec<_>, MaterialError>>()?;
        Ok(Self { values: Table::join(points)? })
    }

    /// Value at an absolute temperature in K, or nothing outside the table. Without a table, the temperature does not matter.
    pub fn at(&self, temperature: f64) -> Option<f64> {
        self.values.covers(temperature).then(|| self.values.at(temperature).0[0][0])
    }

    pub(crate) fn values(&self) -> &Table<1, 1> {
        &self.values
    }
}

impl Elasticity {
    /// Isotropic material with Young's modulus in Pa and Poisson's ratio, which must lie between -1 and 0.5, both excluded.
    ///
    /// # Errors
    /// If Young's modulus is not positive and finite, or Poisson's ratio is out of its range.
    pub fn isotropic(young: f64, poisson: f64) -> Result<Self, MaterialError> {
        check_positive("Young's modulus", young)?;
        if !(poisson > -1.0 && poisson < 0.5) {
            return Err(MaterialError::Unstable("Poisson's ratio is not between -1 and 0.5"));
        }
        let shear = young / (2.0 * (1.0 + poisson));
        let lame = 2.0 * shear * poisson / (1.0 - 2.0 * poisson);
        Ok(Self::from_lame(shear, lame))
    }

    /// Isotropic material with Young's modulus `E` and bulk modulus `K` in Pa, which must be above `E / 9`. For a material that hardly changes its volume, a rounded
    /// Poisson's ratio `1/2 - E / (6 K)` would change `K` substantially.
    ///
    /// # Errors
    /// If a modulus is not positive and finite, or the bulk modulus is too small.
    pub fn from_bulk_modulus(young: f64, bulk: f64) -> Result<Self, MaterialError> {
        check_positive("Young's modulus", young)?;
        check_positive("bulk modulus", bulk)?;
        if bulk <= young / 9.0 {
            return Err(MaterialError::Unstable("the bulk modulus is not above a ninth of Young's modulus"));
        }
        // 1/G = 3/E - 1/(3 K).
        let shear = 1.0 / (3.0 / young - 1.0 / (3.0 * bulk));
        Ok(Self::from_lame(shear, bulk - 2.0 / 3.0 * shear))
    }

    fn from_lame(shear: f64, lame: f64) -> Self {
        let entry = |i: usize, j: usize| match (i < 3, j < 3) {
            (true, true) => lame + if i == j { 2.0 * shear } else { 0.0 },
            (false, false) if i == j => shear,
            _ => 0.0,
        };
        Self { matrix: std::array::from_fn(|i| std::array::from_fn(|j| entry(i, j))) }
    }

    /// Orthotropic material with its axes in the given directions.
    ///
    /// # Errors
    /// If a modulus is not positive and finite, a ratio is not finite, or a deformation would release energy.
    pub fn orthotropic(
        constants: &EngineeringConstants,
        orientation: &Orientation,
    ) -> Result<Self, MaterialError> {
        let EngineeringConstants { young, poisson: [nu23, nu13, nu12], shear } = *constants;
        young.into_iter().try_for_each(|value| check_positive("Young's modulus", value))?;
        shear.into_iter().try_for_each(|value| check_positive("shear modulus", value))?;
        // The compliance `[1/E1 -ν12/E1 -ν13/E1; . 1/E2 -ν23/E2; . . 1/E3]`, scaled with `√(E_i E_j)`, has a unit diagonal and
        // these entries beside it.
        let [e1, e2, e3] = young;
        let [a, b, c] = [-nu12 * (e2 / e1).sqrt(), -nu13 * (e3 / e1).sqrt(), -nu23 * (e3 / e2).sqrt()];
        let minors = [1.0 - c * c, 1.0 - b * b, 1.0 - a * a];
        let determinant = minors[2] - b * b - c * c + 2.0 * a * b * c;
        // Written so that NaN is rejected too.
        if !(minors.into_iter().all(|minor| minor > 0.0) && determinant > STABILITY_LIMIT) {
            return Err(MaterialError::Unstable("the Poisson ratios are too large for the Young's moduli"));
        }
        let inverse = [
            [minors[0], b * c - a, a * c - b],
            [b * c - a, minors[1], a * b - c],
            [a * c - b, a * b - c, minors[2]],
        ];
        let entry = |i: usize, j: usize| match (i < 3, j < 3) {
            (true, true) => inverse[i][j] / determinant * (young[i] * young[j]).sqrt(),
            (false, false) if i == j => shear[i - 3],
            _ => 0.0,
        };
        let material: [[f64; 6]; 6] = std::array::from_fn(|i| std::array::from_fn(|j| entry(i, j)));

        // `σ_global = T σ_material` from `σ_ij = R_ip R_jq σ_pq`, and `ε_material = Tᵀ ε_global` because both give the same energy.
        let r = orientation.matrix;
        let transform: [[f64; 6]; 6] = std::array::from_fn(|row| {
            let (i, j) = VOIGT[row];
            std::array::from_fn(|column| match VOIGT[column] {
                (p, q) if p == q => r[i][p] * r[j][p],
                (p, q) => r[i][p] * r[j][q] + r[i][q] * r[j][p],
            })
        });
        let mut matrix = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in i..6 {
                let terms = (0..6).flat_map(|p| (0..6).map(move |q| (p, q)));
                let sum = terms.map(|(p, q)| transform[i][p] * material[p][q] * transform[j][q]).sum();
                (matrix[i][j], matrix[j][i]) = (sum, sum);
            }
        }
        Ok(Self { matrix })
    }

    /// The symmetric matrix `D` in `σ = D ε` in global coordinates, in Voigt order xx, yy, zz, yz, xz, xy with engineering shear strain.
    pub fn matrix(&self) -> [[f64; 6]; 6] {
        self.matrix
    }
}

impl Expansion {
    /// The same expansion in all directions, in 1/K. It may be zero or negative.
    ///
    /// # Errors
    /// If it is not finite.
    pub fn isotropic(value: f64) -> Result<Self, MaterialError> {
        Self::orthotropic([value; 3], &Orientation::GLOBAL)
    }

    /// Coefficients along the three material axes: `α = R diag(values) Rᵀ`.
    ///
    /// # Errors
    /// If one of them is not finite.
    pub fn orthotropic(values: [f64; 3], orientation: &Orientation) -> Result<Self, MaterialError> {
        if let Some(&value) = values.iter().find(|v| !v.is_finite()) {
            return Err(MaterialError::NotFinite { property: "thermal expansion", value });
        }
        Ok(Self { tensor: orientation.rotate(values) })
    }

    /// The symmetric tensor in global coordinates.
    pub fn tensor(&self) -> [[f64; 3]; 3] {
        self.tensor
    }
}

fn check_positive(property: &'static str, value: f64) -> Result<(), MaterialError> {
    if value > 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(MaterialError::NotPositive { property, value })
    }
}

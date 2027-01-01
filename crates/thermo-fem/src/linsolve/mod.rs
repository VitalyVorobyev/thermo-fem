//! Solvers for symmetric positive definite systems.
//!
//! The work is split into three steps, so that it can be reused: [`LinearSolver::analyse`] depends only on the
//! pattern of the matrix, [`Analysis::factorize`] on its values, [`Factorization::solve`] on the right-hand side.
//!
//! Solutions may differ in the last digits for different numbers of threads, unlike the assembled matrix.

mod automatic;
mod cholesky;
mod conjugate_gradients;
mod dissection;

pub use automatic::Automatic;
pub use cholesky::SparseCholesky;
pub use conjugate_gradients::ConjugateGradients;

use crate::assembly::SymmetricMatrix;

/// Origin of an unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unknown {
    /// Index of the node or face in [`Structure::coordinates`].
    pub entity: usize,
    /// Component of the field at this entity: 0 for temperature, 0 to 2 for displacement.
    pub component: usize,
}

/// What a solver may use besides the matrix, to find a good order of elimination or a coarse problem.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Structure<'a> {
    /// Origin of every unknown of the matrix.
    pub unknowns: &'a [Unknown],
    /// Position of every entity in m.
    pub coordinates: &'a [[f64; 3]],
}

impl<'a> Structure<'a> {
    /// Structure of a system whose `unknowns` belong to entities at `coordinates`.
    pub fn new(unknowns: &'a [Unknown], coordinates: &'a [[f64; 3]]) -> Self {
        Self { unknowns, coordinates }
    }
}

/// Linear solver for symmetric positive definite matrices.
pub trait LinearSolver: Send + Sync {
    /// Prepares for all matrices with the pattern of `matrix`.
    ///
    /// # Errors
    /// If the structure does not fit the matrix, or there is not enough memory.
    fn analyse(
        &self,
        matrix: &SymmetricMatrix,
        structure: &Structure<'_>,
    ) -> Result<Box<dyn Analysis>, SolveError>;
}

/// Result of analysing a pattern.
pub trait Analysis: Send + Sync {
    /// Name of the method, for reports.
    fn name(&self) -> &'static str;

    /// Memory that a factorization will hold, in bytes, without the matrix itself.
    fn factor_bytes(&self) -> usize;

    /// Factorizes a matrix with the analysed pattern.
    ///
    /// # Errors
    /// If the matrix has another pattern, a value is not finite, or the matrix is not positive definite. An iterative solver can notice the last one only when it solves.
    fn factorize(&self, matrix: SymmetricMatrix) -> Result<Box<dyn Factorization>, SolveError>;
}

/// Matrix ready to solve any number of right-hand sides.
pub trait Factorization: Send + Sync {
    /// The matrix that was factorized.
    fn matrix(&self) -> &SymmetricMatrix;

    /// Solves for one right-hand side. The residual is computed with the matrix itself, and a solution whose
    /// backward error exceeds [`MAX_BACKWARD_ERROR`] is an error.
    ///
    /// # Errors
    /// If the load does not fit the matrix or is not finite, or the solution is not accurate. Iterative solvers also fail if they do not converge, or if the matrix is
    /// [ill-conditioned](SolveError::IllConditioned).
    fn solve(&self, load: &[f64]) -> Result<Solution, SolveError>;

    /// Like [`solve`](Self::solve), for the correction of an approximate solution in Newton's method. The next step corrects errors of this one, so an iterative solver need not reject a matrix for being
    /// [ill-conditioned](SolveError::IllConditioned). In return, the caller must not take a small correction alone as a sign of convergence.
    ///
    /// # Errors
    /// Those of `solve`, except for ill-conditioned matrices.
    fn solve_correction(&self, load: &[f64]) -> Result<Solution, SolveError> {
        self.solve(load)
    }
}

/// Largest accepted [`Solution::backward_error`]. Direct solvers normally reach 1e-15.
///
/// This detects a broken factorization. It says little about the error of the solution, which can be larger by
/// about twice the condition number. The relative residual cannot serve as the criterion: with weak convection,
/// errors in the last digit of absolute temperatures alone can leave one above 1e-8 (book chapter "Linear solvers").
pub const MAX_BACKWARD_ERROR: f64 = 1e-14;

/// Solution of a linear system.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// Value of every unknown.
    pub values: Vec<f64>,
    /// `‖f - K x‖ / (‖K‖ ‖x‖ + ‖f‖)` in the maximum norm: the relative change of matrix and load for which `values`
    /// is the exact solution. Zero if the load is zero.
    pub backward_error: f64,
}

/// A linear system could not be solved.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SolveError {
    /// The matrix or structure does not fit the analysed pattern, or the load does not fit the matrix.
    #[error("{what} has size {found}, expected {expected}")]
    Size {
        /// What does not fit.
        what: &'static str,
        /// Size expected.
        expected: usize,
        /// Size found.
        found: usize,
    },
    /// The matrix has the size of the analysed one, but entries at other positions.
    #[error("the matrix has another pattern than the analysed one")]
    Pattern,
    /// The matrix or the load contains an infinite value or NaN.
    #[error("{0} contains a value that is not finite")]
    NotFinite(&'static str),
    /// The matrix is not positive definite, or so close to a singular one that rounding decides the solution. The
    /// usual cause is a body whose temperature or position nothing fixes. Rounding can hide such a case, so it
    /// must also be excluded before solving.
    #[error(
        "the matrix is not positive definite: a temperature or position is not held, or so weakly that rounding \
         decides the solution"
    )]
    NotPositiveDefinite {
        /// Unknown whose elimination failed. The cause may lie elsewhere in the same connected part.
        unknown: usize,
    },
    /// Not enough memory for the factorization.
    #[error("not enough memory for a factorization of {bytes} bytes")]
    OutOfMemory {
        /// Memory needed.
        bytes: usize,
    },
    /// The matrix is so close to a singular one that the solution of an iterative solver could be wrong, although it fulfils the equations.
    #[error("the temperature or position is held too weakly for an iterative solver, use a direct one")]
    IllConditioned,
    /// The iteration did not reach the accuracy in the allowed number of steps.
    #[error(
        "no convergence in {iterations} iterations: backward error {backward_error:e}, needed {MAX_BACKWARD_ERROR:e}; \
         a direct solver needs more memory but no iterations"
    )]
    NotConverged {
        /// Number of iterations.
        iterations: usize,
        /// See [`Solution::backward_error`].
        backward_error: f64,
    },
    /// The solution does not satisfy the equations.
    #[error(
        "the solution is not accurate: backward error {backward_error:e}, allowed {MAX_BACKWARD_ERROR:e}"
    )]
    Inaccurate {
        /// See [`Solution::backward_error`].
        backward_error: f64,
    },
}

fn check_size(what: &'static str, expected: usize, found: usize) -> Result<(), SolveError> {
    if found == expected { Ok(()) } else { Err(SolveError::Size { what, expected, found }) }
}

fn check_structure(matrix: &SymmetricMatrix, structure: &Structure<'_>) -> Result<(), SolveError> {
    check_size("the list of unknowns", matrix.size(), structure.unknowns.len())?;
    let entities = structure.unknowns.iter().map(|unknown| unknown.entity + 1).max().unwrap_or(0);
    if entities > structure.coordinates.len() {
        let found = structure.coordinates.len();
        return Err(SolveError::Size { what: "the list of coordinates", expected: entities, found });
    }
    Ok(())
}

fn check_finite(what: &'static str, values: &[f64]) -> Result<(), SolveError> {
    if values.iter().all(|v| v.is_finite()) { Ok(()) } else { Err(SolveError::NotFinite(what)) }
}

/// Largest absolute value.
fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |max: f64, value| max.max(value.abs()))
}

/// Checks a load, and solves with `solve` for a multiple of it whose largest entry is about one. Without that, products of large numbers could overflow. Numbers below 1e-308 have fewer digits,
/// which would make correct solutions of tiny loads look inaccurate. Loads get there when a field fades away over many time steps.
fn solve_scaled(
    matrix: &SymmetricMatrix,
    load: &[f64],
    solve: impl FnOnce(&[f64]) -> Result<Vec<f64>, SolveError>,
) -> Result<Solution, SolveError> {
    check_size("the load", matrix.size(), load.len())?;
    check_finite("the load", load)?;
    // Powers of two scale without rounding.
    let exponent = largest(load).max(f64::MIN_POSITIVE).log2().round().clamp(-1000.0, 1000.0);
    let scale = 2_f64.powf(-exponent);
    let load: Vec<f64> = load.iter().map(|value| value * scale).collect();
    let values = solve(&load)?;
    let mut solution = accept(matrix, &load, values)?;
    solution.values.iter_mut().for_each(|value| *value /= scale);
    match check_finite("the solution", &solution.values) {
        Ok(()) => Ok(solution),
        Err(_) => Err(SolveError::Inaccurate { backward_error: f64::INFINITY }),
    }
}

/// Computes how well `values` solve the system, and rejects them if that is not good enough.
fn accept(matrix: &SymmetricMatrix, load: &[f64], values: Vec<f64>) -> Result<Solution, SolveError> {
    let load_size = largest(load);
    if load_size == 0.0 && largest(&values) == 0.0 {
        return Ok(Solution { values, backward_error: 0.0 });
    }
    let residual: Vec<_> = load.iter().zip(matrix.multiply(&values)).map(|(f, kx)| f - kx).collect();
    // `f64::max` would drop NaN.
    let is_finite = values.iter().chain(&residual).all(|value| value.is_finite());
    let backward_error = largest(&residual) / (matrix.norm() * largest(&values) + load_size);
    if is_finite && backward_error <= MAX_BACKWARD_ERROR {
        Ok(Solution { values, backward_error })
    } else {
        let backward_error = if is_finite { backward_error } else { f64::INFINITY };
        Err(SolveError::Inaccurate { backward_error })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inaccurate_solutions_are_rejected() {
        let mut matrix = SymmetricMatrix::with_pattern(2, [&[0, 1][..]]);
        matrix.add(&[[0, 1]], |_| Ok::<_, SolveError>([[2.0, -1.0], [-1.0, 2.0]])).expect("valid");
        let result = |x: f64| accept(&matrix, &[1.0, 1.0], vec![x, 1.0]);

        // The exact solution is (1, 1). An error e in x[0] gives the residual (-2 e, e) and, with the matrix norm 3
        // and the load norm 1, the backward error 2 e / 4 for small e.
        let e = 2_f64.powi(-47);
        let solution = result(1.0 + e).expect("3.6e-15 is accepted");
        assert!((solution.backward_error / (e / 2.0) - 1.0).abs() < 1e-9);
        let e = 2_f64.powi(-45);
        match result(1.0 + e) {
            Err(SolveError::Inaccurate { backward_error }) => {
                assert!((backward_error / (e / 2.0) - 1.0).abs() < 1e-9);
            }
            other => panic!("1.4e-14 must be rejected: {other:?}"),
        }
        for scale in [1e-170, 1e155] {
            let load = [scale, scale];
            let solution =
                accept(&matrix, &load, vec![scale * (1.0 + 2_f64.powi(-47)), scale]).expect("accurate");
            // The scale is no power of two, so a few errors of 2⁻⁵³ add to the one of 2⁻⁴⁷.
            assert!((solution.backward_error * 2_f64.powi(48) - 1.0).abs() < 0.05, "{scale:e}");
        }
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
            assert!(matches!(result(x), Err(SolveError::Inaccurate { .. })), "{x}");
        }
    }
}

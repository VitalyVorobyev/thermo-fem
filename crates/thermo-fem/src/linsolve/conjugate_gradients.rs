use std::sync::Arc;

use rayon::prelude::*;

use super::{
    Analysis, Factorization, LinearSolver, MAX_BACKWARD_ERROR, Solution, SolveError, Structure, check_finite,
    check_size, check_structure, largest, solve_scaled,
};
use crate::assembly::{Pattern, SymmetricMatrix};

/// Entries handled by one task. Sums are formed within each piece first, so that they do not depend on the number of threads.
const PIECE: usize = 4096;

/// Backward error that the iteration aims for, according to the residual that it updates. Ending at [`MAX_BACKWARD_ERROR`] would save about a seventh of the iterations, but leave ill-conditioned
/// problems with a hundred times the error of a direct solver. Very flat elements can keep it from getting there. So once the error is acceptable, a quarter more iterations are made at most.
const TARGET: f64 = 1e-16;

/// Smallest accepted eigenvalue of the matrix scaled to a unit diagonal. Rounding changes the component of the solution that belongs to it by a few ε divided by the eigenvalue, such as the level of temperature of a body that
/// little heat can leave. With this limit, that is typically below 1e-4.
const MIN_EIGENVALUE: f64 = 1e-11;

/// Conjugate gradients with diagonal scaling. Needs no memory beyond the matrix and a few vectors, and solves large problems of heat conduction several times faster than
/// [`SparseCholesky`](super::SparseCholesky) (book chapter "Linear solvers").
///
/// Each load takes a new iteration. Its length grows with the number of elements across the model, with flat elements and with thin layers of a good conductor, and is far too long for elasticity in thin parts. A matrix that is singular
/// up to rounding is only noticed if the load acts on the part that nothing holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConjugateGradients {
    /// Largest number of iterations for one load. The default is 50 000.
    pub max_iterations: usize,
}

impl Default for ConjugateGradients {
    fn default() -> Self {
        Self { max_iterations: 50_000 }
    }
}

struct ConjugateAnalysis {
    solver: ConjugateGradients,
    pattern: Arc<Pattern>,
}

struct Scaled {
    solver: ConjugateGradients,
    matrix: SymmetricMatrix,
    /// Inverse of each diagonal entry.
    inverse: Vec<f64>,
}

impl LinearSolver for ConjugateGradients {
    fn analyse(
        &self,
        matrix: &SymmetricMatrix,
        structure: &Structure<'_>,
    ) -> Result<Box<dyn Analysis>, SolveError> {
        check_structure(matrix, structure)?;
        Ok(Box::new(ConjugateAnalysis { solver: *self, pattern: Arc::clone(matrix.pattern()) }))
    }
}

impl Analysis for ConjugateAnalysis {
    fn name(&self) -> &'static str {
        "conjugate gradients"
    }

    fn factor_bytes(&self) -> usize {
        self.pattern.size() * size_of::<f64>()
    }

    fn factorize(&self, matrix: SymmetricMatrix) -> Result<Box<dyn Factorization>, SolveError> {
        check_size("the matrix", self.pattern.size(), matrix.size())?;
        if self.pattern != *matrix.pattern() {
            return Err(SolveError::Pattern);
        }
        check_finite("the matrix", matrix.values())?;
        let inverse = |unknown: usize| match matrix.diagonal(unknown) {
            diagonal if diagonal > 0.0 => Ok(1.0 / diagonal),
            _ => Err(SolveError::NotPositiveDefinite { unknown }),
        };
        let inverse = (0..matrix.size()).map(inverse).collect::<Result<_, _>>()?;
        Ok(Box::new(Scaled { solver: self.solver, matrix, inverse }))
    }
}

impl Factorization for Scaled {
    fn matrix(&self) -> &SymmetricMatrix {
        &self.matrix
    }

    fn solve(&self, load: &[f64]) -> Result<Solution, SolveError> {
        self.solve_with(load, MIN_EIGENVALUE)
    }

    fn solve_correction(&self, load: &[f64]) -> Result<Solution, SolveError> {
        self.solve_with(load, 0.0)
    }
}

impl Scaled {
    fn solve_with(&self, load: &[f64], limit: f64) -> Result<Solution, SolveError> {
        let scale = |residual: &[f64]| Ok(product(&self.inverse, residual));
        let max_iterations = self.solver.max_iterations;
        solve_scaled(&self.matrix, load, |load| iterate(&self.matrix, load, max_iterations, limit, scale))
    }
}

/// Method of Hestenes and Stiefel. Returns the solution and the number of iterations. `precondition` multiplies with an approximate inverse of the matrix, which must be symmetric and positive definite. An eigenvalue of
/// the matrix multiplied with it that lies below `limit` is an error.
pub(super) fn iterate(
    matrix: &SymmetricMatrix,
    load: &[f64],
    max_iterations: usize,
    limit: f64,
    precondition: impl Fn(&[f64]) -> Result<Vec<f64>, SolveError>,
) -> Result<(Vec<f64>, usize), SolveError> {
    let (norm, load_size) = (matrix.norm(), largest(load));
    let backward_error = |residual: &[f64], x: &[f64]| largest(residual) / (norm * largest(x) + load_size);
    let mut x = vec![0.0; load.len()];
    let mut residual = load.to_vec();
    let mut iterations = 0;
    // Rounding moves the residual that the iteration updates away from the true one, in long iterations by more than the allowed error. So it starts again from the true one.
    while load_size > 0.0 && backward_error(&residual, &x) > 0.5 * MAX_BACKWARD_ERROR {
        if iterations == max_iterations {
            let backward_error = backward_error(&residual, &x);
            if backward_error <= MAX_BACKWARD_ERROR {
                break;
            }
            return Err(SolveError::NotConverged { iterations, backward_error });
        }
        let mut scaled = precondition(&residual)?;
        let mut energy = dot(&residual, &scaled);
        let mut direction = scaled;
        // The steps `α` and ratios `β` are the entries of the factors of a tridiagonal matrix, whose eigenvalues lie between those of the scaled system and approach the extreme ones.
        // If a limit is subtracted from its diagonal, its pivots change from `1 / α` to `1 / α - s`. One that is not positive shows an eigenvalue below the limit.
        let mut shift = limit;
        let mut last = None;
        while iterations < max_iterations {
            iterations += 1;
            let force = matrix.multiply(&direction);
            let curvature = dot(&direction, &force);
            // The energy can only be negative if rounding or a wrong estimate spoils the preconditioner.
            if !(curvature.is_finite() && energy.is_finite() && energy >= 0.0) {
                return Err(SolveError::Inaccurate { backward_error: f64::INFINITY });
            }
            let step = energy / curvature;
            if step * shift >= 1.0 {
                return Err(SolveError::IllConditioned);
            }
            if curvature <= 0.0 {
                let along = |unknown: &usize| direction[*unknown].abs();
                let unknown = (0..load.len()).max_by(|a, b| along(a).total_cmp(&along(b))).unwrap_or(0);
                return Err(SolveError::NotPositiveDefinite { unknown });
            }
            add_scaled(&mut x, step, &direction);
            add_scaled(&mut residual, -step, &force);
            let error = backward_error(&residual, &x);
            if error <= 0.5 * MAX_BACKWARD_ERROR {
                let last = *last.get_or_insert(iterations + iterations / 4);
                if error <= TARGET || iterations >= last {
                    break;
                }
            }
            scaled = precondition(&residual)?;
            let next = dot(&residual, &scaled);
            let ratio = next / energy;
            energy = next;
            shift = limit + ratio * shift / (1.0 - step * shift);
            let pieces = direction.par_chunks_mut(PIECE).zip(scaled.par_chunks(PIECE));
            pieces.for_each(|(d, z)| d.iter_mut().zip(z).for_each(|(d, z)| *d = z + ratio * *d));
        }
        // Rounding separates the updated residual from the true one. If that is too large, the iteration starts again from here.
        residual = matrix.multiply(&x);
        residual.iter_mut().zip(load).for_each(|(r, f)| *r = f - *r);
    }
    Ok((x, iterations))
}

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let piece = |(a, b): (&[f64], &[f64])| a.iter().zip(b).map(|(a, b)| a * b).sum();
    let sums: Vec<f64> = a.par_chunks(PIECE).zip(b.par_chunks(PIECE)).map(piece).collect();
    sums.iter().sum()
}

fn product(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.par_iter().zip(b).with_min_len(PIECE).map(|(a, b)| a * b).collect()
}

/// `y + a x`
pub(super) fn add_scaled(y: &mut [f64], a: f64, x: &[f64]) {
    let pieces = y.par_chunks_mut(PIECE).zip(x.par_chunks(PIECE));
    pieces.for_each(|(y, x)| y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x));
}

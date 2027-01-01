use super::{Analysis, ConjugateGradients, LinearSolver, SolveError, SparseCholesky, Structure};
use crate::assembly::SymmetricMatrix;

/// For heat conduction: [`SparseCholesky`] as long as its factor is not too large, and otherwise [`ConjugateGradients`].
///
/// The factor is small for thin parts, in which conjugate gradients converge slowly, and large for compact ones, in which they converge quickly unless there are thin layers of a good conductor. Above the limit,
/// every load case and time step takes an iteration of its own, which can take several times as long as a solution with an existing factor. If there is enough memory for that, choose [`SparseCholesky`] for many of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Automatic {
    /// Largest size of the factor in bytes for the direct solver. The default is 2 GB, which 300 000 nodes of a cube need.
    pub max_factor_bytes: usize,
}

impl Default for Automatic {
    fn default() -> Self {
        Self { max_factor_bytes: 2_000_000_000 }
    }
}

impl LinearSolver for Automatic {
    fn analyse(
        &self,
        matrix: &SymmetricMatrix,
        structure: &Structure<'_>,
    ) -> Result<Box<dyn Analysis>, SolveError> {
        match SparseCholesky.analyse(matrix, structure) {
            Ok(direct) if direct.factor_bytes() <= self.max_factor_bytes => Ok(direct),
            // There may not even be enough memory for the pattern of the factor.
            Ok(_) | Err(SolveError::OutOfMemory { .. }) => {
                ConjugateGradients::default().analyse(matrix, structure)
            }
            Err(error) => Err(error),
        }
    }
}

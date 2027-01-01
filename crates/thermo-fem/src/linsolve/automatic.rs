use super::{
    Analysis, ConjugateGradients, Entity, LinearSolver, Multigrid, SolveError, SparseCholesky, Structure,
};
use crate::assembly::SymmetricMatrix;

/// How much larger the factor may be if there are [nearly incompressible](crate::elastic::Formulation::NearlyIncompressible) regions. Multigrid then needs 5 to 40 times as many iterations.
const NEARLY_INCOMPRESSIBLE: usize = 4;

/// [`SparseCholesky`] as long as its factor is not too large, and otherwise an iterative solver: [`ConjugateGradients`] for heat conduction and [`Multigrid`] for elasticity.
///
/// The factor is small for thin parts, in which iterative solvers converge slowly, and large for compact ones, in which they converge quickly. Above the limit,
/// every load case and time step takes an iteration of its own, which can take several times as long as a solution with an existing factor. If there is enough memory for that, choose [`SparseCholesky`] for many of them,
/// for conduction through thin layers of a good conductor in a compact part, and for large plates of flat elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Automatic {
    /// Largest size of the factor in bytes for the direct solver. The default is 2 GB, which 300 000 nodes of a cube need for conduction and 60 000 for elasticity. It is four times as large
    /// for elasticity with nearly incompressible regions.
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
        let has_bubbles = structure.entities.contains(&Entity::Bubble);
        let factor = if has_bubbles { NEARLY_INCOMPRESSIBLE } else { 1 };
        match SparseCholesky.analyse(matrix, structure) {
            Ok(direct) if direct.factor_bytes() <= self.max_factor_bytes.saturating_mul(factor) => Ok(direct),
            // There may not even be enough memory for the pattern of the factor.
            Ok(_) | Err(SolveError::OutOfMemory { .. }) if structure.is_scalar() => {
                ConjugateGradients::default().analyse(matrix, structure)
            }
            Ok(_) | Err(SolveError::OutOfMemory { .. }) => Multigrid::default().analyse(matrix, structure),
            Err(error) => Err(error),
        }
    }
}

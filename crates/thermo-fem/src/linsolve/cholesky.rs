use std::sync::{Arc, OnceLock};

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt::factor::LltError;
use faer::perm::PermRef;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, LltRef, SymbolicCholesky, SymbolicCholeskyRaw, SymmetricOrdering,
    factorize_symbolic_cholesky,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par, Side};

use super::dissection;
use super::{
    Analysis, Factorization, LinearSolver, Solution, SolveError, Structure, check_finite, check_size,
    check_structure, solve_checked, solve_scaled,
};
use crate::assembly::{Pattern, SymmetricMatrix};

/// Sparse Cholesky factorization. The order of elimination comes from nested dissection, which needs the coordinates in [`Structure`], or from approximate minimum degree if that
/// gives a small problem a smaller factor.
#[derive(Debug, Clone, Copy, Default)]
pub struct SparseCholesky;

/// Size of a factor in bytes up to which minimum degree is tried too. For wires, coils and other parts of a few cells in their section, its factor can be half as large, which makes
/// each step of a transient problem faster. Their factors are small, and so is the time for another analysis. For larger factors, it takes longer and gains nothing.
const SMALL_FACTOR: usize = 300_000_000;

/// Smallest accepted pivot relative to its diagonal entry in the matrix.
///
/// For a positive definite matrix scaled to a unit diagonal, no pivot is below 1/κ with the condition number κ. A
/// smaller one than this limit means κ > 1e11, so that rounding could change the solution by κ ε > 1e-5. Pivots
/// that should be zero come out at up to about 1e-12 for conductances that differ by a factor of 10⁴.
const MIN_RELATIVE_PIVOT: f64 = 1e-11;

/// Pattern of the matrix and of its factor, shared by all factorizations.
struct Symbolic {
    pattern: Arc<Pattern>,
    factor: SymbolicCholesky<usize>,
}

pub(super) struct CholeskyAnalysis(Arc<Symbolic>);

pub(super) struct CholeskyFactorization {
    symbolic: Arc<Symbolic>,
    matrix: SymmetricMatrix,
    factor: Vec<f64>,
    /// Result of [`check_held`], once it is needed.
    held: OnceLock<Result<(), SolveError>>,
}

impl LinearSolver for SparseCholesky {
    fn analyse(
        &self,
        matrix: &SymmetricMatrix,
        structure: &Structure<'_>,
    ) -> Result<Box<dyn Analysis>, SolveError> {
        Ok(Box::new(CholeskyAnalysis::new(matrix, structure)?))
    }
}

impl CholeskyAnalysis {
    pub(super) fn new(matrix: &SymmetricMatrix, structure: &Structure<'_>) -> Result<Self, SolveError> {
        check_structure(matrix, structure)?;
        let order = dissection::order(matrix, structure);
        let mut positions = vec![0; order.len()];
        order.iter().enumerate().for_each(|(position, &unknown)| positions[unknown] = position);
        let order = PermRef::new_checked(&order, &positions, order.len());
        let mut factor = symbolic(matrix, SymmetricOrdering::Custom(order))?;
        if factor.len_val() * size_of::<f64>() < SMALL_FACTOR {
            let other = symbolic(matrix, SymmetricOrdering::Amd)?;
            if other.len_val() < factor.len_val() {
                factor = other;
            }
        }
        Ok(Self(Arc::new(Symbolic { pattern: Arc::clone(matrix.pattern()), factor })))
    }
}

/// Pattern of the factor for an order of elimination.
fn symbolic(
    matrix: &SymmetricMatrix,
    order: SymmetricOrdering<'_, usize>,
) -> Result<SymbolicCholesky<usize>, SolveError> {
    factorize_symbolic_cholesky(pattern(matrix), Side::Upper, order, CholeskySymbolicParams::default())
        // The only other error, an index overflow, means that no memory could hold the factor either.
        .map_err(|_| SolveError::OutOfMemory { bytes: size_of_val(matrix.columns()) })
}

impl Analysis for CholeskyAnalysis {
    fn name(&self) -> &'static str {
        "sparse Cholesky"
    }

    fn factor_bytes(&self) -> usize {
        self.0.factor.len_val() * size_of::<f64>()
    }

    fn factorize(&self, matrix: SymmetricMatrix) -> Result<Box<dyn Factorization>, SolveError> {
        Ok(Box::new(self.factors(matrix)?))
    }
}

impl CholeskyAnalysis {
    pub(super) fn factors(&self, matrix: SymmetricMatrix) -> Result<CholeskyFactorization, SolveError> {
        let symbolic = &self.0;
        check_size("the matrix", symbolic.factor.nrows(), matrix.size())?;
        if symbolic.pattern != *matrix.pattern() {
            return Err(SolveError::Pattern);
        }
        check_finite("the matrix", matrix.values())?;

        let mut factor = zeros(symbolic.factor.len_val())?;
        let par = Par::rayon(0);
        let mut memory =
            workspace(symbolic.factor.factorize_numeric_llt_scratch::<f64>(par, Default::default()))?;
        let result = symbolic.factor.factorize_numeric_llt(
            &mut factor,
            SparseColMatRef::new(pattern(&matrix), matrix.values()),
            Side::Upper,
            Default::default(),
            par,
            MemStack::new(&mut memory),
            Default::default(),
        );
        // Position in the order of elimination. faer counts it from one in simplicial factorizations.
        let failure = match (result, symbolic.factor.raw()) {
            (Ok(_), _) => symbolic.first_small_pivot(&factor, &matrix),
            (Err(LltError::NonPositivePivot { index }), SymbolicCholeskyRaw::Simplicial(_)) => {
                Some(index - 1)
            }
            (Err(LltError::NonPositivePivot { index }), SymbolicCholeskyRaw::Supernodal(_)) => Some(index),
        };
        match failure {
            Some(position) => Err(SolveError::NotPositiveDefinite { unknown: symbolic.unknown(position) }),
            None => Ok(CholeskyFactorization {
                symbolic: Arc::clone(symbolic),
                matrix,
                factor,
                held: OnceLock::new(),
            }),
        }
    }
}

impl Symbolic {
    /// Unknown eliminated at a position.
    fn unknown(&self, position: usize) -> usize {
        self.factor.perm().map_or(position, |order| order.arrays().0[position])
    }

    /// Position of the first pivot below [`MIN_RELATIVE_PIVOT`].
    fn first_small_pivot(&self, factor: &[f64], matrix: &SymmetricMatrix) -> Option<usize> {
        let is_small = |position: usize, root: f64| {
            let unknown = self.unknown(position);
            let diagonal: f64 =
                matrix.row(unknown).filter(|entry| entry.0 == unknown).map(|entry| entry.1).sum();
            root * root < MIN_RELATIVE_PIVOT * diagonal
        };
        match self.factor.raw() {
            // The diagonal entry comes first in each column.
            SymbolicCholeskyRaw::Simplicial(columns) => {
                let starts = &columns.col_ptr()[..matrix.size()];
                starts.iter().enumerate().find(|(j, start)| is_small(*j, factor[**start])).map(|(j, _)| j)
            }
            // Each block of columns is a dense matrix stored by columns, with the diagonal block on top.
            SymbolicCholeskyRaw::Supernodal(blocks) => {
                let bounds = blocks.supernode_begin().iter().zip(blocks.supernode_end());
                let values = blocks.col_ptr_for_val().windows(2);
                bounds.zip(values).find_map(|((&begin, &end), values)| {
                    let rows = (values[1] - values[0]) / (end - begin);
                    (begin..end).find(|&j| is_small(j, factor[values[0] + (j - begin) * (rows + 1)]))
                })
            }
        }
    }
}

impl Factorization for CholeskyFactorization {
    fn matrix(&self) -> &SymmetricMatrix {
        &self.matrix
    }

    fn solve(&self, load: &[f64]) -> Result<Solution, SolveError> {
        // No pivot is small if a motion that is hardly held involves many unknowns, like that of a part on a hinge.
        solve_checked(self, &self.held, load)
    }

    fn solve_correction(&self, load: &[f64]) -> Result<Solution, SolveError> {
        solve_scaled(&self.matrix, load, |load| Ok((self.substitute(load)?, 0)))
    }
}

impl CholeskyFactorization {
    /// Solves without checking the result.
    pub(super) fn substitute(&self, load: &[f64]) -> Result<Vec<f64>, SolveError> {
        let mut values = load.to_vec();
        let par = Par::rayon(0);
        let mut memory = workspace(self.symbolic.factor.solve_in_place_scratch::<f64>(1, par))?;
        LltRef::new(&self.symbolic.factor, &self.factor).solve_in_place_with_conj(
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut values, load.len(), 1),
            par,
            MemStack::new(&mut memory),
        );
        Ok(values)
    }
}

/// The rows of a symmetric matrix are its columns.
fn pattern(matrix: &SymmetricMatrix) -> SymbolicSparseColMatRef<'_, usize> {
    SymbolicSparseColMatRef::new_checked(
        matrix.size(),
        matrix.size(),
        matrix.row_starts(),
        None,
        matrix.columns(),
    )
}

fn zeros(len: usize) -> Result<Vec<f64>, SolveError> {
    let mut values = Vec::new();
    let out_of_memory = |_| SolveError::OutOfMemory { bytes: len.saturating_mul(size_of::<f64>()) };
    values.try_reserve_exact(len).map_err(out_of_memory)?;
    values.resize(len, 0.0);
    Ok(values)
}

fn workspace(size: StackReq) -> Result<MemBuffer, SolveError> {
    MemBuffer::try_new(size).map_err(|_| SolveError::OutOfMemory { bytes: size.unaligned_bytes_required() })
}

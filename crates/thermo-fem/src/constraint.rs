//! Prescribed values, eliminated from the system so that its matrix stays symmetric positive definite
//! (book chapter "Linear solvers").

use crate::assembly::SymmetricMatrix;

#[cfg(test)]
mod tests;

/// Division of the unknowns into prescribed and free ones. It does not hold the prescribed values, because load
/// cases that share a matrix may differ in them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Elimination {
    /// Indices of the free unknowns in the full system, ascending.
    free: Vec<usize>,
    /// Size of the full system.
    size: usize,
}

impl Elimination {
    /// Eliminates the unknowns `prescribed`, in any order and possibly repeated, from a system of size `size`.
    ///
    /// # Panics
    /// If an index is not below `size`.
    pub(crate) fn new(size: usize, prescribed: &[usize]) -> Self {
        let mut is_free = vec![true; size];
        for &index in prescribed {
            is_free[index] = false;
        }
        Self { free: (0..size).filter(|&index| is_free[index]).collect(), size }
    }

    /// Indices of the free unknowns in the full system, ascending. Their positions here are the indices in the
    /// reduced system.
    pub(crate) fn free(&self) -> &[usize] {
        &self.free
    }

    /// Rows and columns of the free unknowns.
    ///
    /// # Panics
    /// If the matrix does not have the size of the full system. The methods below also panic if a vector does not
    /// have the length of its system.
    pub(crate) fn reduce_matrix(&self, matrix: &SymmetricMatrix) -> SymmetricMatrix {
        assert_eq!(matrix.size(), self.size, "matrix size");
        matrix.submatrix(&self.free)
    }

    /// Right-hand side of the reduced system, `f - K g` for the free unknowns. `values` is `g`: the prescribed
    /// values at their indices in the full system; its entries for free unknowns are ignored.
    pub(crate) fn reduce_load(&self, matrix: &SymmetricMatrix, load: &[f64], values: &[f64]) -> Vec<f64> {
        assert_eq!(load.len(), self.size, "load length");
        let prescribed = self.expand(&vec![0.0; self.free.len()], values);
        let held = matrix.multiply(&prescribed);
        self.free.iter().map(|&i| load[i] - held[i]).collect()
    }

    /// Full solution from the solution of the reduced system and the prescribed `values`.
    pub(crate) fn expand(&self, reduced: &[f64], values: &[f64]) -> Vec<f64> {
        assert_eq!(reduced.len(), self.free.len(), "length of the reduced solution");
        assert_eq!(values.len(), self.size, "number of prescribed values");
        let mut full = values.to_vec();
        for (&index, &value) in self.free.iter().zip(reduced) {
            full[index] = value;
        }
        full
    }

    /// `K u - f`: what has to be supplied at each prescribed unknown to hold its value, such as heat in W. Exactly
    /// zero for free unknowns.
    pub(crate) fn reactions(&self, matrix: &SymmetricMatrix, load: &[f64], solution: &[f64]) -> Vec<f64> {
        assert_eq!(matrix.size(), self.size, "matrix size");
        assert_eq!(load.len(), self.size, "load length");
        let mut reactions = matrix.multiply(solution);
        for (reaction, load) in reactions.iter_mut().zip(load) {
            *reaction -= load;
        }
        for &index in &self.free {
            reactions[index] = 0.0;
        }
        reactions
    }
}

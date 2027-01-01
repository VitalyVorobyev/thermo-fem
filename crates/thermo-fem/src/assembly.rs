//! Global sparse matrices, assembled in parallel with results that do not depend on the thread count.

use std::sync::Arc;

use rayon::prelude::*;

/// Groups whose local matrices are held in memory at a time: enough work to spread over the threads, and
/// little memory even for the 30 x 30 matrices of quadratic elasticity elements.
const BATCH: usize = 4096;
/// Smallest number of rows handled by one task.
const MIN_ROWS: usize = 1024;
/// Largest number of row blocks. Every block looks at all groups, so their number must not grow with the mesh.
const MAX_BLOCKS: usize = 64;

/// Sparse symmetric matrix with both triangles stored, by rows with ascending column indices.
#[derive(Debug, Clone, PartialEq)]
pub struct SymmetricMatrix {
    pattern: Arc<Pattern>,
    values: Vec<f64>,
}

/// Positions of the entries, shared by copies of a matrix and by factorizations.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Pattern {
    row_starts: Vec<usize>,
    columns: Vec<usize>,
}

impl SymmetricMatrix {
    /// Zero matrix of size `size` with an entry for every pair of indices that occur together in one of
    /// `groups`, and for the diagonal.
    ///
    /// # Panics
    /// If an index is not below `size`.
    pub fn with_pattern<'a>(size: usize, groups: impl IntoIterator<Item = &'a [usize]>) -> Self {
        let mut rows: Vec<Vec<usize>> = (0..size).map(|row| vec![row]).collect();
        for group in groups {
            assert!(group.iter().all(|&index| index < size), "index out of range");
            for &row in group {
                rows[row].extend(group);
            }
        }
        rows.par_iter_mut().for_each(|row| {
            row.sort_unstable();
            row.dedup();
        });
        let mut row_starts = vec![0];
        let mut columns = Vec::with_capacity(rows.iter().map(Vec::len).sum());
        for row in &rows {
            columns.extend(row);
            row_starts.push(columns.len());
        }
        let values = vec![0.0; columns.len()];
        Self { pattern: Arc::new(Pattern { row_starts, columns }), values }
    }

    /// Zero matrix for `size` entities with `components` unknowns each, numbered `components * entity + component`. All unknowns of
    /// entities that occur together in one of `groups` are connected.
    ///
    /// # Panics
    /// If an index is not below `size`.
    pub fn with_block_pattern<'a>(
        size: usize,
        components: usize,
        groups: impl IntoIterator<Item = &'a [usize]>,
    ) -> Self {
        let entities = Self::with_pattern(size, groups);
        let mut row_starts = vec![0];
        let mut columns = Vec::with_capacity(entities.columns().len() * components * components);
        for entity in 0..size {
            for _ in 0..components {
                for (other, _) in entities.row(entity) {
                    columns.extend((0..components).map(|component| components * other + component));
                }
                row_starts.push(columns.len());
            }
        }
        let values = vec![0.0; columns.len()];
        Self { pattern: Arc::new(Pattern { row_starts, columns }), values }
    }

    /// Rows and columns `kept`, which must ascend, renumbered by their positions there.
    pub(crate) fn submatrix(&self, kept: &[usize]) -> Self {
        let mut position = vec![None; self.size()];
        for (new, &old) in kept.iter().enumerate() {
            position[old] = Some(new);
        }
        let (mut row_starts, mut columns, mut values) = (vec![0], Vec::new(), Vec::new());
        for &row in kept {
            for (column, value) in self.row(row) {
                if let Some(column) = position[column] {
                    columns.push(column);
                    values.push(value);
                }
            }
            row_starts.push(columns.len());
        }
        Self { pattern: Arc::new(Pattern { row_starts, columns }), values }
    }

    /// Positions of the entries.
    pub(crate) fn pattern(&self) -> &Arc<Pattern> {
        &self.pattern
    }

    /// Column indices and values of a row.
    pub(crate) fn row(&self, row: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let Pattern { row_starts, columns } = &*self.pattern;
        let range = row_starts[row]..row_starts[row + 1];
        columns[range.clone()].iter().copied().zip(self.values[range].iter().copied())
    }

    /// Entry on the diagonal.
    pub(crate) fn diagonal(&self, row: usize) -> f64 {
        self.row(row).find(|(column, _)| *column == row).map_or(0.0, |(_, value)| value)
    }

    /// Largest sum of absolute values in a row.
    pub(crate) fn norm(&self) -> f64 {
        let row_sum = |row| self.row(row).map(|(_, value)| value.abs()).sum::<f64>();
        (0..self.size()).map(row_sum).fold(0.0, f64::max)
    }

    /// Number of rows.
    pub fn size(&self) -> usize {
        self.pattern.row_starts.len() - 1
    }

    /// Start of each row in [`columns`](Self::columns) and [`values`](Self::values), then their length.
    pub fn row_starts(&self) -> &[usize] {
        &self.pattern.row_starts
    }

    /// Column indices of all rows.
    pub fn columns(&self) -> &[usize] {
        &self.pattern.columns
    }

    /// Values of all rows.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Adds one symmetric `N` x `N` matrix per group of indices, computed in parallel by
    /// `local(position in groups)`. Contributions to an entry are summed in the order of `groups`, so the
    /// result is the same bit for bit for any number of threads. Returns the error of the first group that
    /// fails.
    ///
    /// Only the diagonal and the entries above it are read from a local matrix, so that round-off in `local`
    /// cannot make the sum unsymmetric.
    ///
    /// After an error the matrix holds an unspecified part of the contributions.
    ///
    /// # Panics
    /// If two indices of a group are not a pair of the pattern.
    pub fn add<const N: usize, E: Send>(
        &mut self,
        groups: &[[usize; N]],
        local: impl Fn(usize) -> Result<[[f64; N]; N], E> + Sync,
    ) -> Result<(), E> {
        let Pattern { row_starts, columns } = &*self.pattern;
        // One slice of values per block of rows, so that threads never write to the same entry.
        let size = row_starts.len() - 1;
        let block_rows = size.div_ceil(MAX_BLOCKS).max(MIN_ROWS);
        let mut blocks = Vec::with_capacity(MAX_BLOCKS);
        let mut rest = self.values.as_mut_slice();
        for first in (0..size).step_by(block_rows) {
            let last = (first + block_rows).min(size);
            let (block, tail) = rest.split_at_mut(row_starts[last] - row_starts[first]);
            blocks.push((first..last, block));
            rest = tail;
        }
        for (batch, groups) in groups.chunks(BATCH).enumerate() {
            assert!(groups.iter().flatten().all(|&index| index < size), "index out of range");
            let results: Vec<_> =
                (0..groups.len()).into_par_iter().map(|g| local(batch * BATCH + g)).collect();
            let matrices = results.into_iter().collect::<Result<Vec<_>, E>>()?;
            // Every block goes through all groups in order and picks its own rows.
            blocks.par_iter_mut().for_each(|(rows, values)| {
                let offset = row_starts[rows.start];
                for (group, matrix) in groups.iter().zip(&matrices) {
                    for (a, &row) in group.iter().enumerate() {
                        if !rows.contains(&row) {
                            continue;
                        }
                        let range = row_starts[row]..row_starts[row + 1];
                        for (b, column) in group.iter().enumerate() {
                            let position = columns[range.clone()].binary_search(column);
                            let position = position.expect("pair of indices in the pattern");
                            values[range.start - offset + position] += matrix[a.min(b)][a.max(b)];
                        }
                    }
                }
            });
        }
        Ok(())
    }

    /// `self + factor * other`.
    ///
    /// # Panics
    /// If the matrices have different patterns.
    pub fn plus_scaled(&self, factor: f64, other: &Self) -> Self {
        assert!(self.pattern == other.pattern, "patterns of the matrices");
        let values = self.values.iter().zip(&other.values).map(|(a, b)| a + factor * b).collect();
        Self { pattern: Arc::clone(&self.pattern), values }
    }

    /// Zero matrix with the same pattern.
    pub fn zeroed(&self) -> Self {
        Self { pattern: Arc::clone(&self.pattern), values: vec![0.0; self.values.len()] }
    }

    /// Product with a vector.
    ///
    /// # Panics
    /// If the length of `x` is not the size of the matrix.
    pub fn multiply(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.size(), "vector length");
        let row = |row| self.row(row).map(|(column, value)| value * x[column]).sum();
        (0..self.size()).into_par_iter().map(row).collect()
    }
}

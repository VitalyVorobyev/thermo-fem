//! Global sparse matrices, assembled in parallel with results that do not depend on the thread count.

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
    row_starts: Vec<usize>,
    columns: Vec<usize>,
    values: Vec<f64>,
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
        Self { row_starts, values: vec![0.0; columns.len()], columns }
    }

    /// Number of rows.
    pub fn size(&self) -> usize {
        self.row_starts.len() - 1
    }

    /// Start of each row in [`columns`](Self::columns) and [`values`](Self::values), then their length.
    pub fn row_starts(&self) -> &[usize] {
        &self.row_starts
    }

    /// Column indices of all rows.
    pub fn columns(&self) -> &[usize] {
        &self.columns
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
        let (row_starts, columns) = (&self.row_starts, &self.columns);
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

    /// Product with a vector.
    ///
    /// # Panics
    /// If the length of `x` is not the size of the matrix.
    pub fn multiply(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.size(), "vector length");
        let row = |bounds: &[usize]| {
            let range = bounds[0]..bounds[1];
            self.columns[range.clone()].iter().zip(&self.values[range]).map(|(&c, v)| v * x[c]).sum()
        };
        self.row_starts.par_windows(2).map(row).collect()
    }
}

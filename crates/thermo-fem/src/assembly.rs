//! Global sparse matrices, assembled in parallel with results that do not depend on the thread count.

use std::ops::Range;
use std::sync::Arc;

use rayon::prelude::*;

/// Groups whose local matrices are held in memory at a time: enough work to spread over the threads, and
/// little memory even for the 30 x 30 matrices of quadratic elasticity elements.
const BATCH: usize = 4096;
/// Smallest number of rows in a block.
const MIN_ROWS: usize = 64;
/// Largest number of row blocks. Elements that follow each other share rows, so a batch fills only a small part of the matrix, which should still contain enough blocks for
/// all threads.
const MAX_BLOCKS: usize = 1024;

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

impl Pattern {
    /// Pattern with the given number of entries in each row, whose columns `fill` writes, ascending.
    fn new(
        size: usize,
        length: impl Fn(usize) -> usize + Sync,
        fill: impl Fn(usize, &mut [usize]) + Sync,
    ) -> Self {
        let mut row_starts = vec![0; size + 1];
        row_starts[1..].par_iter_mut().enumerate().for_each(|(row, slot)| *slot = length(row));
        (0..size).for_each(|row| row_starts[row + 1] += row_starts[row]);
        let mut columns = vec![0; row_starts[size]];
        blocks(&row_starts, &mut columns).into_par_iter().for_each(|(rows, columns)| {
            let offset = row_starts[rows.start];
            for row in rows {
                fill(row, &mut columns[row_starts[row] - offset..row_starts[row + 1] - offset]);
            }
        });
        Self { row_starts, columns }
    }

    /// Number of rows.
    pub(crate) fn size(&self) -> usize {
        self.row_starts.len() - 1
    }

    /// Number of entries.
    pub(crate) fn entries(&self) -> usize {
        self.columns.len()
    }
}

/// Number of rows in each block of a matrix.
fn block_rows(size: usize) -> usize {
    size.div_ceil(MAX_BLOCKS).max(MIN_ROWS)
}

/// Divides the entries of a matrix into blocks of rows, one slice for each, so that threads never write to the same entry.
fn blocks<'v, T>(row_starts: &[usize], mut entries: &'v mut [T]) -> Vec<(Range<usize>, &'v mut [T])> {
    let size = row_starts.len() - 1;
    let block_rows = block_rows(size);
    let mut blocks = Vec::with_capacity(MAX_BLOCKS);
    for first in (0..size).step_by(block_rows) {
        let last = (first + block_rows).min(size);
        let (block, rest) = entries.split_at_mut(row_starts[last] - row_starts[first]);
        blocks.push((first..last, block));
        entries = rest;
    }
    blocks
}

impl SymmetricMatrix {
    /// Zero matrix of size `size` with an entry for every pair of indices that occur together in one of
    /// `groups`, and for the diagonal.
    ///
    /// # Panics
    /// If an index is not below `size`.
    pub fn with_pattern<'a>(size: usize, groups: impl IntoIterator<Item = &'a [usize]>) -> Self {
        let groups: Vec<&[usize]> = groups.into_iter().collect();
        assert!(groups.iter().all(|group| group.iter().all(|&index| index < size)), "index out of range");
        // Groups of each index.
        let mut starts = vec![0; size + 1];
        groups.iter().copied().flatten().for_each(|&index| starts[index + 1] += 1);
        (0..size).for_each(|index| starts[index + 1] += starts[index]);
        let mut next = starts.clone();
        let mut groups_of = vec![0; starts[size]];
        for (g, group) in groups.iter().enumerate() {
            for &index in *group {
                groups_of[next[index]] = g;
                next[index] += 1;
            }
        }
        // Entities connected to each of some rows, one after the other, and the end of each row. A list for each row would take longer to release than to fill.
        let connected = |first: usize| {
            let rows = first..(first + block_rows(size)).min(size);
            let (mut columns, mut ends, mut row_columns) = (Vec::new(), vec![0], Vec::new());
            for row in rows {
                row_columns.clear();
                row_columns.push(row);
                let groups_of_row = groups_of[starts[row]..starts[row + 1]].iter();
                groups_of_row.for_each(|&g| row_columns.extend(groups[g]));
                row_columns.sort_unstable();
                row_columns.dedup();
                columns.extend_from_slice(&row_columns);
                ends.push(columns.len());
            }
            (columns, ends)
        };
        let firsts: Vec<_> = (0..size).step_by(block_rows(size)).collect();
        let blocks: Vec<_> = firsts.into_par_iter().map(connected).collect();
        let row = |row: usize| {
            let (columns, ends) = &blocks[row / block_rows(size)];
            let i = row % block_rows(size);
            &columns[ends[i]..ends[i + 1]]
        };
        Self::zero(Pattern::new(size, |i| row(i).len(), |i, columns| columns.copy_from_slice(row(i))))
    }

    fn zero(pattern: Pattern) -> Self {
        let values = vec![0.0; pattern.columns.len()];
        Self { pattern: Arc::new(pattern), values }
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
        let Pattern { row_starts, columns } = &*entities.pattern;
        let connected = |row: usize| &columns[row_starts[row / components]..row_starts[row / components + 1]];
        let fill = |row: usize, columns: &mut [usize]| {
            for (columns, other) in columns.chunks_mut(components).zip(connected(row)) {
                columns.iter_mut().enumerate().for_each(|(i, column)| *column = components * other + i);
            }
        };
        Self::zero(Pattern::new(components * size, |row| components * connected(row).len(), fill))
    }

    /// Matrix from the start of each row, and the ascending columns and values of all rows, which must be symmetric.
    pub(crate) fn from_rows(row_starts: Vec<usize>, columns: Vec<usize>, values: Vec<f64>) -> Self {
        Self { pattern: Arc::new(Pattern { row_starts, columns }), values }
    }

    /// Matrix from the entries on and above the diagonal of each row, with ascending columns.
    pub(crate) fn from_upper_rows(rows: &[Vec<(usize, f64)>]) -> Self {
        let mut row_starts = vec![0; rows.len() + 1];
        for (row, entries) in rows.iter().enumerate() {
            row_starts[row + 1] += entries.len();
            let below = entries.iter().filter(|(column, _)| *column > row);
            below.for_each(|&(column, _)| row_starts[column + 1] += 1);
        }
        (0..rows.len()).for_each(|row| row_starts[row + 1] += row_starts[row]);
        let count = row_starts[rows.len()];
        let (mut columns, mut values, mut next) = (vec![0; count], vec![0.0; count], row_starts.clone());
        let mut write = |row: usize, column: usize, value: f64| {
            (columns[next[row]], values[next[row]]) = (column, value);
            next[row] += 1;
        };
        // Rows above write first, so the columns of every row ascend.
        for (row, entries) in rows.iter().enumerate() {
            for &(column, value) in entries {
                write(row, column, value);
                if column > row {
                    write(column, row, value);
                }
            }
        }
        Self::from_rows(row_starts, columns, values)
    }

    /// Rows and columns `kept`, which must ascend, renumbered by their positions there.
    pub(crate) fn submatrix(&self, kept: &[usize]) -> Self {
        let mut position = vec![None; self.size()];
        for (new, &old) in kept.iter().enumerate() {
            position[old] = Some(new);
        }
        let entries = |row: usize| {
            self.row(kept[row]).filter_map(|(column, value)| position[column].map(|column| (column, value)))
        };
        let fill = |row: usize, columns: &mut [usize]| {
            columns.iter_mut().zip(entries(row)).for_each(|(slot, (column, _))| *slot = column);
        };
        let mut matrix = Self::zero(Pattern::new(kept.len(), |row| entries(row).count(), fill));
        let Pattern { row_starts, .. } = &*matrix.pattern;
        blocks(row_starts, &mut matrix.values).into_par_iter().for_each(|(rows, values)| {
            let all = rows.flat_map(entries);
            values.iter_mut().zip(all).for_each(|(slot, (_, value))| *slot = value);
        });
        matrix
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
    /// # Errors
    /// That of `local` for the first group that fails.
    ///
    /// # Panics
    /// If two indices of a group are not a pair of the pattern.
    pub fn add<const N: usize, E: Send>(
        &mut self,
        groups: &[[usize; N]],
        local: impl Fn(usize) -> Result<[[f64; N]; N], E> + Sync,
    ) -> Result<(), E> {
        let Pattern { row_starts, columns } = &*self.pattern;
        let size = row_starts.len() - 1;
        let mut blocks = blocks(row_starts, &mut self.values);
        // Used for all batches, because one thread alone would allocate and copy them.
        let mut matrices = vec![[[0.0; N]; N]; groups.len().min(BATCH)];
        for (batch, groups) in groups.chunks(BATCH).enumerate() {
            assert!(groups.iter().flatten().all(|&index| index < size), "index out of range");
            let fill = |(g, matrix): (usize, &mut _)| local(batch * BATCH + g).map(|found| *matrix = found);
            let results: Vec<Result<(), E>> =
                matrices[..groups.len()].par_iter_mut().enumerate().map(fill).collect();
            results.into_iter().collect::<Result<(), E>>()?;
            // Rows of the groups by block, in the order of the groups.
            let mut rows_of: Vec<Vec<(u32, u32)>> = vec![Vec::new(); blocks.len()];
            for (g, group) in groups.iter().enumerate() {
                for (a, &row) in group.iter().enumerate() {
                    rows_of[row / block_rows(size)].push((g as u32, a as u32));
                }
            }
            // One task for each block with work. Otherwise a thread could get all of them, as neighbours in the list.
            let filled: Vec<_> =
                blocks.iter_mut().zip(&rows_of).filter(|(_, members)| !members.is_empty()).collect();
            filled.into_par_iter().with_max_len(1).for_each(|((rows, values), members)| {
                let offset = row_starts[rows.start];
                for &(g, a) in members {
                    let (group, matrix, a) = (&groups[g as usize], &matrices[g as usize], a as usize);
                    let range = row_starts[group[a]]..row_starts[group[a] + 1];
                    let columns = &columns[range.clone()];
                    let values = &mut values[range.start - offset..range.end - offset];
                    // The unknowns of a node often follow each other.
                    let mut next = 0;
                    for (b, column) in group.iter().enumerate() {
                        let position = if columns.get(next) == Some(column) {
                            next
                        } else {
                            columns.binary_search(column).expect("pair of indices in the pattern")
                        };
                        values[position] += matrix[a.min(b)][a.max(b)];
                        next = position + 1;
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
    pub(crate) fn plus_scaled(&self, factor: f64, other: &Self) -> Self {
        assert!(self.pattern == other.pattern, "patterns of the matrices");
        let values = self.values.iter().zip(&other.values).map(|(a, b)| a + factor * b).collect();
        Self { pattern: Arc::clone(&self.pattern), values }
    }

    /// Zero matrix with the same pattern.
    pub(crate) fn zeroed(&self) -> Self {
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

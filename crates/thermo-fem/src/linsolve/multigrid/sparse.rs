//! Rectangular sparse matrices, and the products that coarse levels need.

use rayon::prelude::*;

use crate::assembly::SymmetricMatrix;

/// Rows handled by one task.
const ROWS: usize = 2048;

/// Sparse matrix by rows, with ascending columns.
#[derive(Clone)]
pub(super) struct Sparse {
    columns: usize,
    starts: Vec<usize>,
    indices: Vec<u32>,
    values: Vec<f64>,
}

/// Some consecutive rows: the number of entries of each, their columns and values.
#[derive(Default)]
pub(super) struct Rows {
    pub lengths: Vec<usize>,
    pub indices: Vec<u32>,
    pub values: Vec<f64>,
}

impl Sparse {
    /// Joins groups of rows in their order.
    pub fn new(columns: usize, groups: Vec<Rows>) -> Self {
        let mut starts = vec![0];
        for length in groups.iter().flat_map(|group| &group.lengths) {
            starts.push(starts[starts.len() - 1] + length);
        }
        let count = starts[starts.len() - 1];
        let (mut indices, mut values) = (Vec::with_capacity(count), Vec::with_capacity(count));
        for group in groups {
            indices.extend(group.indices);
            values.extend(group.values);
        }
        Self { columns, starts, indices, values }
    }

    pub fn rows(&self) -> usize {
        self.starts.len() - 1
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn row(&self, row: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let range = self.starts[row]..self.starts[row + 1];
        let indices = self.indices[range.clone()].iter().map(|&index| index as usize);
        indices.zip(self.values[range].iter().copied())
    }

    pub fn multiply(&self, x: &[f64]) -> Vec<f64> {
        let row = |row| self.row(row).map(|(column, value)| value * x[column]).sum();
        (0..self.rows()).into_par_iter().with_min_len(ROWS).map(row).collect()
    }

    pub fn transposed(&self) -> Self {
        let mut starts = vec![0; self.columns + 1];
        self.indices.iter().for_each(|&column| starts[column as usize + 1] += 1);
        (0..self.columns).for_each(|column| starts[column + 1] += starts[column]);
        let mut next = starts.clone();
        let (mut indices, mut values) = (vec![0; self.indices.len()], vec![0.0; self.values.len()]);
        for row in 0..self.rows() {
            for (column, value) in self.row(row) {
                indices[next[column]] = row as u32;
                values[next[column]] = value;
                next[column] += 1;
            }
        }
        Self { columns: self.rows(), starts, indices, values }
    }

    /// `A B`, with `rows` rows of `A` given by `row`.
    pub fn product<I: Iterator<Item = (usize, f64)>>(
        rows: usize,
        row: impl Fn(usize) -> I + Sync,
        b: &Sparse,
    ) -> Self {
        let starts: Vec<usize> = (0..rows).step_by(ROWS).collect();
        // For every column the last row that had an entry there, and its value. No row occurs twice, so threads can use the memory for several groups.
        let memory = || vec![(usize::MAX, 0.0_f64); b.columns];
        let group = |entries: &mut Vec<(usize, f64)>, start: usize| {
            let mut group = Rows::default();
            for i in start..(start + ROWS).min(rows) {
                let first = group.indices.len();
                for (k, a) in row(i) {
                    for (column, value) in b.row(k) {
                        let entry = &mut entries[column];
                        if entry.0 != i {
                            *entry = (i, 0.0);
                            group.indices.push(column as u32);
                        }
                        entry.1 += a * value;
                    }
                }
                group.indices[first..].sort_unstable();
                group.values.extend(group.indices[first..].iter().map(|&column| entries[column as usize].1));
                group.lengths.push(group.indices.len() - first);
            }
            group
        };
        Self::new(b.columns, starts.into_par_iter().map_init(memory, group).collect())
    }

    /// `Pᵀ A P`, where `self` is `P`.
    pub fn coarse_matrix(&self, transposed: &Sparse, matrix: &SymmetricMatrix) -> SymmetricMatrix {
        let product = Self::product(self.rows(), |row| matrix.row(row), self);
        let Self { starts, indices, mut values, .. } =
            Self::product(self.columns, |row| transposed.row(row), &product);
        // If a stiff part moves like a rigid body in a soft one, its large entries cancel, and their rounding errors make the two triangles of the small result differ. The
        // direct solver reads only the upper one.
        for row in 0..self.columns {
            for entry in starts[row]..starts[row + 1] {
                let column = indices[entry] as usize;
                if column >= row {
                    break;
                }
                let above = starts[column]..starts[column + 1];
                let place = indices[above.clone()].partition_point(|&other| (other as usize) < row);
                values[entry] = values[above.start + place];
            }
        }
        SymmetricMatrix::from_rows(starts, indices.into_iter().map(|index| index as usize).collect(), values)
    }
}

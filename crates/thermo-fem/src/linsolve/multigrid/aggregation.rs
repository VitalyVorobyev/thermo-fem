//! Coarse levels by smoothed aggregation.

use rayon::prelude::*;

use super::smoother::Blocks;
use super::sparse::{Rows, Sparse};
use super::{MOTIONS, Motion};
use crate::assembly::SymmetricMatrix;

/// Motions of an aggregate whose part that is independent of the ones before is smaller than this, relative to the motion itself, are left out. A single node has no rotation, and nodes on a line have one less.
const INDEPENDENT: f64 = 1e-8;

/// Groups the nodes into aggregates of strongly connected ones, and returns the aggregate of every node and their number.
///
/// The connection of two nodes is strong if the Frobenius norm of their block is at least `threshold` times the geometric mean of those of their diagonal blocks. So aggregates follow the strong direction
/// in flat elements, and do not combine a soft part with a stiff one.
pub(super) fn aggregate(matrix: &SymmetricMatrix, nodes: &[usize], threshold: f64) -> (Vec<usize>, usize) {
    let count = nodes.len() - 1;
    let mut node_of = vec![0; matrix.size()];
    (0..count).for_each(|node| node_of[nodes[node]..nodes[node + 1]].fill(node));
    // Squares of the norms of all blocks in the rows of a node, by ascending column.
    let blocks = |node: usize| {
        let entries = (nodes[node]..nodes[node + 1]).flat_map(|row| matrix.row(row));
        let mut entries: Vec<(usize, f64)> = entries.map(|(c, value)| (node_of[c], value * value)).collect();
        entries.sort_by_key(|entry| entry.0);
        entries.dedup_by(|next, sum| {
            let is_same = next.0 == sum.0;
            if is_same {
                sum.1 += next.1;
            }
            is_same
        });
        entries
    };
    let own = |node| blocks(node).into_iter().find(|entry| entry.0 == node).map_or(0.0, |entry| entry.1);
    let diagonal: Vec<f64> = (0..count).into_par_iter().map(own).collect();
    let strong = |node: usize| {
        let mut entries = blocks(node);
        let is_strong = |&(other, square): &(usize, f64)| {
            let limit = threshold * threshold * diagonal[node].sqrt() * diagonal[other].sqrt();
            other != node && square > 0.0 && square >= limit
        };
        entries.retain(is_strong);
        // Relative to the other node, to choose among several.
        entries.iter_mut().for_each(|(other, square)| *square /= diagonal[*other].sqrt());
        entries
    };
    let strong: Vec<Vec<(usize, f64)>> = (0..count).into_par_iter().map(strong).collect();

    let mut aggregates = vec![None; count];
    let mut next = 0;
    // First, nodes whose neighbours are all free, together with these.
    for (node, neighbours) in strong.iter().enumerate() {
        let is_free = |&(other, _): &(usize, f64)| aggregates[other].is_none();
        if aggregates[node].is_none() && !neighbours.is_empty() && neighbours.iter().all(is_free) {
            aggregates[node] = Some(next);
            neighbours.iter().for_each(|&(other, _)| aggregates[other] = Some(next));
            next += 1;
        }
    }
    // Nodes beside such an aggregate join the one with the strongest connection.
    let first = aggregates.clone();
    for (node, neighbours) in strong.iter().enumerate().filter(|(node, _)| first[*node].is_none()) {
        let joined = neighbours.iter().filter(|(other, _)| first[*other].is_some());
        if let Some((other, _)) = joined.max_by(|a, b| a.1.total_cmp(&b.1)) {
            aggregates[node] = first[*other];
        }
    }
    // The rest forms aggregates of its own.
    let mut complete = Vec::with_capacity(count);
    for (node, neighbours) in strong.iter().enumerate() {
        let aggregate = aggregates[node].unwrap_or_else(|| {
            for &(other, _) in neighbours {
                aggregates[other].get_or_insert(next);
            }
            next += 1;
            next - 1
        });
        aggregates[node] = Some(aggregate);
        complete.push(aggregate);
    }
    (complete, next)
}

/// Nodes of a coarse level, and how they move with those of the finer one.
pub(super) struct Coarse {
    /// As in [`Blocks`].
    pub nodes: Vec<usize>,
    /// Values of the rigid motions at every unknown.
    pub motions: Vec<Motion>,
    pub prolongation: Sparse,
}

/// Each aggregate moves like a rigid body. Its unknowns are the factors of orthonormal combinations of the rigid motions.
pub(super) fn rigid_aggregates(
    nodes: &[usize],
    motions: &[Motion],
    (aggregates, count): (&[usize], usize),
) -> Coarse {
    let mut members = vec![Vec::new(); count];
    aggregates.iter().enumerate().for_each(|(node, &a)| members[a].extend(nodes[node]..nodes[node + 1]));
    let decompose = |unknowns: &Vec<usize>| {
        let mut base: Vec<Vec<f64>> = Vec::new();
        let mut factors: Vec<Motion> = Vec::new();
        for motion in 0..MOTIONS {
            let mut column: Vec<f64> = unknowns.iter().map(|&unknown| motions[unknown][motion]).collect();
            let size = norm(&column);
            // The second pass removes the rounding errors of the first one.
            for _ in 0..2 {
                for (base, factors) in base.iter().zip(&mut factors) {
                    let along: f64 = base.iter().zip(&column).map(|(a, b)| a * b).sum();
                    factors[motion] += along;
                    column.iter_mut().zip(base).for_each(|(c, b)| *c -= along * b);
                }
            }
            let left = norm(&column);
            if left > INDEPENDENT * size {
                column.iter_mut().for_each(|value| *value /= left);
                base.push(column);
                let mut factor = [0.0; MOTIONS];
                factor[motion] = left;
                factors.push(factor);
            }
        }
        (base, factors)
    };
    let parts: Vec<_> = members.par_iter().map(decompose).collect();
    let (mut coarse, mut coarse_motions) = (vec![0], Vec::new());
    let mut rows = vec![(0, Vec::new()); motions.len()];
    for (unknowns, (base, factors)) in members.iter().zip(parts) {
        let first = coarse[coarse.len() - 1];
        for (row, &unknown) in unknowns.iter().enumerate() {
            rows[unknown] = (first, base.iter().map(|column| column[row]).collect());
        }
        coarse.push(first + base.len());
        coarse_motions.extend(factors);
    }
    let mut all = Rows::default();
    for (first, values) in rows {
        all.lengths.push(values.len());
        all.indices.extend((first..first + values.len()).map(|column| column as u32));
        all.values.extend(values);
    }
    let prolongation = Sparse::new(coarse[coarse.len() - 1], vec![all]);
    Coarse { nodes: coarse, motions: coarse_motions, prolongation }
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// `(1 - ω D⁻¹ K) P` with the diagonal blocks `D`. This removes the steps of the displacement between aggregates, which would store much energy.
pub(super) fn smoothed(matrix: &SymmetricMatrix, blocks: &Blocks, factor: f64, p: &Sparse) -> Sparse {
    let product = Sparse::product(matrix.size(), |row| matrix.row(row), p);
    let of_node = |node: usize| {
        let (unknowns, inverse) = blocks.block(node);
        let size = unknowns.len();
        let of_row = |row| product.row(row).chain(p.row(row)).map(|(column, _)| column as u32);
        let mut columns: Vec<u32> = unknowns.clone().flat_map(of_row).collect();
        columns.sort_unstable();
        columns.dedup();
        let width = columns.len();
        let mut values = vec![0.0; size * width];
        let place = |column: usize| columns.partition_point(|&other| (other as usize) < column);
        for (j, row) in unknowns.enumerate() {
            for (column, value) in product.row(row) {
                let place = place(column);
                for i in 0..size {
                    values[i * width + place] -= factor * inverse[i * size + j] * value;
                }
            }
            p.row(row).for_each(|(column, value)| values[j * width + place(column)] += value);
        }
        Rows { lengths: vec![width; size], indices: columns.repeat(size), values }
    };
    Sparse::new(p.columns(), (0..blocks.len()).into_par_iter().map(of_node).collect())
}

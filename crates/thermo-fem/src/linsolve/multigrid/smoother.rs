//! Smoother: a Chebyshev polynomial of the matrix, scaled by the diagonal blocks of its nodes.

use rayon::prelude::*;

use crate::assembly::SymmetricMatrix;
use crate::linsolve::cholesky::CholeskyFactorization;
use crate::linsolve::conjugate_gradients::{add_scaled, dot};
use crate::linsolve::{SolveError, arbitrary_load};

/// Nodes handled by one task.
const NODES: usize = 1024;

/// Degree of the polynomial. Each degree takes one product with the matrix. With higher ones, fewer iterations take more time.
const DEGREE: usize = 3;

/// Part of the spectrum that the smoother reduces, as factors of the estimated largest eigenvalue. Coarser levels take care of what is below. The estimate is somewhat too
/// low. Above about 1.2 times its value, the polynomial would increase errors, and conjugate gradients fail.
const INTERVAL: [f64; 2] = [0.1, 1.1];

/// Steps of the Lanczos method for the largest eigenvalue.
const STEPS: usize = 15;

/// Inverse diagonal blocks of the nodes. Node `i` has the unknowns `nodes[i]..nodes[i + 1]`.
pub(super) struct Blocks {
    nodes: Vec<usize>,
    /// Start of the block of every node in `inverses`.
    starts: Vec<usize>,
    /// By rows.
    inverses: Vec<f64>,
}

impl Blocks {
    fn new(matrix: &SymmetricMatrix, nodes: &[usize]) -> Result<Self, SolveError> {
        let mut starts = vec![0];
        nodes.windows(2).for_each(|node| starts.push(starts[starts.len() - 1] + (node[1] - node[0]).pow(2)));
        let mut inverses = vec![0.0; starts[starts.len() - 1]];
        for (node, start) in nodes.windows(2).zip(&starts) {
            let size = node[1] - node[0];
            let block = &mut inverses[*start..start + size * size];
            for row in 0..size {
                for (column, value) in matrix.row(node[0] + row) {
                    if (node[0]..node[1]).contains(&column) {
                        block[row * size + column - node[0]] = value;
                    }
                }
            }
            invert(block, size).map_err(|row| SolveError::NotPositiveDefinite { unknown: node[0] + row })?;
        }
        Ok(Self { nodes: nodes.to_vec(), starts, inverses })
    }

    /// Number of nodes.
    pub fn len(&self) -> usize {
        self.nodes.len() - 1
    }

    /// Unknowns of a node and its inverse block by rows.
    pub fn block(&self, node: usize) -> (std::ops::Range<usize>, &[f64]) {
        let inverse = &self.inverses[self.starts[node]..self.starts[node + 1]];
        (self.nodes[node]..self.nodes[node + 1], inverse)
    }

    fn multiply(&self, x: &[f64]) -> Vec<f64> {
        let count = self.nodes.len() - 1;
        let starts: Vec<usize> = (0..count).step_by(NODES).collect();
        let part = |start: usize| -> Vec<f64> {
            let nodes = start..(start + NODES).min(count);
            let of_node = |node| {
                let (unknowns, inverse) = self.block(node);
                let x = &x[unknowns];
                inverse
                    .chunks(x.len().max(1))
                    .map(move |row| row.iter().zip(x).map(|(a, x)| a * x).sum::<f64>())
            };
            nodes.flat_map(of_node).collect()
        };
        starts.into_par_iter().map(part).collect::<Vec<_>>().concat()
    }
}

/// Inverts a symmetric positive definite matrix in place. The error is the index of a pivot that is not positive.
fn invert(a: &mut [f64], size: usize) -> Result<(), usize> {
    for pivot in 0..size {
        let value = a[pivot * size + pivot];
        if !(value > 0.0 && value.is_finite()) {
            return Err(pivot);
        }
        a[pivot * size + pivot] = 1.0;
        (0..size).for_each(|j| a[pivot * size + j] /= value);
        for i in (0..size).filter(|&i| i != pivot) {
            let factor = a[i * size + pivot];
            a[i * size + pivot] = 0.0;
            (0..size).for_each(|j| a[i * size + j] -= factor * a[pivot * size + j]);
        }
    }
    Ok(())
}

pub(super) struct Smoother {
    pub blocks: Blocks,
    /// Unknowns that form one more block, and its factorization.
    coupled: Option<(Vec<usize>, CholeskyFactorization)>,
    /// Estimate of the largest eigenvalue of the scaled matrix.
    pub largest: f64,
}

impl Smoother {
    /// The nodes of the unknowns `coupled` form one block instead of one each.
    pub fn new(
        matrix: &SymmetricMatrix,
        nodes: &[usize],
        coupled: Option<(Vec<usize>, CholeskyFactorization)>,
    ) -> Result<Self, SolveError> {
        let mut smoother = Self { blocks: Blocks::new(matrix, nodes)?, coupled, largest: 0.0 };
        smoother.largest = largest_eigenvalue(matrix, &smoother)?;
        Ok(smoother)
    }

    /// The solution for `load` if only the blocks of the matrix were not zero.
    fn scaled(&self, load: &[f64]) -> Result<Vec<f64>, SolveError> {
        let mut x = self.blocks.multiply(load);
        if let Some((unknowns, factors)) = &self.coupled {
            let load: Vec<_> = unknowns.iter().map(|&i| load[i]).collect();
            for (&i, value) in unknowns.iter().zip(factors.substitute(&load)?) {
                x[i] = value;
            }
        }
        Ok(x)
    }

    /// Improves the solution `x` for `load`, or zero if there is none. Without one, the result is a symmetric positive definite matrix times `load`, and with one, the transposed
    /// operation, so that a cycle with the same smoother at its start and end is symmetric. `margin` multiplies the estimate of the largest eigenvalue.
    pub fn smooth(
        &self,
        matrix: &SymmetricMatrix,
        load: &[f64],
        x: Option<Vec<f64>>,
        margin: f64,
    ) -> Result<Vec<f64>, SolveError> {
        let [low, high] = INTERVAL.map(|factor| factor * margin * self.largest);
        let (centre, half) = (0.5 * (high + low), 0.5 * (high - low));
        let (mut x, mut residual) = match x {
            None => (vec![0.0; load.len()], load.to_vec()),
            Some(x) => {
                let residual = residual(matrix, load, &x);
                (x, residual)
            }
        };
        // Recurrence of the Chebyshev polynomials, with the ratio of two consecutive ones at zero.
        let mut ratio = half / centre;
        let mut change = self.scaled(&residual)?;
        change.par_iter_mut().for_each(|change| *change /= centre);
        add_scaled(&mut x, 1.0, &change);
        for _ in 1..DEGREE {
            add_scaled(&mut residual, -1.0, &matrix.multiply(&change));
            let next = 1.0 / (2.0 * centre / half - ratio);
            let scaled = self.scaled(&residual)?;
            let pairs = change.par_iter_mut().zip(&scaled);
            pairs.for_each(|(change, r)| *change = next * ratio * *change + 2.0 * next / half * r);
            ratio = next;
            add_scaled(&mut x, 1.0, &change);
        }
        Ok(x)
    }
}

/// `f - K x`
pub(super) fn residual(matrix: &SymmetricMatrix, load: &[f64], x: &[f64]) -> Vec<f64> {
    let mut residual = matrix.multiply(x);
    residual.par_iter_mut().zip(load).for_each(|(r, f)| *r = f - *r);
    residual
}

/// Estimates the largest eigenvalue of the scaled matrix. Conjugate gradients give the tridiagonal matrix of the Lanczos method, whose eigenvalues do not exceed those of the scaled matrix.
fn largest_eigenvalue(matrix: &SymmetricMatrix, smoother: &Smoother) -> Result<f64, SolveError> {
    // It contains the vector of the largest eigenvalue even if that belongs to a small stiff part.
    let mut residual = arbitrary_load(matrix);
    let mut direction = smoother.scaled(&residual)?;
    let mut energy = dot(&residual, &direction);
    let (mut diagonal, mut squares) = (Vec::new(), Vec::new());
    let mut from_last = 0.0;
    for _ in 0..STEPS {
        let force = matrix.multiply(&direction);
        let step = energy / dot(&direction, &force);
        if !(step.is_finite() && step > 0.0) {
            break;
        }
        diagonal.push(1.0 / step + from_last);
        add_scaled(&mut residual, -step, &force);
        let scaled = smoother.scaled(&residual)?;
        let next = dot(&residual, &scaled);
        let ratio = next / energy;
        // Nothing is left: the matrix has fewer different eigenvalues than there are steps.
        if ratio.is_nan() || ratio <= 1e-20 {
            break;
        }
        squares.push(ratio / (step * step));
        from_last = ratio / step;
        energy = next;
        direction.par_iter_mut().zip(&scaled).for_each(|(d, z)| *d = z + ratio * *d);
    }
    // All eigenvalues are below `limit` if all pivots of `limit - T` are positive.
    let is_above = |limit: f64| {
        let mut pivot = f64::INFINITY;
        diagonal.iter().enumerate().all(|(i, d)| {
            let coupling = if i == 0 { 0.0 } else { squares[i - 1] / pivot };
            pivot = limit - d - coupling;
            pivot > 0.0
        })
    };
    // Gershgorin: the sum of a row is at most three times the largest diagonal entry of a positive definite tridiagonal matrix.
    let (mut low, mut high) = (0.0, 3.0 * diagonal.iter().copied().fold(0.0, f64::max));
    for _ in 0..50 {
        let middle = 0.5 * (low + high);
        if is_above(middle) { high = middle } else { low = middle }
    }
    Ok(high)
}

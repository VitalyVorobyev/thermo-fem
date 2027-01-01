//! Prescribed values and ties between surfaces, eliminated from the system so that its matrix stays symmetric positive definite
//! (book chapters "Linear solvers" and "Ties").

use std::collections::BTreeMap;

use rayon::prelude::*;

use crate::assembly::SymmetricMatrix;
use crate::mesh::{Edge, Weights};

#[cfg(test)]
mod tests;

/// Division of the unknowns into prescribed, dependent and free ones. It does not hold the prescribed values, because load
/// cases that share a matrix may differ in them.
///
/// Ties make the nodal values `u` linear combinations `u = T x` of the unknowns `x`. Both have the same indices. Without ties, they are the same.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Elimination {
    /// Indices of the free unknowns in the full system, ascending.
    free: Vec<usize>,
    is_prescribed: Vec<bool>,
    /// Rows of `T` that differ from those of the unit matrix, for dependent vertices and the mid-edge nodes next to them. Empty without ties.
    rows: Vec<Option<Vec<(usize, f64)>>>,
    ties: Vec<Conditions>,
}

/// Conditions of one tie, each of which eliminates an unknown.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Conditions {
    /// By ascending unknown.
    pub conditions: Vec<Condition>,
    /// By ascending unknown.
    pub changes: Vec<Change>,
}

/// Condition `Σ w u = 0`, which gives the unknown `dependent`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Condition {
    pub dependent: usize,
    /// Factor of `dependent` after the change of unknowns.
    pub pivot: f64,
    /// Factors `w` of the nodal values.
    pub weights: Vec<(usize, f64)>,
    /// What a unit of the multiplier adds to the sum through the tie, by component. Values other than vectors use the first one.
    pub total: [f64; 3],
}

/// Replaces the nodal value `u` at an index by the unknown `x = u - Σ c u` with the values `u` at others.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Change {
    pub index: usize,
    /// Indices and factors `c`.
    pub others: Vec<(usize, f64)>,
}

impl Conditions {
    /// Conditions for one value per node, such as a temperature.
    pub(crate) fn of_values(weights: &Weights) -> Self {
        let edges: BTreeMap<_, _> =
            weights.edges.iter().filter_map(|edge| Some((edge.node, edge.condition.as_ref()?))).collect();
        let mut conditions: BTreeMap<usize, Condition> = BTreeMap::new();
        for (&node, edge) in &edges {
            let weights = edge.weights.iter().map(|(&node, &weight)| (node, weight)).collect();
            let condition =
                Condition { dependent: node, pivot: edge.pivot, weights, total: [edge.area, 0.0, 0.0] };
            conditions.insert(node, condition);
        }
        for multiplier in &weights.multipliers {
            let Some(pivot) = multiplier.pivot else { continue };
            // Without the unknowns of edges that have their own conditions.
            let (mut weights, mut area) = (multiplier.weights.clone(), multiplier.area);
            for (&node, &weight) in &multiplier.weights {
                let Some(edge) = edges.get(&node) else { continue };
                let factor = weight / edge.pivot;
                for (&other, weight) in &edge.weights {
                    *weights.entry(other).or_default() -= factor * weight;
                }
                weights.remove(&node);
                area -= factor * edge.area;
            }
            let dependent = multiplier.node;
            let weights = weights.into_iter().collect();
            conditions.insert(dependent, Condition { dependent, pivot, weights, total: [area, 0.0, 0.0] });
        }
        let change = |edge: &Edge| {
            let others: Vec<_> = edge.ends.iter().copied().filter(|(_, c)| *c != 0.0).collect();
            (!others.is_empty()).then_some(Change { index: edge.node, others })
        };
        Self {
            conditions: conditions.into_values().collect(),
            changes: weights.edges.iter().filter_map(change).collect(),
        }
    }

    fn is_dependent(&self, index: usize) -> bool {
        self.conditions.binary_search_by_key(&index, |condition| condition.dependent).is_ok()
    }

    fn is_changed(&self, index: usize) -> bool {
        self.changes.binary_search_by_key(&index, |change| change.index).is_ok()
    }
}

/// What has to be supplied to hold a solution.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Reactions {
    /// At each prescribed unknown, such as heat in W. Zero for all others.
    pub prescribed: Vec<f64>,
    /// Through each tie into its dependent side, by component.
    pub ties: Vec<[f64; 3]>,
}

impl Elimination {
    /// Eliminates the unknowns `prescribed`, in any order and possibly repeated, and the dependent unknowns of ties from a system of size `size`. Dependent unknowns
    /// must not be prescribed, and neither must they belong to a tie before, see [`Weights::without`].
    ///
    /// # Panics
    /// If an index is not below `size`.
    pub(crate) fn new(size: usize, prescribed: &[usize], ties: Vec<Conditions>) -> Self {
        let mut is_prescribed = vec![false; size];
        for &index in prescribed {
            is_prescribed[index] = true;
        }
        let mut rows: Vec<Option<Vec<(usize, f64)>>> = vec![None; if ties.is_empty() { 0 } else { size }];
        for tie in &ties {
            let row = |condition: &Condition| {
                let mut row = Vec::new();
                for &(other, weight) in &condition.weights {
                    // The change of unknowns makes the factors of the others zero.
                    if tie.is_dependent(other) {
                        continue;
                    }
                    let weight = -weight / condition.pivot;
                    // With the unknown `x` at a changed index, but the values of all others.
                    match &rows[other] {
                        Some(known) if !tie.is_changed(other) => add_scaled(&mut row, weight, known),
                        _ => row.push((other, weight)),
                    }
                }
                (condition.dependent, merged(row))
            };
            let found: Vec<_> = tie.conditions.iter().map(row).collect();
            found.into_iter().for_each(|(index, row)| rows[index] = Some(row));
            for Change { index, others } in &tie.changes {
                let own = rows[*index].take().unwrap_or_else(|| vec![(*index, 1.0)]);
                let mut row = own;
                for &(other, factor) in others {
                    add_scaled(&mut row, factor, rows[other].as_deref().unwrap_or(&[(other, 1.0)]));
                }
                rows[*index] = Some(merged(row));
            }
        }
        let mut is_free: Vec<_> = is_prescribed.iter().map(|is_prescribed| !is_prescribed).collect();
        for condition in ties.iter().flat_map(|tie| &tie.conditions) {
            is_free[condition.dependent] = false;
        }
        let free = (0..size).filter(|&index| is_free[index]).collect();
        Self { free, is_prescribed, rows, ties }
    }

    /// Indices of the free unknowns in the full system, ascending. Their positions here are the indices in the
    /// reduced system.
    pub(crate) fn free(&self) -> &[usize] {
        &self.free
    }

    fn size(&self) -> usize {
        self.is_prescribed.len()
    }

    fn row(&self, index: usize) -> Option<&[(usize, f64)]> {
        self.rows.get(index)?.as_deref()
    }

    /// `Tᵀ K T` for the free unknowns.
    ///
    /// # Panics
    /// If the matrix does not have the size of the full system. The methods below also panic if a vector does not
    /// have the length of its system.
    pub(crate) fn reduce_matrix(&self, matrix: &SymmetricMatrix) -> SymmetricMatrix {
        assert_eq!(matrix.size(), self.size(), "matrix size");
        if self.ties.is_empty() {
            return matrix.submatrix(&self.free);
        }
        let mut position = vec![usize::MAX; self.size()];
        self.free.iter().enumerate().for_each(|(new, &old)| position[old] = new);
        // Columns of `T`.
        let mut users: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.free.len()];
        for index in 0..self.size() {
            for &(other, weight) in self.row(index).unwrap_or(&[(index, 1.0)]) {
                if let Some(users) = users.get_mut(position[other]) {
                    users.push((index, weight));
                }
            }
        }
        // Entries on and above the diagonal. Both triangles must be exactly equal, and sums in another order would not be.
        // Contributions are added up at once: where a coarse surface depends on a fine one, entries have many.
        let upper = |(sums, columns): &mut (Vec<Option<f64>>, Vec<usize>), new: usize| {
            let mut include = |column: usize, value: f64| {
                let column = position[column];
                if column != usize::MAX && column >= new {
                    if sums[column].is_none() {
                        columns.push(column);
                    }
                    *sums[column].get_or_insert(0.0) += value;
                }
            };
            for &(index, factor) in &users[new] {
                for (column, value) in matrix.row(index) {
                    match self.row(column) {
                        None => include(column, factor * value),
                        Some(row) => row.iter().for_each(|&(c, weight)| include(c, factor * value * weight)),
                    }
                }
            }
            columns.sort_unstable();
            columns.drain(..).map(|column| (column, sums[column].take().unwrap_or(0.0))).collect()
        };
        let size = self.free.len();
        let workspace = || (vec![None; size], Vec::new());
        let rows: Vec<_> = (0..size).into_par_iter().with_min_len(1000).map_init(workspace, upper).collect();
        SymmetricMatrix::from_upper_rows(&rows)
    }

    /// `Tᵀ f` for the free unknowns: what loads at the nodes mean for them.
    pub(crate) fn reduce(&self, load: &[f64]) -> Vec<f64> {
        assert_eq!(load.len(), self.size(), "load length");
        if self.ties.is_empty() {
            return self.free.iter().map(|&i| load[i]).collect();
        }
        let all = self.transposed(load, |weight| weight);
        self.free.iter().map(|&i| all[i]).collect()
    }

    /// Like [`reduce`](Self::reduce) with the absolute values of `T`, for bounds of rounding errors.
    pub(crate) fn reduce_bounds(&self, bounds: &[f64]) -> Vec<f64> {
        let all = self.transposed(bounds, f64::abs);
        self.free.iter().map(|&i| all[i]).collect()
    }

    fn transposed(&self, load: &[f64], weight: impl Fn(f64) -> f64) -> Vec<f64> {
        let mut sum = vec![0.0; self.size()];
        for (index, &load) in load.iter().enumerate() {
            match self.row(index) {
                None => sum[index] += load,
                Some(row) => row.iter().for_each(|&(other, w)| sum[other] += weight(w) * load),
            }
        }
        sum
    }

    /// Right-hand side of the reduced system, `Tᵀ (f - K T g)` for the free unknowns. `values` is `g`: the prescribed
    /// values at their indices in the full system; its entries for other unknowns are ignored.
    pub(crate) fn reduce_load(&self, matrix: &SymmetricMatrix, load: &[f64], values: &[f64]) -> Vec<f64> {
        assert_eq!(load.len(), self.size(), "load length");
        let prescribed = self.expand(&vec![0.0; self.free.len()], values);
        let held = matrix.multiply(&prescribed);
        self.reduce(&load.iter().zip(held).map(|(load, held)| load - held).collect::<Vec<_>>())
    }

    /// Full solution from the solution of the reduced system and the prescribed `values`.
    pub(crate) fn expand(&self, reduced: &[f64], values: &[f64]) -> Vec<f64> {
        assert_eq!(reduced.len(), self.free.len(), "length of the reduced solution");
        assert_eq!(values.len(), self.size(), "number of prescribed values");
        let mut full = values.to_vec();
        for (&index, &value) in self.free.iter().zip(reduced) {
            full[index] = value;
        }
        if self.ties.is_empty() {
            return full;
        }
        let combined = |index: usize| match self.row(index) {
            None => full[index],
            Some(row) => row.iter().map(|&(other, weight)| weight * full[other]).sum(),
        };
        (0..self.size()).map(combined).collect()
    }

    /// Free unknowns of nodal values. [`expand`](Self::expand) returns the same values if they satisfy the ties.
    pub(crate) fn restrict(&self, values: &[f64]) -> Vec<f64> {
        let mut unknowns = values.to_vec();
        for Change { index, others } in self.ties.iter().flat_map(|tie| &tie.changes) {
            unknowns[*index] -= others.iter().map(|&(other, c)| c * values[other]).sum::<f64>();
        }
        self.free.iter().map(|&index| unknowns[index]).collect()
    }

    /// The same nodal values, with dependent vertices that satisfy the ties.
    pub(crate) fn tied(&self, values: Vec<f64>) -> Vec<f64> {
        if self.ties.is_empty() { values } else { self.expand(&self.restrict(&values), &values) }
    }

    /// One value at all nodes except the prescribed ones, which keep theirs in `values`.
    pub(crate) fn with_uniform(&self, value: f64, values: &[f64]) -> Vec<f64> {
        self.expand(&self.restrict(&vec![value; self.size()]), values)
    }

    /// Reactions to the residual `K u - f` of a solution. Free unknowns have none.
    pub(crate) fn reactions(&self, residual: &[f64]) -> Reactions {
        assert_eq!(residual.len(), self.size(), "residual length");
        let mut prescribed = self.transposed(residual, |weight| weight);
        for (reaction, is_prescribed) in prescribed.iter_mut().zip(&self.is_prescribed) {
            if !is_prescribed {
                *reaction = 0.0;
            }
        }
        // A later tie can also load the nodes of an earlier one.
        let mut residual = residual.to_vec();
        let mut ties: Vec<_> = self.ties.iter().rev().map(|tie| take_forces(tie, &mut residual)).collect();
        ties.reverse();
        Reactions { prescribed, ties }
    }
}

/// What is missing for equilibrium at every node, `K u - f`.
///
/// # Panics
/// If the sizes differ.
pub(crate) fn residual(matrix: &SymmetricMatrix, load: &[f64], solution: &[f64]) -> Vec<f64> {
    assert_eq!(load.len(), matrix.size(), "load length");
    let products = matrix.multiply(solution);
    products.iter().zip(load).map(|(product, load)| product - load).collect()
}

/// Removes what a tie contributes to the residual of a solution, and returns the sum on its dependent side.
fn take_forces(tie: &Conditions, residual: &mut [f64]) -> [f64; 3] {
    let mut on_unknowns = residual.to_vec();
    for Change { index, others } in &tie.changes {
        others.iter().for_each(|&(other, c)| on_unknowns[other] += c * residual[*index]);
    }
    let mut total = [0.0; 3];
    for condition in &tie.conditions {
        let flux = on_unknowns[condition.dependent] / condition.pivot;
        total.iter_mut().zip(condition.total).for_each(|(total, by_unit)| *total += flux * by_unit);
        condition.weights.iter().for_each(|&(index, weight)| residual[index] -= flux * weight);
    }
    total
}

fn add_scaled(row: &mut Vec<(usize, f64)>, factor: f64, other: &[(usize, f64)]) {
    row.extend(other.iter().map(|&(index, weight)| (index, factor * weight)));
}

/// Sums entries with the same index, by ascending index.
fn merged(mut entries: Vec<(usize, f64)>) -> Vec<(usize, f64)> {
    entries.sort_by_key(|(index, _)| *index);
    entries.dedup_by(|next, sum| {
        let is_same = next.0 == sum.0;
        if is_same {
            sum.1 += next.1;
        }
        is_same
    });
    entries
}

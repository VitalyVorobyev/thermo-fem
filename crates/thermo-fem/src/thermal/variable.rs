//! Conductivity that depends on the temperature (book chapter "Heat conduction").
//!
//! With `k(T)` the matrix depends on the solution: `K(T) T = f`. Its exact derivative `K(T) + ∫ k'(T) N_b ∇T·∇N_a dV` is not symmetric. The linear solvers get
//! `K(T)`, which is symmetric, and the method of generalized minimal residuals (GMRES) adds the rest.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;

use super::{Equations, System, ThermalError};
use crate::assembly::SymmetricMatrix;
use crate::element::quadrature::{QuadratureRule, TET_1, TET_4};
use crate::element::{ReferenceElement, Tet4, Tet10, map_volume};
use crate::integrate::dot;
use crate::linsolve::gmres::{gmres, norm};
use crate::linsolve::{Factorization, MAX_BACKWARD_ERROR, SolveError};
use crate::mesh::{Elements, Mesh};
use crate::table::Table;

/// Reduction of the residual for steps close to the solution, and for linear equations.
const TOLERANCE: f64 = 1e-10;

/// Reduction that still makes a step better than one without the change of the conductivity.
const USEFUL_REDUCTION: f64 = 1e-2;

/// Share of the decrease predicted for a step that it must reach. With any share below one and exact steps, a short enough one passes.
const SUFFICIENT_DECREASE: f64 = 1e-4;

/// Shortest part of a step that is worth taking.
const SHORTEST_STEP: f64 = 0.1;

/// Repeated solutions for what is left of a linear system. Each one starts the method of generalized minimal residuals again.
const MAX_REFINEMENTS: usize = 30;

/// If a repeated solution reduces the error by less than this, more of them would not help.
const SLOWEST_REFINEMENT: f64 = 0.8;

/// Elements whose conductivity depends on the temperature.
#[derive(Clone)]
pub(super) struct Variable {
    /// Conductivity of every region.
    conductivities: Vec<Table<3, 3>>,
    /// Ascending.
    elements: Vec<usize>,
    /// Sums of the traces of the conductivities that meet at a node, for every combination that occurs and depends on the temperature.
    at_nodes: Vec<Table<1, 1>>,
    /// Entry of `at_nodes` for every node.
    of_node: Vec<Option<usize>>,
}

/// Temperature at every node, relative to `reference`, with the conductivities that depend on it.
#[derive(Clone, Copy)]
struct Field<'a> {
    variable: &'a Variable,
    temperature: &'a [f64],
    reference: f64,
}

/// State at an integration point.
struct State<'a, const N: usize> {
    table: &'a Table<3, 3>,
    shape: [f64; N],
    gradients: [[f64; 3]; N],
    volume: f64,
    /// Absolute, in K.
    temperature: f64,
}

/// Calls `each` at the integration points of an element. They are those of the matrix for constant conductivity, which is enough for the full order.
fn at_points<V: ReferenceElement<3, N>, const N: usize>(
    Field { variable, temperature, reference }: Field<'_>,
    mesh: &Mesh,
    rule: &QuadratureRule<3>,
    (element, nodes): (usize, &[usize; N]),
    mut each: impl FnMut(State<'_, N>),
) {
    let x = nodes.map(|node| mesh.nodes()[node]);
    let region = mesh.element_regions()[element];
    for point in rule.points {
        // The mesh excludes elements without a valid mapping.
        let Ok(map) = map_volume::<V, N>(&x, point.xi) else { continue };
        let shape = V::values(point.xi);
        let here: f64 = nodes.iter().zip(shape).map(|(&node, shape)| temperature[node] * shape).sum();
        each(State {
            table: &variable.conductivities[region],
            shape,
            gradients: map.gradients,
            volume: map.determinant * point.weight,
            temperature: here + reference,
        });
    }
}

/// `Σ values ∇N`.
fn gradient<const N: usize>(nodes: &[usize; N], gradients: &[[f64; 3]; N], values: &[f64]) -> [f64; 3] {
    std::array::from_fn(|i| nodes.iter().zip(gradients).map(|(&node, g)| values[node] * g[i]).sum())
}

fn times(k: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    k.map(|row| dot(row, v))
}

/// Runs `$function::<Element, N>(mesh, elements, rule, ...)` for the elements of the mesh.
macro_rules! for_elements {
    ($mesh:expr, $function:ident($($argument:expr),*)) => {
        match $mesh.elements() {
            Elements::Tet4(all) => $function::<Tet4, 4>($mesh, all, &TET_1, $($argument),*),
            Elements::Tet10(all) => $function::<Tet10, 10>($mesh, all, &TET_4, $($argument),*),
        }
    };
}

impl Variable {
    pub(super) fn new(mesh: &Mesh, conductivities: Vec<Table<3, 3>>) -> Self {
        let depends =
            |&element: &usize| conductivities[mesh.element_regions()[element]].as_constant().is_none();
        let elements: Vec<usize> = (0..mesh.elements().len()).filter(depends).collect();
        let (at_nodes, of_node) = if elements.is_empty() {
            Default::default()
        } else {
            conductivities_at_nodes(mesh, &conductivities)
        };
        Self { conductivities, elements, at_nodes, of_node }
    }

    /// The same conductivities with only a part of their variation: a factor moves the traces of every table towards each other, from equal ones for 0 to the given ones for 1.
    fn with_variation(&self, mesh: &Mesh, part: f64) -> Self {
        Self::new(mesh, self.conductivities.iter().map(|table| table.with_variation(part)).collect())
    }

    pub(super) fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    /// Name of the first region whose conductivity depends on the temperature.
    pub(super) fn region<'m>(&self, mesh: &'m Mesh) -> Option<&'m str> {
        let element = *self.elements.first()?;
        Some(mesh.regions()[mesh.element_regions()[element]].name())
    }
}

/// See [`Variable::at_nodes`] and [`Variable::of_node`].
fn conductivities_at_nodes(
    mesh: &Mesh,
    conductivities: &[Table<3, 3>],
) -> (Vec<Table<1, 1>>, Vec<Option<usize>>) {
    let mut regions = vec![BTreeSet::new(); mesh.nodes().len()];
    let element_regions = mesh.element_regions().iter();
    match mesh.elements() {
        Elements::Tet4(all) => {
            all.iter().zip(element_regions).for_each(|(nodes, &region)| {
                nodes.iter().for_each(|&node| _ = regions[node].insert(region));
            });
        }
        Elements::Tet10(all) => {
            all.iter().zip(element_regions).for_each(|(nodes, &region)| {
                nodes.iter().for_each(|&node| _ = regions[node].insert(region));
            });
        }
    }
    let mut known: BTreeMap<BTreeSet<usize>, Option<usize>> = BTreeMap::new();
    let mut tables = Vec::new();
    let of_node = regions.into_iter().map(|regions| {
        let here: Vec<_> = regions.iter().map(|&region| &conductivities[region]).collect();
        *known.entry(regions).or_insert_with(|| {
            let depends = here.iter().any(|table| table.as_constant().is_none());
            depends.then(|| {
                tables.push(Table::sum_of_traces(&here));
                tables.len() - 1
            })
        })
    });
    let of_node = of_node.collect();
    (tables, of_node)
}

/// Adds `weight ∫ ∇N·k(T)∇N dV`.
fn add_conduction<V: ReferenceElement<3, N>, const N: usize>(
    mesh: &Mesh,
    all: &[[usize; N]],
    rule: &QuadratureRule<3>,
    field: Field<'_>,
    matrix: &mut SymmetricMatrix,
    weight: f64,
) {
    let groups: Vec<_> = field.variable.elements.iter().map(|&element| all[element]).collect();
    let local = |group: usize| {
        let mut local = [[0.0; N]; N];
        let element = (field.variable.elements[group], &groups[group]);
        at_points::<V, N>(field, mesh, rule, element, |point| {
            let (k, _) = point.table.at(point.temperature);
            for (b, &direction) in point.gradients.iter().enumerate() {
                let flux = times(&k, direction).map(|flux| flux * point.volume * weight);
                for a in 0..=b {
                    local[a][b] += dot(point.gradients[a], flux);
                }
            }
        });
        Ok::<_, std::convert::Infallible>(local)
    };
    let Ok(()) = matrix.add(&groups, local);
}

/// Adds `weight ∫ k'(T) d ∇T·∇N dV` for a change `d` of the temperature.
fn add_change<V: ReferenceElement<3, N>, const N: usize>(
    mesh: &Mesh,
    all: &[[usize; N]],
    rule: &QuadratureRule<3>,
    field: Field<'_>,
    sum: &mut [f64],
    weight: f64,
    direction: &[f64],
) {
    let local = |&element: &usize| {
        let nodes = &all[element];
        let mut local = [0.0; N];
        at_points::<V, N>(field, mesh, rule, (element, nodes), |point| {
            let (_, slope) = point.table.at(point.temperature);
            let change: f64 =
                nodes.iter().zip(point.shape).map(|(&node, shape)| direction[node] * shape).sum();
            let flux = times(&slope, gradient(nodes, &point.gradients, field.temperature));
            for (sum, &gradient) in local.iter_mut().zip(&point.gradients) {
                *sum += weight * point.volume * change * dot(flux, gradient);
            }
        });
        local
    };
    // Added one after another, so that the sum does not depend on the number of threads.
    let parts: Vec<_> = field.variable.elements.par_iter().map(local).collect();
    for (&element, part) in field.variable.elements.iter().zip(parts) {
        all[element].iter().zip(part).for_each(|(&node, part)| sum[node] += part);
    }
}

/// Largest change of the conductivity at an integration point by `direction`, relative to its value.
fn largest_change<V: ReferenceElement<3, N>, const N: usize>(
    mesh: &Mesh,
    all: &[[usize; N]],
    rule: &QuadratureRule<3>,
    field: Field<'_>,
    direction: &[f64],
) -> f64 {
    let largest = |&element: &usize| {
        let nodes = &all[element];
        let mut largest = 0.0_f64;
        at_points::<V, N>(field, mesh, rule, (element, nodes), |point| {
            let change: f64 =
                nodes.iter().zip(point.shape).map(|(&node, shape)| direction[node] * shape).sum();
            let (k, slope) = point.table.at(point.temperature);
            let (next, _) = point.table.at(point.temperature + change);
            for i in 0..3 {
                for j in 0..3 {
                    // An entry of a positive definite tensor is at most this large, also in a direction that conducts weakly.
                    let size = (k[i][i] * k[j][j]).sqrt();
                    // The slope alone would miss a change that passes the next temperature of the table.
                    let moved = (next[i][j] - k[i][j]).abs().max((slope[i][j] * change).abs());
                    largest = largest.max(moved / size);
                }
            }
        });
        largest
    };
    field.variable.elements.par_iter().map(largest).reduce(|| 0.0, f64::max)
}

/// First integration point or node whose temperature is outside its table: region and temperature in K.
fn first_outside<V: ReferenceElement<3, N>, const N: usize>(
    mesh: &Mesh,
    all: &[[usize; N]],
    rule: &QuadratureRule<3>,
    field: Field<'_>,
) -> Option<(usize, f64)> {
    field.variable.elements.iter().find_map(|&element| {
        let region = mesh.element_regions()[element];
        let table = &field.variable.conductivities[region];
        let mut outside = None;
        let mut check = |temperature: f64| {
            if !table.covers(temperature) {
                outside = outside.or(Some((region, temperature)));
            }
        };
        at_points::<V, N>(field, mesh, rule, (element, &all[element]), |point| check(point.temperature));
        // Nodes of the boundary can be warmer or colder than all integration points.
        all[element].iter().for_each(|&node| check(field.temperature[node] + field.reference));
        outside
    })
}

/// Derivative of the equations at a temperature, for the free unknowns.
pub(super) struct Derivative<'s, 'a> {
    pub system: &'s System<'a>,
    /// Matrix for all nodes at this temperature, without the change of the conductivity.
    pub symmetric: &'s SymmetricMatrix,
    pub weight: f64,
    /// Relative to `reference`.
    pub temperature: &'s [f64],
    pub reference: f64,
}

impl Derivative<'_, '_> {
    /// The part that is not symmetric, for a change of all nodes.
    pub(super) fn rest(&self, direction: &[f64]) -> Vec<f64> {
        let Self { system, weight, temperature, reference, .. } = self;
        let field = Field { variable: &system.variable, temperature, reference: *reference };
        let mut sum = vec![0.0; direction.len()];
        for_elements!(system.mesh, add_change(field, &mut sum, *weight, direction));
        sum
    }

    /// Change of the free equations for a change of all nodes.
    pub(super) fn apply(&self, direction: &[f64]) -> Vec<f64> {
        let (symmetric, rest) = (self.symmetric.multiply(direction), self.rest(direction));
        self.system.elimination.free().iter().map(|&node| symmetric[node] + rest[node]).collect()
    }

    /// Solves for the free unknowns; `start` is the solution with the matrix that was factorized.
    fn approximate(
        &self,
        factorization: &dyn Factorization,
        start: &[f64],
        tolerance: f64,
    ) -> Result<(Vec<f64>, f64), SolveError> {
        let zero = vec![0.0; self.temperature.len()];
        let apply = |x: &[f64]| {
            let change = self.apply(&self.system.elimination.expand(x, &zero));
            Ok(factorization.solve_correction(&change)?.values)
        };
        gmres(apply, start, tolerance).map(|found| (found.values, found.reduction))
    }

    /// Step of Newton's method. `start` is the step without the change of the conductivity, which is returned if the exact one cannot be found. Long steps are then shortened or rejected by
    /// [`damped_length`](System::damped_length), and the residual of the result is checked in any case.
    /// `last_change` is the relative change of the conductivity by the step before, or 0 for the full accuracy.
    pub(super) fn step(
        &self,
        factorization: &dyn Factorization,
        start: &[f64],
        last_change: f64,
    ) -> Vec<f64> {
        // The error of an exact step would be about the square of the last change, so more accuracy would be wasted.
        let tolerance = (0.1 * last_change * last_change).clamp(TOLERANCE, USEFUL_REDUCTION);
        match self.approximate(factorization, start, tolerance) {
            Ok((step, reduction)) if reduction <= USEFUL_REDUCTION => step,
            _ => start.to_vec(),
        }
    }

    /// Solves the linear equations for the free unknowns to full accuracy. Returns the backward error as well.
    pub(super) fn solve(
        &self,
        factorization: &dyn Factorization,
        load: &[f64],
    ) -> Result<(Vec<f64>, f64), SolveError> {
        let largest = |values: &[f64]| values.iter().fold(0.0, |max: f64, value| max.max(value.abs()));
        let zero = vec![0.0; self.temperature.len()];
        let mut values = vec![0.0; load.len()];
        let mut residual = load.to_vec();
        let mut error = f64::INFINITY;
        for round in 0..MAX_REFINEMENTS {
            // The first solution also checks whether the matrix is well-conditioned enough.
            let start = match round {
                0 => factorization.solve(&residual)?.values,
                _ => factorization.solve_correction(&residual)?.values,
            };
            let (change, _) = self.approximate(factorization, &start, TOLERANCE)?;
            values.iter_mut().zip(change).for_each(|(value, change)| *value += change);
            let reached = self.apply(&self.system.elimination.expand(&values, &zero));
            residual = load.iter().zip(reached).map(|(load, reached)| load - reached).collect();
            let scale = factorization.matrix().norm() * largest(&values) + largest(load);
            let last = error;
            error = if scale == 0.0 { 0.0 } else { largest(&residual) / scale };
            // Further corrections would consist of rounding errors.
            if error <= 0.1 * MAX_BACKWARD_ERROR || error > SLOWEST_REFINEMENT * last {
                break;
            }
        }
        if error <= MAX_BACKWARD_ERROR {
            Ok((values, error))
        } else {
            Err(SolveError::Inaccurate { backward_error: error })
        }
    }
}

impl System<'_> {
    /// The same problem with only a part of the variation of the conductivities with temperature, from 0 to 1.
    pub(super) fn with_variation(&self, part: f64) -> Self {
        Self { variable: self.variable.with_variation(self.mesh, part), ..self.clone() }
    }

    /// `matrix + weight ∫ ∇N·k(T)∇N dV` over the elements whose conductivity depends on the temperature, which is relative to `reference`.
    pub(super) fn with_conduction<'m>(
        &self,
        matrix: &'m SymmetricMatrix,
        weight: f64,
        temperature: &[f64],
        reference: f64,
    ) -> Cow<'m, SymmetricMatrix> {
        if self.variable.is_empty() {
            return Cow::Borrowed(matrix);
        }
        let mut sum = matrix.clone();
        let field = Field { variable: &self.variable, temperature, reference };
        for_elements!(self.mesh, add_conduction(field, &mut sum, weight));
        Cow::Owned(sum)
    }

    /// Largest relative change of a conductivity by a step.
    pub(super) fn conductivity_change(&self, temperature: &[f64], direction: &[f64], reference: f64) -> f64 {
        let field = Field { variable: &self.variable, temperature, reference };
        for_elements!(self.mesh, largest_change(field, direction))
    }

    /// Checks that all conductivities are known at the temperatures of a solution.
    pub(super) fn check_tables(&self, temperature: &[f64], reference: f64) -> Result<(), ThermalError> {
        let field = Field { variable: &self.variable, temperature, reference };
        match for_elements!(self.mesh, first_outside(field)) {
            None => Ok(()),
            Some((region, temperature)) => Err(ThermalError::OutsideTable {
                property: "conductivity",
                region: self.mesh.regions()[region].name().into(),
                temperature,
                range: self.variable.conductivities[region].range().unwrap_or_default(),
            }),
        }
    }

    /// Changes of the temperature by the part `factor` of a step of Newton's method.
    ///
    /// The conductivity hardly enters the equations for `Θ = ∫ k dT` (Kirchhoff's transformation), so the step is taken along `Θ` at each node: `ΔΘ = factor k(T) direction`. For small steps, this
    /// is the same. For large ones, it is much closer to the solution.
    pub(super) fn transformed(
        &self,
        temperature: &[f64],
        reference: f64,
        factor: f64,
        direction: &[f64],
    ) -> Vec<f64> {
        let change = |(node, step): (usize, f64)| match self.variable.of_node.get(node) {
            Some(&Some(table)) => self.variable.at_nodes[table].advance(temperature[node] + reference, step),
            _ => step,
        };
        direction.iter().map(|step| factor * step).enumerate().map(change).collect()
    }

    /// Changes of the temperature by the part of the step `direction` to take, where `start` is the step without the change of the conductivity. The factorization turns what the equations lack into a
    /// temperature, and this must decrease (book chapter "Heat conduction"). Nothing if only a tiny part
    /// would pass: then the start is too far from the solution.
    pub(super) fn damped_length(
        &self,
        equations: &Equations<'_, '_>,
        factorization: &dyn Factorization,
        temperature: &[f64],
        (start, direction): (&[f64], &[f64]),
    ) -> Result<Option<Vec<f64>>, ThermalError> {
        let size = norm(start);
        let mut factor = 1.0;
        while factor >= SHORTEST_STEP {
            let change = self.transformed(temperature, equations.case.reference, factor, direction);
            let net = self.net(equations, &super::radiation::moved(temperature, 1.0, &change))?;
            let net: Vec<_> = self.elimination.free().iter().map(|&node| net[node]).collect();
            // Without an answer, the calculation can still start again in stages.
            let Ok(left) = factorization.solve_correction(&net) else { return Ok(None) };
            if norm(&left.values) <= (1.0 - SUFFICIENT_DECREASE * factor) * size {
                return Ok(Some(change));
            }
            factor *= 0.5;
        }
        Ok(None)
    }
}

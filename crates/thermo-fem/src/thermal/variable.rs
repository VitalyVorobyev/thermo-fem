//! Conductivity and heat capacity that depend on the temperature (book chapter "Heat conduction").
//!
//! With `k(T)` the matrix depends on the solution: `K(T) T = f`. Its exact derivative `K(T) + ∫ k'(T) N_b ∇T·∇N_a dV` is not symmetric. The linear solvers get
//! `K(T)`, which is symmetric, and the method of generalized minimal residuals (GMRES) adds the rest.
//!
//! Stored heat is calculated from the enthalpy `∫ c dT` at the integration points, not from `c ΔT`, so that none is lost whatever the step size. Its derivative `∫ c(T) N_b N_a dV`
//! is symmetric.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;

use super::radiation::{CONVERGED_CHANGE, QUADRATIC_CHANGE, is_hardly_held, moved};
use super::{Equations, System, ThermalError};
use crate::assembly::SymmetricMatrix;
use crate::element::quadrature::{QuadratureRule, TET_1, TET_4, TET_14};
use crate::element::{ReferenceElement, Tet4, Tet10, map_volume};
use crate::integrate::dot;
use crate::linsolve::gmres::{gmres, norm};
use crate::linsolve::{Analysis, Factorization, MAX_BACKWARD_ERROR, SolveError};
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

/// The same with radiation between surfaces. If radiation alone holds a part, the temperature can be far below the solution.
const SHORTEST_RADIATING_STEP: f64 = 1e-3;

/// The same with a heat capacity that depends on the temperature. At a peak, only short steps help: without the conductivity, the derivative is exact.
const SHORTEST_STORING_STEP: f64 = 1e-4;

/// Steps for one stage of a time step before the iteration gives up.
const MAX_STAGE_STEPS: usize = 60;

/// Repeated solutions for what is left of a linear system. Each one starts the method of generalized minimal residuals again.
const MAX_REFINEMENTS: usize = 30;

/// If a repeated solution reduces the error by less than this, more of them would not help.
const SLOWEST_REFINEMENT: f64 = 0.8;

/// Properties that depend on the temperature.
#[derive(Clone)]
pub(super) struct Variable {
    /// Conductivity of every region.
    conductivities: Vec<Table<3, 3>>,
    /// Elements whose conductivity depends on the temperature, ascending.
    conducting: Vec<usize>,
    /// Heat capacity of every region. Empty in steady problems.
    capacities: Vec<Table<1, 1>>,
    /// The same without [peaks](Table::without_peaks).
    without_peaks: Vec<Table<1, 1>>,
    /// Elements whose heat capacity depends on the temperature, ascending.
    pub(super) storing: Vec<usize>,
    /// Sums of the traces of the conductivities that meet at a node, for every combination that occurs and depends on the temperature.
    at_nodes: Vec<Table<1, 1>>,
    /// Entry of `at_nodes` for every node.
    of_node: Vec<Option<usize>>,
}

/// Temperature of every node at the start of a time step, relative to its own reference.
#[derive(Clone, Copy)]
pub(super) struct Before<'a> {
    pub temperature: &'a [f64],
    pub reference: f64,
}

/// Temperature at every node, relative to `reference`, with the conductivities that depend on it.
#[derive(Clone, Copy)]
struct Field<'a> {
    variable: &'a Variable,
    temperature: &'a [f64],
    reference: f64,
}

/// State at an integration point.
struct State<const N: usize> {
    region: usize,
    shape: [f64; N],
    gradients: [[f64; 3]; N],
    volume: f64,
    /// Absolute, in K.
    temperature: f64,
}

/// Calls `each` at the integration points of an element. The rules are those for constant properties, which is enough for the full order.
fn at_points<V: ReferenceElement<3, N>, const N: usize>(
    Field { temperature, reference, .. }: Field<'_>,
    mesh: &Mesh,
    rule: &QuadratureRule<3>,
    (element, nodes): (usize, &[usize; N]),
    mut each: impl FnMut(State<N>),
) {
    let x = nodes.map(|node| mesh.nodes()[node]);
    let region = mesh.element_regions()[element];
    for point in rule.points {
        // The mesh excludes elements without a valid mapping.
        let Ok(map) = map_volume::<V, N>(&x, point.xi) else { continue };
        let shape = V::values(point.xi);
        let here: f64 = nodes.iter().zip(shape).map(|(&node, shape)| temperature[node] * shape).sum();
        each(State {
            region,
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

/// Runs `$function::<Element, N>(mesh, elements, rule, ...)` for the elements of the mesh, with the rule for conduction or for stored heat.
macro_rules! for_elements {
    (conduction, $mesh:expr, $function:ident($($argument:expr),*)) => {
        match $mesh.elements() {
            Elements::Tet4(all) => $function::<Tet4, 4>($mesh, all, &TET_1, $($argument),*),
            Elements::Tet10(all) => $function::<Tet10, 10>($mesh, all, &TET_4, $($argument),*),
        }
    };
    (storage, $mesh:expr, $function:ident($($argument:expr),*)) => {
        match $mesh.elements() {
            Elements::Tet4(all) => $function::<Tet4, 4>($mesh, all, &TET_4, $($argument),*),
            Elements::Tet10(all) => $function::<Tet10, 10>($mesh, all, &TET_14, $($argument),*),
        }
    };
}

/// Elements of regions whose property depends on the temperature.
fn elements<const R: usize, const C: usize>(mesh: &Mesh, properties: &[Table<R, C>]) -> Vec<usize> {
    let depends = |region: &usize| properties.get(*region).is_some_and(|table| table.as_constant().is_none());
    let regions = mesh.element_regions().iter().enumerate();
    regions.filter(|(_, region)| depends(region)).map(|(element, _)| element).collect()
}

impl Variable {
    pub(super) fn new(mesh: &Mesh, conductivities: Vec<Table<3, 3>>, capacities: Vec<Table<1, 1>>) -> Self {
        let (conducting, storing) = (elements(mesh, &conductivities), elements(mesh, &capacities));
        let (at_nodes, of_node) = if conducting.is_empty() {
            Default::default()
        } else {
            conductivities_at_nodes(mesh, &conductivities)
        };
        let without_peaks = capacities.iter().map(Table::without_peaks).collect();
        Self { conductivities, conducting, capacities, without_peaks, storing, at_nodes, of_node }
    }

    /// The same properties with only a part of the variation of the conductivities: a factor moves the traces of every table towards each other, from equal ones for 0 to the given ones for 1.
    fn with_variation(&self, mesh: &Mesh, part: f64) -> Self {
        let conductivities = self.conductivities.iter().map(|table| table.with_variation(part)).collect();
        Self::new(mesh, conductivities, self.capacities.clone())
    }

    pub(super) fn is_empty(&self) -> bool {
        self.conducting.is_empty() && self.storing.is_empty()
    }

    /// Heat capacities of the regions in J/(m³ K), zero where they depend on the temperature.
    pub(super) fn constant_capacities(&self) -> Vec<f64> {
        self.capacities.iter().map(|table| table.as_constant().map_or(0.0, |[[value]]| value)).collect()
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

/// Adds `∫ c(T) N N dV`.
fn add_capacity<V: ReferenceElement<3, N>, const N: usize>(
    mesh: &Mesh,
    all: &[[usize; N]],
    rule: &QuadratureRule<3>,
    field: Field<'_>,
    matrix: &mut SymmetricMatrix,
) {
    let groups: Vec<_> = field.variable.storing.iter().map(|&element| all[element]).collect();
    let local = |group: usize| {
        let mut local = [[0.0; N]; N];
        let element = (field.variable.storing[group], &groups[group]);
        at_points::<V, N>(field, mesh, rule, element, |point| {
            let ([[capacity]], _) = field.variable.capacities[point.region].at(point.temperature);
            for b in 0..N {
                for a in 0..=b {
                    local[a][b] += capacity * point.volume * point.shape[a] * point.shape[b];
                }
            }
        });
        Ok::<_, std::convert::Infallible>(local)
    };
    let Ok(()) = matrix.add(&groups, local);
}

/// Share of the nodes in the heat that is stored when the temperature of `before` becomes that of `field`.
#[derive(Clone, Copy)]
enum Share {
    /// `∫ ΔH N dV`, as in the equations.
    Equations,
    /// `∫ ΔH / ΔT N dV ΔT_node`: what the change at each node alone contributes. Both have the same sum.
    Cause,
}

/// Adds the heat stored in elements whose heat capacity depends on the temperature to the nodes.
fn add_stored<V: ReferenceElement<3, N>, const N: usize>(
    mesh: &Mesh,
    all: &[[usize; N]],
    rule: &QuadratureRule<3>,
    field: Field<'_>,
    before: Before<'_>,
    share: Share,
    sum: &mut [f64],
) {
    let shift = field.reference - before.reference;
    let local = |&element: &usize| {
        let nodes = &all[element];
        let changes = nodes.map(|node| field.temperature[node] - before.temperature[node] + shift);
        let mut local = [0.0; N];
        at_points::<V, N>(field, mesh, rule, (element, nodes), |point| {
            let change: f64 = point.shape.iter().zip(changes).map(|(shape, change)| shape * change).sum();
            let table = &field.variable.capacities[point.region];
            let start = point.temperature - change;
            let [[heat]] = table.integral(start, change);
            for a in 0..N {
                let part = match share {
                    Share::Equations => heat,
                    Share::Cause if change == 0.0 => table.at(start).0[0][0] * changes[a],
                    Share::Cause => heat / change * changes[a],
                };
                local[a] += part * point.volume * point.shape[a];
            }
        });
        local
    };
    let parts: Vec<_> = field.variable.storing.par_iter().map(local).collect();
    for (&element, part) in field.variable.storing.iter().zip(parts) {
        all[element].iter().zip(part).for_each(|(&node, part)| sum[node] += part);
    }
}

/// Largest `∫ c |e| dV / ∫ c₀ dV` of an element for an error `e` of the temperature, where `c₀` is the heat capacity without its peaks.
fn largest_later_error<V: ReferenceElement<3, N>, const N: usize>(
    mesh: &Mesh,
    all: &[[usize; N]],
    rule: &QuadratureRule<3>,
    field: Field<'_>,
    error: &[f64],
) -> f64 {
    let later = |&element: &usize| {
        let nodes = &all[element];
        let (mut heat, mut capacity) = (0.0, 0.0);
        at_points::<V, N>(field, mesh, rule, (element, nodes), |point| {
            let here: f64 = nodes.iter().zip(point.shape).map(|(&node, shape)| error[node] * shape).sum();
            let [present, later] = [&field.variable.capacities, &field.variable.without_peaks]
                .map(|tables| tables[point.region].at(point.temperature).0[0][0]);
            heat += present * here.abs() * point.volume;
            capacity += later * point.volume;
        });
        if capacity > 0.0 { heat / capacity } else { 0.0 }
    };
    field.variable.storing.par_iter().map(later).reduce(|| 0.0, f64::max)
}

/// Largest change of the heat capacity at an integration point by `direction`, relative to its value.
fn largest_capacity_change<V: ReferenceElement<3, N>, const N: usize>(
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
            let table = &field.variable.capacities[point.region];
            let ([[c]], _) = table.at(point.temperature);
            let ([[next]], _) = table.at(point.temperature + change);
            // The step stores `c` times its length, but the enthalpy also contains a peak that it has jumped over.
            let [[heat]] = table.integral(point.temperature, change);
            let mean = if change == 0.0 { c } else { heat / change };
            largest = largest.max((next - c).abs().max((mean - c).abs()) / c);
        });
        largest
    };
    field.variable.storing.par_iter().map(largest).reduce(|| 0.0, f64::max)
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
    let groups: Vec<_> = field.variable.conducting.iter().map(|&element| all[element]).collect();
    let local = |group: usize| {
        let mut local = [[0.0; N]; N];
        let element = (field.variable.conducting[group], &groups[group]);
        at_points::<V, N>(field, mesh, rule, element, |point| {
            let (k, _) = field.variable.conductivities[point.region].at(point.temperature);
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
            let (_, slope) = field.variable.conductivities[point.region].at(point.temperature);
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
    let parts: Vec<_> = field.variable.conducting.par_iter().map(local).collect();
    for (&element, part) in field.variable.conducting.iter().zip(parts) {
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
            let (k, slope) = field.variable.conductivities[point.region].at(point.temperature);
            let (next, _) = field.variable.conductivities[point.region].at(point.temperature + change);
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
    field.variable.conducting.par_iter().map(largest).reduce(|| 0.0, f64::max)
}

/// First integration point or node of `elements` whose temperature is outside the table of its region: region and temperature in K.
fn first_outside<V: ReferenceElement<3, N>, const N: usize>(
    mesh: &Mesh,
    all: &[[usize; N]],
    rule: &QuadratureRule<3>,
    field: Field<'_>,
    elements: &[usize],
    covers: impl Fn(usize, f64) -> bool,
) -> Option<(usize, f64)> {
    elements.iter().find_map(|&element| {
        let region = mesh.element_regions()[element];
        let mut outside = None;
        let mut check = |temperature: f64| {
            if !covers(region, temperature) {
                outside = outside.or(Some((region, temperature)));
            }
        };
        at_points::<V, N>(field, mesh, rule, (element, &all[element]), |point| check(point.temperature));
        // Nodes of the boundary can be warmer or colder than all integration points.
        all[element].iter().for_each(|&node| check(field.temperature[node] + field.reference));
        outside
    })
}

/// Change of a temperature in K whose fourth power grows by `4 T³ step`.
///
/// If radiation alone holds a part, its equation is linear in `T⁴`, and from a low start this comes much closer to the solution than `step`, which can be a hundred times too long.
/// Downwards, `step` itself is never too long.
fn radiated(temperature: f64, step: f64) -> f64 {
    if step <= 0.0 || temperature <= 0.0 {
        return step;
    }
    temperature * (0.25 * (4.0 * step / temperature).ln_1p()).exp_m1()
}

/// Accuracy of a step after one that changed the properties by `last_change`. The error of an exact step would be about the square of this, so more would be wasted.
fn step_tolerance(last_change: f64) -> f64 {
    (0.1 * last_change * last_change).clamp(TOLERANCE, USEFUL_REDUCTION)
}

/// Derivative of the equations at a temperature, for the free unknowns.
pub(super) struct Derivative<'s, 'a> {
    pub system: &'s System<'a>,
    /// Matrix for all nodes at this temperature, without the change of the conductivity and what surfaces receive from each other.
    pub symmetric: &'s SymmetricMatrix,
    pub weight: f64,
    /// Relative to `reference`.
    pub temperature: &'s [f64],
    pub reference: f64,
    /// Whether the gradients of the temperature mean something, and with them the change of the conductivity. At a uniform start, they do not.
    pub has_gradients: bool,
}

impl Derivative<'_, '_> {
    /// The part that is not symmetric, for a change of all nodes.
    pub(super) fn rest(&self, direction: &[f64]) -> Vec<f64> {
        let Self { system, weight, temperature, reference, .. } = self;
        let field = Field { variable: &system.variable, temperature, reference: *reference };
        let mut sum = vec![0.0; direction.len()];
        if self.has_gradients && !system.variable.is_empty() {
            for_elements!(conduction, system.mesh, add_change(field, &mut sum, *weight, direction));
        }
        system.add_enclosed_change(temperature, *reference, direction, -weight, &mut sum);
        sum
    }

    /// Change of the free equations for a change of all nodes.
    pub(super) fn apply(&self, direction: &[f64]) -> Vec<f64> {
        let (symmetric, rest) = (self.symmetric.multiply(direction), self.rest(direction));
        let sum: Vec<_> = symmetric.iter().zip(rest).map(|(symmetric, rest)| symmetric + rest).collect();
        self.system.elimination.reduce(&sum)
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

    /// Step of Newton's method. `start` is the step with the symmetric matrix alone, which is returned if the exact one cannot be found. Long steps are then shortened or rejected by
    /// [`damped_length`](System::damped_length), and the residual of the result is checked in any case.
    /// `last_change` is the relative change of the conductivity by the step before, or 0 for the full accuracy.
    pub(super) fn step(
        &self,
        factorization: &dyn Factorization,
        start: &[f64],
        last_change: f64,
    ) -> Vec<f64> {
        self.useful(factorization, start, last_change).unwrap_or_else(|| start.to_vec())
    }

    /// Like [`step`](Self::step), but nothing if the method of generalized minimal residuals gets no useful result.
    pub(super) fn useful(
        &self,
        factorization: &dyn Factorization,
        start: &[f64],
        last_change: f64,
    ) -> Option<Vec<f64>> {
        let found = self.approximate(factorization, start, step_tolerance(last_change)).ok();
        found.filter(|(_, reduction)| *reduction <= USEFUL_REDUCTION).map(|(step, _)| step)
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
        for_elements!(conduction, self.mesh, add_conduction(field, &mut sum, weight));
        Cow::Owned(sum)
    }

    /// Largest relative change of a conductivity or a heat capacity by a step.
    pub(super) fn property_change(&self, temperature: &[f64], direction: &[f64], reference: f64) -> f64 {
        let field = Field { variable: &self.variable, temperature, reference };
        let conductivity = for_elements!(conduction, self.mesh, largest_change(field, direction));
        let capacity = for_elements!(storage, self.mesh, largest_capacity_change(field, direction));
        conductivity.max(capacity)
    }

    /// Largest error in K that an error of the temperature can become in an element.
    ///
    /// Within a peak of the heat capacity, a large error of the heat is a small one of the temperature. It grows when the body leaves the peak.
    pub(super) fn later_error(&self, temperature: &[f64], reference: f64, error: &[f64]) -> f64 {
        let field = Field { variable: &self.variable, temperature, reference };
        for_elements!(storage, self.mesh, largest_later_error(field, error))
    }

    /// `matrix + ∫ c(T) N N dV` over the elements whose heat capacity depends on the temperature.
    pub(super) fn with_capacity<'m>(
        &self,
        matrix: &'m SymmetricMatrix,
        temperature: &[f64],
        reference: f64,
    ) -> Cow<'m, SymmetricMatrix> {
        if self.variable.storing.is_empty() {
            return Cow::Borrowed(matrix);
        }
        let mut sum = matrix.clone();
        let field = Field { variable: &self.variable, temperature, reference };
        for_elements!(storage, self.mesh, add_capacity(field, &mut sum));
        Cow::Owned(sum)
    }

    /// Heat in J stored since `before` in elements whose heat capacity depends on the temperature, `∫ ΔH N dV`.
    pub(super) fn variable_stored(
        &self,
        temperature: &[f64],
        reference: f64,
        before: Before<'_>,
    ) -> Vec<f64> {
        self.stored_by(Share::Equations, temperature, reference, before)
    }

    /// The same heat in total, but for each node what its own change of temperature contributes.
    pub(super) fn variable_stored_by_cause(
        &self,
        temperature: &[f64],
        reference: f64,
        before: Before<'_>,
    ) -> Vec<f64> {
        self.stored_by(Share::Cause, temperature, reference, before)
    }

    fn stored_by(&self, share: Share, temperature: &[f64], reference: f64, before: Before<'_>) -> Vec<f64> {
        let field = Field { variable: &self.variable, temperature, reference };
        let mut sum = vec![0.0; temperature.len()];
        for_elements!(storage, self.mesh, add_stored(field, before, share, &mut sum));
        sum
    }

    /// Checks that all properties are known at the temperatures of a solution.
    pub(super) fn check_tables(&self, temperature: &[f64], reference: f64) -> Result<(), ThermalError> {
        let variable = &self.variable;
        let field = Field { variable, temperature, reference };
        let error = |property, (region, temperature): (usize, f64), range: Option<[f64; 2]>| {
            let region = self.mesh.regions()[region].name().into();
            Err(ThermalError::OutsideTable {
                property,
                region,
                temperature,
                range: range.unwrap_or_default(),
            })
        };
        let covers = |region: usize, temperature| variable.conductivities[region].covers(temperature);
        if let Some(found) =
            for_elements!(conduction, self.mesh, first_outside(field, &variable.conducting, covers))
        {
            return error("conductivity", found, variable.conductivities[found.0].range());
        }
        let covers = |region: usize, temperature| variable.capacities[region].covers(temperature);
        match for_elements!(storage, self.mesh, first_outside(field, &variable.storing, covers)) {
            Some(found) => error("heat capacity", found, variable.capacities[found.0].range()),
            None => Ok(()),
        }
    }

    /// Solves the equations of one stage of a time step from `temperature`, which has the prescribed values. Returns the number of factorizations.
    ///
    /// Like [`solve_stage`](Self::solve_stage), but for properties that depend on the temperature and for radiation between surfaces. Every step uses the exact derivative, whatever temperature `factorization` belongs to: it only has to be close
    /// enough for the method of generalized minimal residuals to converge, and is replaced when it is not.
    pub(super) fn solve_variable_stage(
        &self,
        stage: &mut Equations<'_, '_>,
        uniform: &[f64],
        temperature: &mut Vec<f64>,
        factorization: &mut Option<Box<dyn Factorization>>,
        analysis: &dyn Analysis,
    ) -> Result<usize, ThermalError> {
        let zero = vec![0.0; temperature.len()];
        let mut factorizations = 0;
        let mut last_change = 1.0;
        let mut is_second_attempt = false;
        let mut correction = 0.0;
        // Largest residual so far, and what the linear solver left of the last one, both as temperatures by the factorization.
        let mut largest: f64 = 0.0;
        let mut left = 0.0;
        // Whether the factorization was made in this stage.
        let mut is_of_stage = false;
        for _ in 0..MAX_STAGE_STEPS {
            self.recentre(stage, uniform, temperature);
            let reference = stage.case.reference;
            let net = self.net(stage, temperature)?;
            let symmetric = self.stage_tangent(stage, temperature);
            let reduced = self.elimination.reduce(&net);
            let is_new = factorization.is_none();
            let current = match factorization.take() {
                Some(known) => Ok(known),
                None => {
                    factorizations += 1;
                    analysis.factorize(self.elimination.reduce_matrix(&symmetric))
                }
            };
            let solved = current.and_then(|current| {
                let start = current.solve_correction(&reduced)?.values;
                Ok((current, start))
            });
            let (current, start) = match solved {
                Ok(solved) => solved,
                Err(_) if !is_new => continue,
                Err(error) if is_hardly_held(&error) && !is_second_attempt && self.radiates() => {
                    // In a very long step, only radiation holds the temperature, and hardly does so at a few kelvin.
                    is_second_attempt = true;
                    let warm = self.warm_start(stage.case, stage.time, temperature)?;
                    *temperature = self.elimination.with_uniform(warm, temperature);
                    continue;
                }
                Err(error) => return Err(error.into()),
            };
            let size = norm(&start);
            // Another factorization measures with another scale.
            largest = if is_new { size } else { largest.max(size) };
            is_of_stage |= is_new;
            let derivative = Derivative {
                system: self,
                symmetric: &symmetric,
                weight: stage.weight,
                temperature: &temperature[..],
                reference,
                has_gradients: true,
            };
            let mut step = None;
            // The last step must be accurate, whatever the step before it suggested.
            for last_change in [last_change, 0.0] {
                let found = derivative.approximate(current.as_ref(), &start, step_tolerance(last_change));
                let found = found.ok().filter(|(_, reduction)| *reduction <= USEFUL_REDUCTION);
                let Some((direction, reduction)) = found else {
                    step = None;
                    break;
                };
                left = reduction * size;
                let direction = self.elimination.expand(&direction, &zero);
                let change = self.relative_change(stage.case, stage.time, temperature, &direction)?;
                step = Some((direction, change));
                if change > CONVERGED_CHANGE {
                    break;
                }
            }
            let is_rounding = self.is_rounding(&symmetric, &stage.load, temperature, &net);
            let step = match step {
                Some((direction, change)) if change > QUADRATIC_CHANGE && !is_rounding => self
                    .damped_length(stage, current.as_ref(), temperature, (&start, &direction))?
                    .map(|step| (step, change)),
                step => step,
            };
            let Some((step, change)) = step else {
                if is_new {
                    break;
                }
                continue;
            };
            *temperature = moved(temperature, 1.0, &step);
            correction = step.iter().fold(0.0, |largest: f64, step| largest.max(step.abs()));
            // Where the properties are constant, a step of any length leaves them unchanged, so the linear equations must be solved as well.
            let is_solved = left <= TOLERANCE * largest;
            if change <= CONVERGED_CHANGE && is_solved || is_rounding && change >= 0.5 * last_change {
                *factorization = Some(current);
                return Ok(factorizations);
            }
            // The next step reduces what is left further, and faster with a new factorization.
            *factorization = (is_of_stage || change > CONVERGED_CHANGE).then_some(current);
            last_change = change;
        }
        Err(ThermalError::NoConvergence { iterations: MAX_STAGE_STEPS, correction })
    }

    /// Symmetric part of the derivative of a stage for all nodes.
    pub(super) fn stage_tangent(&self, stage: &Equations<'_, '_>, temperature: &[f64]) -> SymmetricMatrix {
        let reference = stage.case.reference;
        let matrix = self.with_conduction(stage.matrix, stage.weight, temperature, reference);
        let tangent = self.tangent(&matrix, stage.weight, temperature, reference);
        self.with_capacity(&tangent, temperature, reference).into_owned()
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

    /// Changes of the temperature by the part of the step `direction` to take, where `start` is the step with the symmetric matrix alone. The factorization turns what the equations lack into a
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
        let shortest = match (self.variable.storing.is_empty(), self.cavities.is_empty()) {
            (false, _) => SHORTEST_STORING_STEP,
            (true, false) => SHORTEST_RADIATING_STEP,
            (true, true) => SHORTEST_STEP,
        };
        let reference = equations.case.reference;
        let mut factor = 1.0;
        // With radiation between surfaces, every step is tried along the temperature and along its fourth power.
        let mut is_curved = false;
        while factor >= shortest {
            let mut change = self.transformed(temperature, reference, factor, direction);
            if is_curved {
                let radiated =
                    |(change, here): (&mut f64, &f64)| *change = radiated(here + reference, *change);
                change.iter_mut().zip(temperature).for_each(radiated);
            }
            let change = self.elimination.tied(change);
            let net = self.net(equations, &moved(temperature, 1.0, &change))?;
            let net = self.elimination.reduce(&net);
            // Without an answer, the calculation can still start again in stages.
            let Ok(left) = factorization.solve_correction(&net) else { return Ok(None) };
            if norm(&left.values) <= (1.0 - SUFFICIENT_DECREASE * factor) * size {
                return Ok(Some(change));
            }
            is_curved = !is_curved && !self.cavities.is_empty();
            if !is_curved {
                factor *= 0.5;
            }
        }
        Ok(None)
    }
}

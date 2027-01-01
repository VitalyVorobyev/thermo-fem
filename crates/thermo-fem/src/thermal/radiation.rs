//! Steady conduction with radiation to the surroundings or conductivities that depend on the temperature, and its response to small changes of the load.
//!
//! With constant conductivities, the discrete equations `K T = f + ∫ ε σ (T_s⁴ - |T| T³) N dA` are those of the minimum of a convex function, so the solution is
//! unique (book chapter "Heat conduction"). `|T| T³` continues `T⁴` to negative temperatures, which iterates can have.

use std::borrow::Cow;
use std::collections::BTreeMap;

use super::{
    Before, Case, Derivative, HeatBalance, Instant, STEFAN_BOLTZMANN, SteadyTemperature, System,
    TemperatureChange, ThermalError, ThermalLoads, face_array, integrate_facets, integrate_surface,
};
use crate::assembly::SymmetricMatrix;
use crate::constraint::residual;
use crate::element::quadrature::TRI_7;
use crate::element::{ReferenceElement, Tri3, Tri6, map_surface};
use crate::linsolve::{Analysis, Factorization, MAX_BACKWARD_ERROR, SolveError};
use crate::mesh::{Elements, Mesh, Surface};

/// Steps of Newton's method before it gives up. Far above the solution, a step reduces the temperature to about 3/4: from
/// 10000 K to 4 K, that takes 27 steps, and a few more reach full precision.
const MAX_ITERATIONS: usize = 60;

/// The same with conductivities that depend on the temperature, without radiation, before they are restored [in stages](System::solve_in_stages) instead. Where the steps work, they need far fewer.
const MAX_VARIABLE_ITERATIONS: usize = 25;

/// First part of the variation of the conductivities that is restored at once.
const FIRST_STAGE: f64 = 0.25;
/// Smallest such part before the iteration gives up.
const SMALLEST_STAGE: f64 = 1e-3;

/// Relative change after which the next one would be about its square, below the precision of the numbers.
pub(super) const CONVERGED_CHANGE: f64 = 1e-8;

/// Relative change below which a step is not checked, because rounding could decide the check.
pub(super) const QUADRATIC_CHANGE: f64 = 1e-4;

/// Ratio of two consecutive changes above which a factorization is replaced. A factorization costs as much as tens of solutions.
const SLOW_RATIO: f64 = 0.1;

/// Temperatures relative to the reference of `case`, with the load vector and the net heat into every node for the same reference.
struct Iterate<'l> {
    case: Case<'l>,
    load: Vec<f64>,
    temperature: Vec<f64>,
    net: Vec<f64>,
}

/// Where an iteration starts.
#[derive(Clone)]
struct Begin<'l> {
    case: Case<'l>,
    temperature: Vec<f64>,
    /// For a uniform start, a second one that is used if radiation hardly holds the temperature at the first one, or no step from there reduces the residual.
    warmer: Option<Vec<f64>>,
}

/// Where it ends, with the last tangent and the largest change of the temperature in every step.
struct Solved<'l> {
    iterate: Iterate<'l>,
    factorization: Box<dyn Factorization>,
    corrections: Vec<f64>,
}

/// `A T = f + weight ∫ ε σ (T_s⁴ - |T| T³) N dA`. For a steady problem, `A` is `K` and `weight` is 1. For a stage of a time step, `A` is `C + s K`, and
/// `s` in s is the weight.
pub(super) struct Equations<'e, 'l> {
    pub case: Case<'l>,
    pub time: Instant,
    pub matrix: &'e SymmetricMatrix,
    pub load: Cow<'e, [f64]>,
    pub weight: f64,
    /// For a stage of a time step, the temperature since which heat has been stored where the heat capacity depends on the temperature. Elsewhere, `A` contains the capacity.
    pub before: Option<Before<'e>>,
}

/// `temperature + factor * direction`.
pub(super) fn moved(temperature: &[f64], factor: f64, direction: &[f64]) -> Vec<f64> {
    temperature.iter().zip(direction).map(|(value, step)| value + factor * step).collect()
}

/// `ε σ (T_s⁴ - |T| T³)` in W/m². Both temperatures are given relative to `reference`, and their difference is not rounded.
fn flux(emissivity: f64, surroundings: f64, temperature: f64, reference: f64) -> f64 {
    let (s, t) = (surroundings + reference, temperature + reference);
    let difference = if t >= 0.0 {
        (surroundings - temperature) * (s + t) * (s * s + t * t)
    } else {
        s.powi(4) + t.powi(4)
    };
    emissivity * STEFAN_BOLTZMANN * difference
}

/// `σ (|T| T³ - T_r⁴)` in W/m² with the temperature relative to the reference `T_r`.
pub(super) fn emission(temperature: f64, reference: f64) -> f64 {
    -flux(1.0, 0.0, temperature, reference)
}

/// Derivative of `ε σ |T| T³` in W/(m² K) at an absolute temperature.
pub(super) fn slope(emissivity: f64, temperature: f64) -> f64 {
    4.0 * emissivity * STEFAN_BOLTZMANN * temperature.abs().powi(3)
}

/// Whether the cause can be a matrix that is almost singular, because radiation hardly holds the temperature. A direct solver notices that directly. An iteration may also fail to converge.
pub(super) fn is_hardly_held(error: &SolveError) -> bool {
    matches!(
        error,
        SolveError::NotPositiveDefinite { .. }
            | SolveError::IllConditioned
            | SolveError::NotConverged { .. }
            | SolveError::Inaccurate { .. }
    )
}

impl System<'_> {
    /// Adds the radiation into the body to a load vector, and its totals to `flows`.
    pub(super) fn add_radiation(
        &self,
        case: Case<'_>,
        time: Instant,
        temperature: &[f64],
        load: &mut [f64],
        flows: &mut BTreeMap<String, f64>,
    ) -> Result<(), ThermalError> {
        for (name, &(surface, emissivity)) in &self.radiators {
            let value = &case.loads.surroundings[name];
            let mut total = 0.0;
            integrate_surface(self.mesh, surface, |point| {
                let at = point.position;
                let surroundings =
                    case.temperature("temperature of the surroundings", name, value, at, time)?;
                let here = point.interpolate(temperature);
                let flow = flux(emissivity, surroundings, here, case.reference) * point.measure;
                total += flow;
                point.add_to(load, flow);
                Ok(())
            })?;
            *flows.entry(name.clone()).or_default() += total;
        }
        self.add_enclosed(case, time, temperature, load, flows)
    }

    /// `matrix + weight ∫ 4 ε σ |T|³ N N dA` at a temperature relative to `reference`.
    pub(super) fn tangent(
        &self,
        matrix: &SymmetricMatrix,
        weight: f64,
        temperature: &[f64],
        reference: f64,
    ) -> SymmetricMatrix {
        let mut tangent = matrix.clone();
        for (surface, emissivity) in self.radiating() {
            let factor = weight * emissivity;
            match self.mesh.elements() {
                Elements::Tet4(_) => {
                    add_slope::<Tri3, 3>(&mut tangent, self.mesh, surface, factor, temperature, reference);
                }
                Elements::Tet10(_) => {
                    add_slope::<Tri6, 6>(&mut tangent, self.mesh, surface, factor, temperature, reference);
                }
            }
        }
        tangent
    }

    /// Two uniform temperatures from which the iteration can start, relative to the reference. Both are at least the highest one
    /// given, because at the temperature of cold surroundings the tangent can be so small that it cannot be told from a singular one.
    ///
    /// At the first one, all radiating surfaces together emit the heat supplied. It is usually close to the solution. But a small part
    /// that receives the heat beside a large cold one is much hotter. At the second one, the surface that emits least would emit
    /// all heat alone, so no part needs to be hotter to get rid of its heat, unless it lies behind others that radiate to it. From there the iteration takes more steps.
    fn starts(&self, case: Case<'_>, highest: f64, heat: &HeatBalance) -> [f64; 2] {
        if !self.radiates() {
            return [0.0; 2];
        }
        let supplied: f64 = heat.sources.values().chain(heat.fluxes.values()).map(|flow| flow.max(0.0)).sum();
        let emitting = self
            .radiating()
            .map(|(surface, emissivity)| emissivity * STEFAN_BOLTZMANN * self.mesh.area(surface));
        [emitting.clone().sum::<f64>(), emitting.fold(f64::INFINITY, f64::min)]
            .map(|emitting| (highest.powi(4) + supplied / emitting).sqrt().sqrt() - case.reference)
    }

    /// Steps of Newton's method from any start before it gives up.
    fn max_iterations(&self) -> usize {
        // Radiation alone can need many steps, whatever the conductivity.
        let is_simple = self.variable.is_empty() || self.radiates();
        if is_simple { MAX_ITERATIONS } else { MAX_VARIABLE_ITERATIONS }
    }

    /// Newton's method from a given temperature.
    fn iterate<'l>(&self, begin: Begin<'l>, analysis: &dyn Analysis) -> Result<Solved<'l>, ThermalError> {
        let Begin { case: given, temperature, mut warmer } = begin;
        // A uniform start says nothing about the gradients that the exact derivative needs.
        let mut is_uniform = warmer.is_some();
        let mut iterate = self.centred(given, temperature)?;

        let zero = vec![0.0; self.mesh.nodes().len()];
        let mut corrections: Vec<f64> = Vec::new();
        let mut last_change = 1.0_f64;
        let max_iterations = self.max_iterations();
        loop {
            let Iterate { case, load, temperature, net } = &iterate;
            let frozen = self.with_conduction(&self.matrix, 1.0, temperature, case.reference);
            let symmetric = self.tangent(&frozen, 1.0, temperature, case.reference);
            let tangent = self.elimination.reduce_matrix(&symmetric);
            let reduced = self.elimination.reduce(net);
            // An iterative solver finds out only while it solves.
            let solved = analysis.factorize(tangent).and_then(|factorization| {
                let direction = factorization.solve_correction(&reduced)?;
                Ok((factorization, direction))
            });
            let (factorization, direction) = match solved {
                Err(error) if is_hardly_held(&error) && self.radiates() => {
                    let Some(warmer) = warmer.take() else { return Err(error.into()) };
                    iterate = self.centred(given, warmer)?;
                    (is_uniform, last_change) = (true, 1.0);
                    corrections.clear();
                    continue;
                }
                result => result?,
            };
            let has_gradients = !is_uniform;
            let is_exact = !self.cavities.is_empty() || !self.variable.is_empty() && has_gradients;
            is_uniform = false;
            let start = direction.values;
            let mut direction = self.elimination.expand(&start, &zero);
            let mut change = 0.0;
            if is_exact {
                let reference = case.reference;
                let derivative = Derivative {
                    system: self,
                    symmetric: &symmetric,
                    weight: 1.0,
                    temperature,
                    reference,
                    has_gradients,
                };
                // The last step must be accurate, whatever the step before it suggested.
                for last_change in [last_change, 0.0] {
                    let step = derivative.step(factorization.as_ref(), &start, last_change);
                    direction = self.elimination.expand(&step, &zero);
                    change = self.relative_change(*case, Instant::Steady, temperature, &direction)?;
                    if change > CONVERGED_CHANGE {
                        break;
                    }
                }
            } else {
                change = self.relative_change(*case, Instant::Steady, temperature, &direction)?;
            }

            let equations = self.steady_equations(*case, load);
            let is_rounding = self.is_rounding(&frozen, load, temperature, net);
            let is_checked = change > QUADRATIC_CHANGE && !is_rounding;
            let step = if is_checked && is_exact {
                let steps = (&start[..], &direction[..]);
                match self.damped_length(&equations, factorization.as_ref(), temperature, steps)? {
                    Some(step) => step,
                    None => {
                        if let Some(warmer) = warmer.take() {
                            iterate = self.centred(given, warmer)?;
                            (is_uniform, last_change) = (true, 1.0);
                            corrections.clear();
                            continue;
                        }
                        let correction =
                            direction.iter().fold(0.0, |largest: f64, step| largest.max(step.abs()));
                        return Err(ThermalError::NoConvergence {
                            iterations: corrections.len(),
                            correction,
                        });
                    }
                }
            } else if is_checked && self.radiates() {
                let factor = self.step_length(&equations, temperature, net, &direction)?;
                direction.iter().map(|step| factor * step).collect()
            } else {
                direction
            };
            last_change = change;
            let next = moved(temperature, 1.0, &step);
            let correction = step.iter().fold(0.0, |largest: f64, step| largest.max(step.abs()));
            iterate = self.centred(*case, next)?;
            // Changes also decrease slowly if rounding makes the tangent too stiff. Then the solution is still far away, which the residual shows.
            let stagnates = corrections.last().is_some_and(|&last| correction >= 0.5 * last);
            corrections.push(correction);
            if change <= CONVERGED_CHANGE || is_rounding && stagnates {
                return Ok(Solved { iterate, factorization, corrections });
            }
            if corrections.len() == max_iterations {
                return Err(ThermalError::NoConvergence { iterations: max_iterations, correction });
            }
        }
    }

    /// Solves with conductivities that vary little first, and then restores their variation in stages, each of which starts at the solution of the one before. This also works where they change by orders of
    /// magnitude within a few kelvin, and a start far from the solution is of no use (book chapter "Heat conduction").
    fn solve_in_stages<'l>(
        &self,
        begin: Begin<'l>,
        analysis: &dyn Analysis,
    ) -> Result<Solved<'l>, ThermalError> {
        let mut solved = self.with_variation(0.0).iterate(begin, analysis)?;
        let mut corrections = std::mem::take(&mut solved.corrections);
        let (mut variation, mut stage) = (0.0, FIRST_STAGE);
        loop {
            let next = f64::min(variation + stage, 1.0);
            let Iterate { case, temperature, .. } = &solved.iterate;
            let begin = Begin { case: *case, temperature: temperature.clone(), warmer: None };
            let result = if next < 1.0 {
                self.with_variation(next).iterate(begin, analysis)
            } else {
                self.iterate(begin, analysis)
            };
            match result {
                Ok(mut found) => {
                    corrections.append(&mut found.corrections);
                    solved = found;
                    if next == 1.0 {
                        return Ok(Solved { corrections, ..solved });
                    }
                    (variation, stage) = (next, 2.0 * stage);
                }
                Err(ThermalError::NoConvergence { .. }) if stage > SMALLEST_STAGE => stage *= 0.25,
                Err(error) => return Err(error),
            }
        }
    }

    /// Solves a load case with radiation or conductivities that depend on the temperature by Newton's method.
    pub(super) fn solve_nonlinear(
        &self,
        loads: &ThermalLoads<'_>,
        analysis: &dyn Analysis,
    ) -> Result<SteadyTemperature, ThermalError> {
        let [low, high] = self.given_temperatures(loads)?;
        let given = Case { loads, reference: low.midpoint(high), is_change: false };
        let (_, heat) = self.load(given, Instant::Steady)?;
        let free = self.elimination.free();
        let [start, high_start] = self
            .starts(given, high, &heat)
            .map(|start| self.elimination.with_uniform(start, &vec![0.0; self.mesh.nodes().len()]));
        let begin = Begin { case: given, temperature: start, warmer: Some(high_start) };
        let solved = match self.iterate(begin.clone(), analysis) {
            Err(ThermalError::NoConvergence { .. }) if !self.variable.is_empty() => {
                self.solve_in_stages(begin, analysis)?
            }
            result => result?,
        };
        let Solved { iterate, factorization, corrections } = solved;

        // The last step was relative to the iterate before it. If this was far away, rounding errors remain that one more correction
        // removes. The last tangent is accurate enough for it. If it cannot be calculated or is not small, it consists of rounding errors itself. The result is checked either way.
        let Iterate { case, load, mut temperature, net } = iterate;
        let rest = self.elimination.reduce(&net);
        // Only a complete solution checks whether rounding could change it. With radiation, the residual decides.
        if !self.radiates() {
            // Relative to the given temperatures. From the middle of the solution, a weakly held uniform change would be invisible.
            let shift = case.reference - given.reference;
            let solution: Vec<_> = temperature.iter().map(|value| value + shift).collect();
            let solution = self.elimination.restrict(&solution);
            factorization.solve(&factorization.matrix().multiply(&solution))?;
        }
        if let Ok(correction) = factorization.solve_correction(&rest) {
            let mut correction = correction.values;
            if !self.is_symmetric() {
                let frozen = self.with_conduction(&self.matrix, 1.0, &temperature, case.reference);
                let symmetric = self.tangent(&frozen, 1.0, &temperature, case.reference);
                let (temperature, reference) = (&temperature[..], case.reference);
                let derivative = Derivative {
                    system: self,
                    symmetric: &symmetric,
                    weight: 1.0,
                    temperature,
                    reference,
                    has_gradients: true,
                };
                correction = derivative.step(factorization.as_ref(), &correction, 0.0);
            }
            let size = correction.iter().fold(0.0, |largest: f64, step| largest.max(step.abs()));
            if corrections.last().is_some_and(|&last| size <= last) {
                let change = self.elimination.expand(&correction, &vec![0.0; temperature.len()]);
                temperature = moved(&temperature, 1.0, &change);
            }
        }

        let (_, mut heat) = self.load(case, Instant::Steady)?;
        let (_, owners) = self.prescribed_values(case, Instant::Steady)?;
        let net = self.net(&self.steady_equations(case, &load), &temperature)?;
        let frozen = self.with_conduction(&self.matrix, 1.0, &temperature, case.reference);
        let given_load = load.clone();
        let mut total = load;
        self.add_radiation(case, Instant::Steady, &temperature, &mut total, &mut heat.radiation)?;
        heat.add_reactions(&owners, self, &residual(&frozen, &total, &temperature));
        self.add_exchange(case, Instant::Steady, &temperature, &mut heat)?;
        temperature.iter_mut().for_each(|value| *value += case.reference);
        self.check_result(&temperature, 0.0, &heat)?;
        let largest = |values: &[f64]| values.iter().fold(0.0, |max: f64, value| max.max(value.abs()));
        let backward_error = match largest(&self.elimination.reduce(&net)) {
            0.0 => 0.0,
            missing => {
                let [temperature, load] = [&temperature, &given_load]
                    .map(|all| largest(&free.iter().map(|&node| all[node]).collect::<Vec<_>>()));
                missing / (factorization.matrix().norm() * temperature + load)
            }
        };
        if backward_error > MAX_BACKWARD_ERROR {
            return Err(SolveError::Inaccurate { backward_error }.into());
        }
        Ok(SteadyTemperature { values: temperature, heat, backward_error, corrections })
    }

    /// Whether what the equations lack at the nodes is no more than rounding errors can cause: a sum of `n` products has an error of up to about `n ε` times the
    /// sum of their absolute values. Then the size of a step says nothing about the distance from the solution.
    pub(super) fn is_rounding(
        &self,
        matrix: &SymmetricMatrix,
        load: &[f64],
        temperature: &[f64],
        net: &[f64],
    ) -> bool {
        let bound = |node: usize| {
            let (count, size) =
                matrix.row(node).fold((1.0, load[node].abs()), |(count, size), (column, value)| {
                    (count + 1.0, size + (value * temperature[column]).abs())
                });
            count * f64::EPSILON * size
        };
        let bounds: Vec<_> = (0..net.len()).map(bound).collect();
        let (net, bounds) = (self.elimination.reduce(net), self.elimination.reduce_bounds(&bounds));
        net.iter().zip(bounds).all(|(net, bound)| net.abs() <= bound)
    }

    /// The same temperatures relative to their own middle, with everything that follows from this reference.
    ///
    /// The solution can be far from the given temperatures, for example between a heat source and cold surroundings. Rounding errors of `K T`
    /// follow the distance from the reference. Where only weak radiation fixes the temperature of a part, they could be larger
    /// than the steps of the iteration and keep it from ending.
    fn centred<'l>(&self, mut case: Case<'l>, temperature: Vec<f64>) -> Result<Iterate<'l>, ThermalError> {
        let shift = self.middle(&temperature);
        case.reference += shift;
        let (load, _) = self.load(case, Instant::Steady)?;
        let (values, _) = self.prescribed_values(case, Instant::Steady)?;
        let shifted: Vec<_> = temperature.iter().map(|value| value - shift).collect();
        let temperature = self.elimination.expand(&self.elimination.restrict(&shifted), &values);
        let net = self.net(&self.steady_equations(case, &load), &temperature)?;
        Ok(Iterate { case, load, temperature, net })
    }

    fn steady_equations<'e, 'l>(&'e self, case: Case<'l>, load: &'e [f64]) -> Equations<'e, 'l> {
        Equations {
            case,
            time: Instant::Steady,
            matrix: &self.matrix,
            load: load.into(),
            weight: 1.0,
            before: None,
        }
    }

    /// Solves the equations of one stage of a time step from `temperature`, which has the prescribed values. Returns the number of
    /// factorizations.
    ///
    /// `factorization` can belong to the tangent at another temperature. The change of the temperature in one step moves the tangent only a little,
    /// so its solutions still approach the solution quickly, at a fraction of the effort. As soon as they do not, it is replaced
    /// by the one at the current temperature.
    ///
    /// Temperatures count from the middle of the current iterate, as in [`centred`](Self::centred). `stage` holds the reference at the end.
    /// `uniform` is the product of the matrix with a uniform temperature of 1. Heat capacity and convection alone contribute to it, so moving the
    /// reference causes no rounding errors from conduction.
    pub(super) fn solve_stage(
        &self,
        stage: &mut Equations<'_, '_>,
        uniform: &[f64],
        temperature: &mut Vec<f64>,
        factorization: &mut Option<Box<dyn Factorization>>,
        analysis: &dyn Analysis,
    ) -> Result<usize, ThermalError> {
        let zero = vec![0.0; temperature.len()];
        let mut factorizations = 0;
        // Relative changes by the last step with the present factorization, and by the last step with a tangent at its own temperature.
        let mut last: Option<f64> = None;
        let mut last_new: Option<f64> = None;
        let mut is_second_attempt = false;
        let mut correction = 0.0;
        for _ in 0..MAX_ITERATIONS {
            self.recentre(stage, uniform, temperature);

            let net = self.net(stage, temperature)?;
            let is_new = factorization.is_none();
            let current = match factorization.take() {
                Some(known) => Ok(known),
                None => {
                    factorizations += 1;
                    let tangent = self.tangent(stage.matrix, stage.weight, temperature, stage.case.reference);
                    analysis.factorize(self.elimination.reduce_matrix(&tangent))
                }
            };
            let reduced = self.elimination.reduce(&net);
            let solved = current.and_then(|current| {
                let direction = current.solve_correction(&reduced)?;
                Ok((current, direction))
            });
            let (current, direction) = match solved {
                Err(error) if is_hardly_held(&error) && !is_second_attempt => {
                    // In a very long step, only radiation holds the temperature, and hardly does so at a few kelvin.
                    is_second_attempt = true;
                    let warm = self.warm_start(stage.case, stage.time, temperature)?;
                    *temperature = self.elimination.with_uniform(warm, temperature);
                    last_new = None;
                    continue;
                }
                result => result?,
            };
            let direction = self.elimination.expand(&direction.values, &zero);
            let change = self.relative_change(stage.case, stage.time, temperature, &direction)?;
            let is_rounding = self.is_rounding(stage.matrix, &stage.load, temperature, &net);
            let ratio = last.map(|last| change / last);
            if !is_new && !is_rounding && ratio.is_some_and(|ratio| ratio > SLOW_RATIO) {
                last = None;
                continue;
            }
            let factor = if change > QUADRATIC_CHANGE && !is_rounding {
                self.step_length(stage, temperature, &net, &direction)?
            } else {
                1.0
            };
            // The proof that a step decreases the function needs the tangent at its start.
            if !is_new && factor < 1.0 {
                last = None;
                continue;
            }
            *temperature = moved(temperature, factor, &direction);
            correction = direction.iter().fold(0.0, |largest: f64, step| largest.max((factor * step).abs()));
            let is_done = if is_new {
                // The next change would be about the square of this one. If it is not much smaller than the one before and the residual is only rounding, no step gets closer.
                let stagnates = last_new.is_some_and(|last| change >= 0.5 * last);
                change <= CONVERGED_CHANGE || is_rounding && stagnates
            } else {
                match ratio {
                    // All later changes together, as a geometric series.
                    Some(ratio) if ratio <= SLOW_RATIO => {
                        change * ratio / (1.0 - ratio) <= CONVERGED_CHANGE * CONVERGED_CHANGE
                    }
                    Some(_) => is_rounding,
                    // How fast an old factorization converges is not known after one step.
                    None => change <= CONVERGED_CHANGE * CONVERGED_CHANGE,
                }
            };
            // The tangent changes by three times the relative change of the temperature, and the next change shrinks by as much.
            let is_kept = is_done || !is_new || 3.0 * change <= SLOW_RATIO;
            if is_kept {
                *factorization = Some(current);
            }
            if is_done {
                return Ok(factorizations);
            }
            last = is_kept.then_some(change);
            if is_new {
                last_new = Some(change);
            }
        }
        Err(ThermalError::NoConvergence { iterations: MAX_ITERATIONS, correction })
    }

    /// Counts the temperatures of a stage from the middle of the present ones.
    pub(super) fn recentre(&self, stage: &mut Equations<'_, '_>, uniform: &[f64], temperature: &mut [f64]) {
        let shift = self.middle(temperature);
        stage.case.reference += shift;
        temperature.iter_mut().for_each(|value| *value -= shift);
        stage.load.to_mut().iter_mut().zip(uniform).for_each(|(load, uniform)| *load -= shift * uniform);
    }

    /// Uniform temperature relative to the reference of `case` at which radiation holds the temperature of every part about as strongly as at the
    /// solution. None is hotter than all surroundings and all of `temperature`, unless it has to emit heat supplied. In the second stage of a step of TR-BDF2,
    /// the heat flow at its start counts again, so the solution can be 2^(1/4) times as high.
    pub(super) fn warm_start(
        &self,
        case: Case<'_>,
        time: Instant,
        temperature: &[f64],
    ) -> Result<f64, ThermalError> {
        let warmest = self.warmest_surroundings(case, time)?;
        let highest = temperature.iter().copied().fold(warmest, f64::max);
        let (_, heat) = self.load(case, time)?;
        let [_, high_start] = self.starts(case, highest + case.reference, &heat);
        Ok(high_start)
    }

    /// Middle between the lowest and the highest temperature that is not prescribed.
    fn middle(&self, temperature: &[f64]) -> f64 {
        let free = self.elimination.free();
        let (low, high) = free.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &node| {
            (low.min(temperature[node]), high.max(temperature[node]))
        });
        if low <= high { low.midpoint(high) } else { 0.0 }
    }

    /// What the equations lack at every node, which is zero at the free ones for the solution: `f - A T` plus radiation. For a steady
    /// problem, this is the net heat in W into the node.
    pub(super) fn net(
        &self,
        equations: &Equations<'_, '_>,
        temperature: &[f64],
    ) -> Result<Vec<f64>, ThermalError> {
        let Equations { case, time, matrix, load, weight, before } = equations;
        let mut net = vec![0.0; load.len()];
        self.add_radiation(*case, *time, temperature, &mut net, &mut BTreeMap::new())?;
        let matrix = self.with_conduction(matrix, *weight, temperature, case.reference);
        for ((net, load), conducted) in net.iter_mut().zip(load.iter()).zip(matrix.multiply(temperature)) {
            *net = load - conducted + weight * *net;
        }
        if let Some(before) = before {
            let stored = self.variable_stored(temperature, case.reference, *before);
            net.iter_mut().zip(stored).for_each(|(net, stored)| *net -= stored);
        }
        Ok(net)
    }

    /// Fraction of the step `direction` of Newton's method to take from `temperature`, where the equations lack `net`.
    fn step_length(
        &self,
        equations: &Equations<'_, '_>,
        temperature: &[f64],
        net: &[f64],
        direction: &[f64],
    ) -> Result<f64, ThermalError> {
        // `project` is minus the slope of the convex function along the step. It decreases from a positive value. Where it is
        // clearly negative, the step is far beyond the minimum on its line. A step that passes this test decreases the
        // function (book chapter "Heat conduction").
        let unknowns = self.elimination.restrict(direction);
        let project = |net: &[f64]| {
            self.elimination.reduce(net).iter().zip(&unknowns).map(|(net, step)| net * step).sum::<f64>()
        };
        let slope = project(net);
        let mut factor = 1.0;
        while project(&self.net(equations, &moved(temperature, factor, direction))?) < -0.5 * slope
            && factor > f64::MIN_POSITIVE
        {
            factor *= 0.5;
        }
        Ok(factor)
    }

    /// Largest change by a full step relative to the temperature, or to that of the surroundings if this is higher, over
    /// all points of radiating surfaces, and largest relative change of a conductivity or heat capacity. Where there is neither, one step solves the equations.
    pub(super) fn relative_change(
        &self,
        case: Case<'_>,
        time: Instant,
        temperature: &[f64],
        direction: &[f64],
    ) -> Result<f64, ThermalError> {
        let mut largest = self.property_change(temperature, direction, case.reference);
        for cavity in self.cavities.values() {
            integrate_facets(self.mesh, cavity.facets(), |point| {
                let scale = (point.interpolate(temperature) + case.reference).abs().max(f64::MIN_POSITIVE);
                largest = largest.max(point.interpolate(direction).abs() / scale);
                Ok(())
            })?;
        }
        for (name, &(surface, _)) in &self.radiators {
            let value = &case.loads.surroundings[name];
            integrate_surface(self.mesh, surface, |point| {
                let at = point.position;
                let surroundings =
                    case.temperature("temperature of the surroundings", name, value, at, time)?;
                let here = point.interpolate(temperature);
                let scale = (here + case.reference).abs().max(surroundings + case.reference);
                largest = largest.max(point.interpolate(direction).abs() / scale);
                Ok(())
            })?;
        }
        Ok(largest)
    }

    /// Response to a `change` of the load at the solution `state` of `loads`, both with absolute temperatures.
    pub(super) fn respond(
        &self,
        loads: &ThermalLoads<'_>,
        state: &[f64],
        change: &ThermalLoads<'_>,
        analysis: &dyn Analysis,
    ) -> Result<TemperatureChange, ThermalError> {
        let case = Case { loads: change, reference: 0.0, is_change: true };
        let (mut load, mut heat) = self.load(case, Instant::Steady)?;
        let (values, owners) = self.prescribed_values(case, Instant::Steady)?;
        for (name, &(surface, emissivity)) in &self.radiators {
            let value = &change.surroundings[name];
            integrate_surface(self.mesh, surface, |point| {
                let at = point.position;
                let quantity = "temperature of the surroundings";
                let surroundings =
                    loads.surroundings[name].temperature_at(quantity, name, at, Instant::Steady)?;
                let change = case.temperature(quantity, name, value, at, Instant::Steady)?;
                point.add_to(&mut load, slope(emissivity, surroundings) * change * point.measure);
                Ok(())
            })?;
        }
        self.add_changed_surroundings(loads, case, &mut load)?;
        self.check_tables(state, 0.0)?;
        let frozen = self.with_conduction(&self.matrix, 1.0, state, 0.0);
        let tangent = self.tangent(&frozen, 1.0, state, 0.0);
        let factorization = analysis.factorize(self.elimination.reduce_matrix(&tangent))?;
        let (response, backward_error) = if self.is_symmetric() {
            let reduced = self.elimination.reduce_load(&tangent, &load, &values);
            let solution = factorization.solve(&reduced)?;
            (self.elimination.expand(&solution.values, &values), solution.backward_error)
        } else {
            let derivative = Derivative {
                system: self,
                symmetric: &tangent,
                weight: 1.0,
                temperature: state,
                reference: 0.0,
                has_gradients: true,
            };
            let prescribed = self.elimination.expand(&vec![0.0; self.elimination.free().len()], &values);
            let held = derivative.apply(&prescribed);
            let reduced = self.elimination.reduce(&load);
            let reduced: Vec<_> = reduced.iter().zip(held).map(|(load, held)| load - held).collect();
            let (solution, backward_error) = derivative.solve(factorization.as_ref(), &reduced)?;
            let response = self.elimination.expand(&solution, &values);
            // With the rest of the derivative as a load, the symmetric matrix gives the heat flows.
            load.iter_mut().zip(derivative.rest(&response)).for_each(|(load, rest)| *load -= rest);
            (response, backward_error)
        };

        for (name, &(surface, emissivity)) in &self.radiators {
            let value = &change.surroundings[name];
            let mut total = 0.0;
            integrate_surface(self.mesh, surface, |point| {
                let at = point.position;
                let quantity = "temperature of the surroundings";
                let surroundings =
                    loads.surroundings[name].temperature_at(quantity, name, at, Instant::Steady)?;
                let received = slope(emissivity, surroundings)
                    * case.temperature(quantity, name, value, at, Instant::Steady)?;
                let emitted = slope(emissivity, point.interpolate(state)) * point.interpolate(&response);
                total += (received - emitted) * point.measure;
                Ok(())
            })?;
            heat.radiation.insert(name.clone(), total);
        }
        self.add_changed_flows(loads, state, case, &response, &mut heat.radiation)?;
        heat.add_reactions(&owners, self, &residual(&tangent, &load, &response));
        self.add_exchange(case, Instant::Steady, &response, &mut heat)?;
        Ok(TemperatureChange { values: response, heat, backward_error })
    }
}

/// Adds `∫ 4 ε σ |T|³ N N dA` with the quadrature rule of the flux. With another one, the iteration would not converge
/// quadratically.
fn add_slope<E: ReferenceElement<2, N>, const N: usize>(
    matrix: &mut SymmetricMatrix,
    mesh: &Mesh,
    surface: &Surface,
    emissivity: f64,
    temperature: &[f64],
    reference: f64,
) {
    let faces: Vec<[usize; N]> = surface.facets().iter().map(|facet| face_array(mesh, facet.face)).collect();
    let local = |face: usize| {
        let x = faces[face].map(|node| mesh.nodes()[node]);
        let values = faces[face].map(|node| temperature[node]);
        let mut local = [[0.0; N]; N];
        for point in TRI_7.points {
            let shape = E::values(point.xi);
            let here: f64 = shape.iter().zip(values).map(|(shape, value)| shape * value).sum();
            let area = super::length(map_surface::<E, N>(&x, point.xi).area_vector) * point.weight;
            let weight = slope(emissivity, here + reference) * area;
            for b in 0..N {
                for a in 0..=b {
                    local[a][b] += weight * shape[a] * shape[b];
                }
            }
        }
        Ok::<_, std::convert::Infallible>(local)
    };
    let Ok(()) = matrix.add(&faces, local);
}

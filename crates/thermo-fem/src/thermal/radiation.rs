//! Steady conduction with radiation to the surroundings, and its response to small changes of the load.
//!
//! The discrete equations `K T = f + ∫ ε σ (T_s⁴ - |T| T³) N dA` are those of the minimum of a convex function, so the solution is
//! unique (book chapter "Heat conduction"). `|T| T³` continues `T⁴` to negative temperatures, which iterates can have.

use std::collections::BTreeMap;

use super::{
    Case, HeatBalance, Instant, STEFAN_BOLTZMANN, SteadyTemperature, System, ThermalError, ThermalLoads,
    face_array, integrate_surface,
};
use crate::assembly::SymmetricMatrix;
use crate::element::quadrature::TRI_7;
use crate::element::{ReferenceElement, Tri3, Tri6, map_surface};
use crate::linsolve::{Analysis, MAX_BACKWARD_ERROR, SolveError};
use crate::mesh::{Elements, Mesh, Surface};

/// Steps of Newton's method before it gives up. Far above the solution, a step reduces the temperature to about 3/4: from
/// 10000 K to 4 K, that takes 27 steps, and a few more reach full precision.
const MAX_ITERATIONS: usize = 60;

/// Relative change after which the next one would be about its square, below the precision of the numbers.
const CONVERGED_CHANGE: f64 = 1e-8;

/// Relative change from which on only rounding can keep the changes from decreasing quickly. Such steps are not checked, because
/// rounding could decide the check.
const QUADRATIC_CHANGE: f64 = 1e-4;

/// Temperatures relative to the reference of `case`, with the load vector and the net heat into every node for the same reference.
struct Iterate<'l> {
    case: Case<'l>,
    load: Vec<f64>,
    temperature: Vec<f64>,
    net: Vec<f64>,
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

/// Derivative of `ε σ |T| T³` in W/(m² K) at an absolute temperature.
fn slope(emissivity: f64, temperature: f64) -> f64 {
    4.0 * emissivity * STEFAN_BOLTZMANN * temperature.abs().powi(3)
}

impl System<'_> {
    /// Adds the radiation into the body to a load vector, and its totals to `flows`.
    fn add_radiation(
        &self,
        case: Case<'_>,
        temperature: &[f64],
        load: &mut [f64],
        flows: &mut BTreeMap<String, f64>,
    ) -> Result<(), ThermalError> {
        for (name, value) in &case.loads.surroundings {
            let (surface, emissivity) = self.radiators[name];
            let mut total = 0.0;
            integrate_surface(self.mesh, surface, |point| {
                let at = point.position;
                let surroundings =
                    case.temperature("temperature of the surroundings", name, value, at, Instant::Steady)?;
                let here = point.interpolate(temperature);
                let flow = flux(emissivity, surroundings, here, case.reference) * point.measure;
                total += flow;
                point.add_to(load, flow);
                Ok(())
            })?;
            *flows.entry(name.clone()).or_default() += total;
        }
        Ok(())
    }

    /// `K + ∫ 4 ε σ |T|³ N N dA` at a temperature relative to `reference`.
    fn tangent(&self, temperature: &[f64], reference: f64) -> SymmetricMatrix {
        let mut matrix = self.matrix.clone();
        for &(surface, emissivity) in self.radiators.values() {
            match self.mesh.elements() {
                Elements::Tet4(_) => {
                    add_slope::<Tri3, 3>(&mut matrix, self.mesh, surface, emissivity, temperature, reference);
                }
                Elements::Tet10(_) => {
                    add_slope::<Tri6, 6>(&mut matrix, self.mesh, surface, emissivity, temperature, reference);
                }
            }
        }
        matrix
    }

    /// Two uniform temperatures from which the iteration can start, relative to the reference. Both are at least the highest one
    /// given, because at the temperature of cold surroundings the tangent can be so small that it cannot be told from a singular one.
    ///
    /// At the first one, all radiating surfaces together emit the heat supplied. It is usually close to the solution. But a small part
    /// that receives the heat beside a large cold one is much hotter. At the second one, the surface that emits least would emit
    /// all heat alone, so no part needs to be hotter to get rid of its heat. From there the iteration takes more steps.
    fn starts(&self, case: Case<'_>, highest: f64, heat: &HeatBalance) -> [f64; 2] {
        let supplied: f64 = heat.sources.values().chain(heat.fluxes.values()).map(|flow| flow.max(0.0)).sum();
        let emitting = self
            .radiators
            .values()
            .map(|&(surface, emissivity)| emissivity * STEFAN_BOLTZMANN * self.mesh.area(surface));
        [emitting.clone().sum::<f64>(), emitting.fold(f64::INFINITY, f64::min)]
            .map(|emitting| (highest.powi(4) + supplied / emitting).sqrt().sqrt() - case.reference)
    }

    /// Solves a load case with radiation by Newton's method.
    pub(super) fn solve_radiating(
        &self,
        loads: &ThermalLoads<'_>,
        analysis: &dyn Analysis,
    ) -> Result<SteadyTemperature, ThermalError> {
        let [low, high] = self.given_temperatures(loads)?;
        let given = Case { loads, reference: low.midpoint(high), is_change: false };
        let (_, heat) = self.load(given, Instant::Steady)?;
        let free = self.elimination.free();
        let [start, high_start] = self.starts(given, high, &heat).map(|start| {
            self.elimination.expand(&vec![start; free.len()], &vec![0.0; self.mesh.nodes().len()])
        });
        let mut iterate = self.centred(given, start)?;
        let mut is_second_attempt = false;

        let project =
            |net: &[f64], direction: &[f64]| free.iter().map(|&i| net[i] * direction[i]).sum::<f64>();
        let zero = vec![0.0; self.mesh.nodes().len()];
        let mut corrections: Vec<f64> = Vec::new();
        let factorization = loop {
            let Iterate { case, load, temperature, net } = &iterate;
            let tangent = self.elimination.reduce_matrix(&self.tangent(temperature, case.reference));
            let factorization = match analysis.factorize(tangent) {
                Err(SolveError::NotPositiveDefinite { .. }) if !is_second_attempt => {
                    is_second_attempt = true;
                    iterate = self.centred(given, high_start.clone())?;
                    corrections.clear();
                    continue;
                }
                result => result?,
            };
            let reduced: Vec<_> = free.iter().map(|&i| net[i]).collect();
            let direction = self.elimination.expand(&factorization.solve(&reduced)?.values, &zero);
            let change = self.relative_change(*case, temperature, &direction)?;

            let moved = |factor: f64| -> Vec<f64> {
                temperature.iter().zip(&direction).map(|(value, step)| value + factor * step).collect()
            };
            let mut factor = 1.0;
            let is_rounding = self.is_rounding(load, temperature, net);
            if change > QUADRATIC_CHANGE && !is_rounding {
                // `project` is minus the slope of the convex function along the step. It decreases from a positive value. Where it is
                // clearly negative, the step is far beyond the minimum on its line. A step that passes this test decreases the
                // function (book chapter "Heat conduction").
                let slope = project(net, &direction);
                while project(&self.net_heat(*case, load, &moved(factor))?, &direction) < -0.5 * slope
                    && factor > f64::MIN_POSITIVE
                {
                    factor *= 0.5;
                }
            }
            let next = moved(factor);
            let correction =
                direction.iter().fold(0.0, |largest: f64, step| largest.max((factor * step).abs()));
            iterate = self.centred(*case, next)?;
            let stagnates = corrections.last().is_some_and(|&last| correction >= 0.5 * last);
            corrections.push(correction);
            if change <= CONVERGED_CHANGE || (change <= QUADRATIC_CHANGE || is_rounding) && stagnates {
                break factorization;
            }
            if corrections.len() == MAX_ITERATIONS {
                return Err(ThermalError::NoConvergence { iterations: MAX_ITERATIONS, correction });
            }
        };

        // The last step was relative to the iterate before it. If this was far away, rounding errors remain that one more correction
        // removes. The last tangent is accurate enough for it.
        let Iterate { case, load, mut temperature, net } = iterate;
        let correction = factorization.solve(&free.iter().map(|&i| net[i]).collect::<Vec<_>>())?;
        free.iter().zip(&correction.values).for_each(|(&node, change)| temperature[node] += change);

        let (_, mut heat) = self.load(case, Instant::Steady)?;
        let (_, owners) = self.prescribed_values(case, Instant::Steady)?;
        let net = self.net_heat(case, &load, &temperature)?;
        let given_load = load.clone();
        let mut total = load;
        self.add_radiation(case, &temperature, &mut total, &mut heat.radiation)?;
        heat.add_prescribed(&owners, &self.elimination.reactions(&self.matrix, &total, &temperature));
        self.add_exchange(case, Instant::Steady, &temperature, &mut heat)?;
        temperature.iter_mut().for_each(|value| *value += case.reference);
        self.check_result(&temperature, &heat)?;
        let largest = |values: &[f64]| free.iter().fold(0.0, |max: f64, &node| max.max(values[node].abs()));
        let backward_error = match largest(&net) {
            0.0 => 0.0,
            missing => {
                missing / (factorization.matrix().norm() * largest(&temperature) + largest(&given_load))
            }
        };
        if backward_error > MAX_BACKWARD_ERROR {
            return Err(SolveError::Inaccurate { backward_error }.into());
        }
        Ok(SteadyTemperature { values: temperature, heat, backward_error, corrections })
    }

    /// Whether the net heat into the nodes is no more than rounding errors can cause: a sum of `n` products has an error of up to about `n ε` times the
    /// sum of their absolute values. Then the size of a step says nothing about the distance from the solution.
    fn is_rounding(&self, load: &[f64], temperature: &[f64], net: &[f64]) -> bool {
        self.elimination.free().iter().all(|&node| {
            let (count, size) =
                self.matrix.row(node).fold((1.0, load[node].abs()), |(count, size), (column, value)| {
                    (count + 1.0, size + (value * temperature[column]).abs())
                });
            net[node].abs() <= count * f64::EPSILON * size
        })
    }

    /// The same temperatures relative to their own middle, with everything that follows from this reference.
    ///
    /// The solution can be far from the given temperatures, for example between a heat source and cold surroundings. Rounding errors of `K T`
    /// follow the distance from the reference. Where only weak radiation fixes the temperature of a part, they could be larger
    /// than the steps of the iteration and keep it from ending.
    fn centred<'l>(&self, mut case: Case<'l>, temperature: Vec<f64>) -> Result<Iterate<'l>, ThermalError> {
        let free = self.elimination.free();
        let (low, high) = free.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &node| {
            (low.min(temperature[node]), high.max(temperature[node]))
        });
        let shift = if low <= high { low.midpoint(high) } else { 0.0 };
        case.reference += shift;
        let (load, _) = self.load(case, Instant::Steady)?;
        let (values, _) = self.prescribed_values(case, Instant::Steady)?;
        let shifted: Vec<_> = free.iter().map(|&node| temperature[node] - shift).collect();
        let temperature = self.elimination.expand(&shifted, &values);
        let net = self.net_heat(case, &load, &temperature)?;
        Ok(Iterate { case, load, temperature, net })
    }

    /// Net heat in W into the body at every node, which is zero at the free ones for the solution. `load` is that of
    /// [`load`](Self::load) for the same case.
    fn net_heat(&self, case: Case<'_>, load: &[f64], temperature: &[f64]) -> Result<Vec<f64>, ThermalError> {
        let mut net = load.to_vec();
        self.add_radiation(case, temperature, &mut net, &mut BTreeMap::new())?;
        let conducted = self.matrix.multiply(temperature);
        net.iter_mut().zip(conducted).for_each(|(net, conducted)| *net -= conducted);
        Ok(net)
    }

    /// Largest change by a full step relative to the temperature, or to that of the surroundings if this is higher, over
    /// all points of radiating surfaces. Without radiation there, one step solves the equations.
    fn relative_change(
        &self,
        case: Case<'_>,
        temperature: &[f64],
        direction: &[f64],
    ) -> Result<f64, ThermalError> {
        let mut largest = 0.0_f64;
        for (name, value) in &case.loads.surroundings {
            integrate_surface(self.mesh, self.radiators[name].0, |point| {
                let at = point.position;
                let surroundings =
                    case.temperature("temperature of the surroundings", name, value, at, Instant::Steady)?;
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
    ) -> Result<SteadyTemperature, ThermalError> {
        let case = Case { loads: change, reference: 0.0, is_change: true };
        let (mut load, mut heat) = self.load(case, Instant::Steady)?;
        let (values, owners) = self.prescribed_values(case, Instant::Steady)?;
        for (name, value) in &change.surroundings {
            let (surface, emissivity) = self.radiators[name];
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
        let tangent = self.tangent(state, 0.0);
        let reduced = self.elimination.reduce_load(&tangent, &load, &values);
        let factorization = analysis.factorize(self.elimination.reduce_matrix(&tangent))?;
        let solution = factorization.solve(&reduced)?;
        let response = self.elimination.expand(&solution.values, &values);

        for (name, value) in &change.surroundings {
            let (surface, emissivity) = self.radiators[name];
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
        heat.add_prescribed(&owners, &self.elimination.reactions(&tangent, &load, &response));
        self.add_exchange(case, Instant::Steady, &response, &mut heat)?;
        let backward_error = solution.backward_error;
        Ok(SteadyTemperature { values: response, heat, backward_error, corrections: Vec::new() })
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

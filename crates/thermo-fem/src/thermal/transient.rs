//! Transient heat conduction `C dT/dt + K T = f` (book chapter "Time integration").

use std::collections::BTreeMap;
use std::f64::consts::SQRT_2;

use super::{
    Case, ConductionModel, HeatBalance, Instant, System, ThermalError, ThermalLoads, Value, add_capacity,
    find_region,
};
use crate::assembly::SymmetricMatrix;
use crate::element::quadrature::{TET_4, TET_14};
use crate::element::{Tet4, Tet10};
use crate::linsolve::{Analysis, Factorization, LinearSolver};
use crate::mesh::{Elements, Mesh, Region};

/// Method of time integration. Both damp the fastest modes and need one matrix per step size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TimeMethod {
    /// Trapezoidal rule followed by a second-order backward difference: second order.
    #[default]
    TrBdf2,
    /// First order, the most robust choice.
    BackwardEuler,
}

/// Part of the time axis with equal steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    /// End in s. The interval starts at the end of the previous one, the first at time 0.
    pub end: f64,
    /// Number of equal steps.
    pub steps: usize,
}

/// Conduction problem with heat capacity, ready for any number of load cases.
pub struct TransientConduction<'a> {
    system: System<'a>,
    /// Matrix `C` of all nodes.
    capacity: SymmetricMatrix,
    /// Sums of its rows: the heat in J that raises the temperature of a node by 1 K.
    nodal_capacity: Vec<f64>,
    analysis: Box<dyn Analysis>,
}

/// Temperature at one point in time.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientTemperature {
    /// Time in s.
    pub time: f64,
    /// Temperature in K at every node of the mesh.
    pub values: Vec<f64>,
    /// Heat in J that entered the body since time 0, negative where it left. The sum is the heat stored. A jump
    /// of a prescribed temperature brings its heat at once, also at time 0.
    pub heat: HeatBalance,
    /// Increase of the heat stored in the body since time 0 in J, computed from the temperatures alone. Its difference
    /// from the sum of [`heat`](Self::heat) shows how much rounding has changed the solution. It is `∫ ρ c (T - T_initial) dV`, where
    /// `T_initial` is the field before prescribed temperatures took effect.
    pub stored: f64,
}

/// Diagonally implicit Runge–Kutta method for `C dT/dt = r`, `r = f - K T`. The last stage is the end of the step.
struct Method {
    /// Weight of the residual of a stage in its own equation, the same for all stages.
    diagonal: f64,
    /// For each stage, its time as a fraction of the step, and the weights of the residuals at the start of the step
    /// and at the stages before.
    stages: &'static [(f64, &'static [f64])],
}

const BACKWARD_EULER: Method = Method { diagonal: 1.0, stages: &[(1.0, &[0.0])] };

/// Fraction of the step taken by the trapezoidal stage. This value gives both stages the same matrix.
const GAMMA: f64 = 2.0 - SQRT_2;
const TR_BDF2: Method = Method {
    diagonal: GAMMA / 2.0,
    stages: &[(GAMMA, &[GAMMA / 2.0]), (1.0, &[SQRT_2 / 4.0, SQRT_2 / 4.0])],
};

/// Distance in s from a jump at `time` at which functions of time are read: far below any change of a load that the step
/// resolves, but at least some digits above the rounding of the time.
fn jump_distance(time: f64, step: f64) -> f64 {
    (1e-6 * step).max(8.0 * (time.next_up() - time))
}

/// `r = f - K T` at one instant, with the heat flows in W except those at prescribed temperatures.
struct Flows {
    residual: Vec<f64>,
    heat: HeatBalance,
}

/// Matrix `C + diagonal * step * K` of the free unknowns, factorized, and the same for all nodes.
struct StepMatrix {
    step: f64,
    matrix: SymmetricMatrix,
    factorization: Box<dyn Factorization>,
}

/// Interval lengths carry rounding errors. A difference this small shifts the time by far less than the error of any
/// time integration.
fn is_same_step(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * b
}

impl<'a> TransientConduction<'a> {
    /// Checks the model and assembles its matrices. `capacities` holds the heat capacity per volume `ρ c` in
    /// J/(m³ K) of every region.
    ///
    /// Unlike a steady problem, a part may have neither a prescribed temperature nor convection.
    pub fn new(
        mesh: &'a Mesh,
        model: &ConductionModel,
        capacities: &BTreeMap<String, f64>,
        solver: &dyn LinearSolver,
    ) -> Result<Self, ThermalError> {
        for name in capacities.keys() {
            find_region(mesh, name)?;
        }
        let by_region = |region: &Region| match capacities.get(region.name()) {
            Some(&capacity) if capacity > 0.0 && capacity.is_finite() => Ok(capacity),
            _ => Err(ThermalError::Capacity(region.name().into())),
        };
        let by_region = mesh.regions().iter().map(by_region).collect::<Result<Vec<_>, _>>()?;
        let system = System::new(mesh, model)?;
        let mut capacity = system.matrix.zeroed();
        // Products of shape functions have degree 2 and 4 in straight elements.
        match mesh.elements() {
            Elements::Tet4(all) => add_capacity::<Tet4, 4>(&mut capacity, mesh, all, &TET_4, &by_region),
            Elements::Tet10(all) => add_capacity::<Tet10, 10>(&mut capacity, mesh, all, &TET_14, &by_region),
        }
        let nodal_capacity = capacity.multiply(&vec![1.0; mesh.nodes().len()]);
        let analysis = system.analyse(&system.elimination.reduce_matrix(&capacity), solver)?;
        Ok(Self { system, capacity, nodal_capacity, analysis })
    }

    /// Integrates one load case from the temperature `initial` in K, and calls `output` at time 0 and at the end
    /// of every step. A value of `initial` that depends on time is taken at time 0.
    ///
    /// Loads may jump only at the ends of intervals. There, a step uses the values that its own interval gives.
    /// Prescribed temperatures take effect at once, also at time 0, where they replace
    /// `initial`. Other nodes do not jump. The output at the end of an interval shows the state before a jump there.
    ///
    /// Each call factorizes once for each step size; sizes that differ only by rounding count as the same.
    ///
    /// # Errors
    /// Names, intervals and tables are checked before the first output, values when they are needed.
    pub fn solve(
        &self,
        initial: Value<'_>,
        loads: &ThermalLoads<'_>,
        intervals: &[Interval],
        method: TimeMethod,
        mut output: impl FnMut(&TransientTemperature),
    ) -> Result<(), ThermalError> {
        let method = match method {
            TimeMethod::TrBdf2 => TR_BDF2,
            TimeMethod::BackwardEuler => BACKWARD_EULER,
        };
        self.system.check_names(loads)?;
        let mut start = 0.0;
        for (index, interval) in intervals.iter().enumerate() {
            if !(interval.end > start && interval.end.is_finite() && interval.steps > 0) {
                return Err(ThermalError::Interval(index));
            }
            start = interval.end;
        }
        check_table("initial temperature", "all nodes", &initial)?;
        check_tables(loads, intervals)?;

        let step_sizes: Vec<f64> = std::iter::once(0.0)
            .chain(intervals.iter().map(|interval| interval.end))
            .zip(intervals)
            .map(|(start, interval)| (interval.end - start) / interval.steps as f64)
            .collect();

        let nodes = self.system.mesh.nodes().iter();
        let initial = nodes
            .map(|&at| initial.temperature_at("initial temperature", "all nodes", at, Instant::At(0.0)))
            .collect::<Result<Vec<_>, _>>()?;
        // The equations are linear, so any temperature can count as zero. With one close to the solution, rounding errors
        // of `K T` stay small; with absolute zero they heat bodies of thin layers noticeably in long steps. An insulated
        // body ends at the mean weighted with the heat capacity.
        let weighted: f64 = initial.iter().zip(&self.nodal_capacity).map(|(value, c)| value * c).sum();
        let reference = weighted / self.nodal_capacity.iter().sum::<f64>();
        let initial: Vec<f64> = initial.iter().map(|value| value - reference).collect();
        let case = Case { loads, reference };
        let mut output = |state: &TransientTemperature| {
            let values = state.values.iter().map(|value| value + reference).collect();
            output(&TransientTemperature { values, heat: state.heat.clone(), ..*state });
        };

        let mut state = TransientTemperature {
            time: 0.0,
            values: initial.clone(),
            heat: self.system.no_heat(loads),
            stored: 0.0,
        };
        // Without intervals, any step size shows the state after a jump at time 0.
        let first_step = step_sizes.first().copied().unwrap_or(1.0);
        let mut flows = self.begin_interval(&mut state, case, first_step)?;
        state.stored = self.stored(&state.values, &initial);
        output(&state);

        let mut matrices: Vec<StepMatrix> = Vec::new();
        for (index, interval) in intervals.iter().enumerate() {
            if index > 0 {
                flows = self.begin_interval(&mut state, case, step_sizes[index])?;
            }
            // A factorization can take most of the memory, so keep only those still needed.
            matrices.retain(|matrix| step_sizes[index..].iter().any(|&step| is_same_step(step, matrix.step)));
            let step = step_sizes[index];
            let known = matrices.iter().position(|matrix| is_same_step(step, matrix.step));
            let known = match known {
                Some(known) => known,
                None => {
                    matrices.push(self.step_matrix(step, &method)?);
                    matrices.len() - 1
                }
            };
            let start = state.time;
            for number in 1..=interval.steps {
                let fraction = number as f64 / interval.steps as f64;
                let (time, end) = if number == interval.steps {
                    let time = interval.end;
                    (time, Instant::Before { time, distance: jump_distance(time, step) })
                } else {
                    let time = start + (interval.end - start) * fraction;
                    (time, Instant::At(time))
                };
                flows = self.advance(&mut state, flows, case, end, &method, &matrices[known])?;
                state.time = time;
                state.stored = self.stored(&state.values, &initial);
                output(&state);
            }
        }
        Ok(())
    }

    /// Lets prescribed temperatures jump and returns the flows just after that. `step` is the size of the next step.
    fn begin_interval(
        &self,
        state: &mut TransientTemperature,
        case: Case<'_>,
        step: f64,
    ) -> Result<Flows, ThermalError> {
        let time = Instant::After { time: state.time, distance: jump_distance(state.time, step) };
        let (values, owners) = self.system.prescribed_values(case, time)?;
        let mut heat = vec![0.0; values.len()];
        for node in (0..values.len()).filter(|&node| owners[node].is_some()) {
            heat[node] = self.nodal_capacity[node] * (values[node] - state.values[node]);
            state.values[node] = values[node];
        }
        state.heat.add_prescribed(&owners, &heat);
        let (load, heat) = self.system.load(case, time)?;
        self.flows(case, time, &state.values, &load, heat)
    }

    fn flows(
        &self,
        case: Case<'_>,
        time: Instant,
        temperature: &[f64],
        load: &[f64],
        mut heat: HeatBalance,
    ) -> Result<Flows, ThermalError> {
        self.system.add_convection(case, time, temperature, &mut heat)?;
        let conducted = self.system.matrix.multiply(temperature);
        Ok(Flows { residual: load.iter().zip(conducted).map(|(f, k)| f - k).collect(), heat })
    }

    fn step_matrix(&self, step: f64, method: &Method) -> Result<StepMatrix, ThermalError> {
        let matrix = self.capacity.plus_scaled(method.diagonal * step, &self.system.matrix);
        let factorization = self.analysis.factorize(self.system.elimination.reduce_matrix(&matrix))?;
        Ok(StepMatrix { step, matrix, factorization })
    }

    /// Takes one step to the time `end` and leaves it to the caller to set the time. `flows` are those at its start, and those at its end are returned.
    fn advance(
        &self,
        state: &mut TransientTemperature,
        flows: Flows,
        case: Case<'_>,
        end: Instant,
        method: &Method,
        StepMatrix { step, matrix, factorization }: &StepMatrix,
    ) -> Result<Flows, ThermalError> {
        let elimination = &self.system.elimination;
        let before = self.capacity.multiply(&state.values);
        // Sum of `C T_n` and the residuals of earlier stages with these weights.
        let combine = |weights: &[f64], stages: &[Flows]| {
            let mut sum = before.clone();
            for (weight, stage) in weights.iter().zip(stages) {
                sum.iter_mut().zip(&stage.residual).for_each(|(sum, r)| *sum += step * weight * r);
            }
            sum
        };
        let mut stages = vec![flows];
        let mut temperature = Vec::new();
        let mut owners = Vec::new();
        for &(fraction, weights) in method.stages {
            let time = if fraction < 1.0 { Instant::At(state.time + fraction * step) } else { end };
            let (load, heat) = self.system.load(case, time)?;
            let mut right = combine(weights, &stages);
            right.iter_mut().zip(&load).for_each(|(sum, f)| *sum += step * method.diagonal * f);
            let values;
            (values, owners) = self.system.prescribed_values(case, time)?;
            let solution = factorization.solve(&elimination.reduce_load(matrix, &right, &values))?;
            temperature = elimination.expand(&solution.values, &values);
            stages.push(self.flows(case, time, &temperature, &load, heat)?);
        }

        // Heat over the step, with the weights of the last stage. What the balance `C ΔT = ∫ r dt` lacks at a node
        // with a prescribed temperature is the heat supplied there.
        let last = method.stages.last().map_or(&[][..], |stage| stage.1);
        let weights: Vec<f64> = last.iter().copied().chain([method.diagonal]).collect();
        let explained = combine(&weights, &stages);
        let after = self.capacity.multiply(&temperature);
        let supplied: Vec<f64> = after.iter().zip(explained).map(|(after, sum)| after - sum).collect();
        state.heat.add_prescribed(&owners, &supplied);
        for (weight, stage) in weights.iter().zip(&stages) {
            state.heat.add_scaled(step * weight, &stage.heat);
        }
        state.values = temperature;
        Ok(stages.swap_remove(stages.len() - 1))
    }

    fn stored(&self, temperature: &[f64], initial: &[f64]) -> f64 {
        let change = temperature.iter().zip(initial).map(|(now, before)| now - before);
        self.nodal_capacity.iter().zip(change).map(|(capacity, change)| capacity * change).sum()
    }
}

/// Checks that a value given as a table is complete.
fn check_table(quantity: &'static str, name: &str, value: &Value<'_>) -> Result<(), ThermalError> {
    let Value::Table(pairs) = value else { return Ok(()) };
    let is_finite = pairs.iter().all(|(time, value)| time.is_finite() && value.is_finite());
    // Of three pairs with the same time, the second one would have no meaning.
    let ascends = pairs.is_sorted_by(|a, b| a.0 <= b.0) && pairs.windows(3).all(|w| w[0].0 < w[2].0);
    if !pairs.is_empty() && is_finite && ascends {
        Ok(())
    } else {
        Err(ThermalError::Table { quantity, name: name.into() })
    }
}

/// Checks that tables are complete and jump only at the ends of intervals.
fn check_tables(loads: &ThermalLoads<'_>, intervals: &[Interval]) -> Result<(), ThermalError> {
    let quantities = [
        ("temperature", &loads.temperatures),
        ("ambient temperature", &loads.ambient),
        ("heat flux", &loads.fluxes),
        ("heat source", &loads.sources),
    ];
    let last = intervals.last().map_or(0.0, |interval| interval.end);
    for (quantity, values) in quantities {
        for (name, value) in values {
            check_table(quantity, name, value)?;
            let Value::Table(pairs) = value else { continue };
            let is_jump = |pair: &&[(f64, f64)]| pair[0].0 == pair[1].0 && pair[0].1 != pair[1].1;
            let is_inside = |time: f64| {
                time > 0.0 && time < last && intervals.iter().all(|interval| interval.end != time)
            };
            if let Some(jump) = pairs.windows(2).filter(is_jump).find(|pair| is_inside(pair[0].0)) {
                return Err(ThermalError::Jump { quantity, name: name.clone(), time: jump[0].0 });
            }
        }
    }
    Ok(())
}

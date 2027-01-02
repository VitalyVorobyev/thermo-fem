//! Transient heat conduction `C dT/dt + K T = f` (book chapter "Time integration").
//!
//! Where the heat capacity depends on the temperature, the enthalpy takes the place of `C T`: every stage stores the heat `∫ N ΔH dV` since the start of the step.

use std::collections::BTreeMap;
use std::f64::consts::SQRT_2;

use super::radiation::Equations;
use super::{
    Before, Case, ConductionModel, Derivative, HeatBalance, Instant, System, ThermalError, ThermalLoads,
    Value, add_capacity, integrate_surface, is_same_time, time_resolution,
};
use crate::assembly::SymmetricMatrix;
use crate::constraint::Elimination;
use crate::element::quadrature::{TET_4, TET_14};
use crate::element::{Tet4, Tet10};
use crate::enclosure::ViewFactors;
use crate::linsolve::{Analysis, Factorization, LinearSolver};
use crate::material::HeatCapacity;
use crate::mesh::{Elements, Mesh};

/// Method of time integration. Both damp the fastest modes and need one matrix per step size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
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

/// Effort of an integration with automatic steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct StepStatistics {
    /// Steps of the result.
    pub accepted: usize,
    /// Steps that were repeated with a smaller size because their error was too large.
    pub rejected: usize,
    /// Factorizations of a matrix.
    pub factorizations: usize,
}

/// Conduction problem with heat capacity, ready for any number of load cases.
pub struct TransientConduction<'a> {
    system: System<'a>,
    /// Matrix `C` of all nodes, without regions whose heat capacity depends on the temperature.
    capacity: SymmetricMatrix,
    /// Sums of its rows: the heat in J that raises the temperature of a node by 1 K.
    nodal_capacity: Vec<f64>,
    /// Heat flow in W out of each node by convection for each kelvin above the ambient temperature.
    nodal_convection: Vec<f64>,
    analysis: Box<dyn Analysis>,
}

/// Temperature at one point in time.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TransientTemperature {
    /// Time in s.
    pub time: f64,
    /// Temperature in K at every node of the mesh.
    pub values: Vec<f64>,
    /// Heat in J that entered the body since time 0, negative where it left. The sum is the heat stored. A jump
    /// of a prescribed temperature brings its heat at once, also at time 0.
    pub heat: HeatBalance,
    /// Increase of the heat stored in the body since time 0 in J, computed from the temperatures alone. Its difference
    /// from the sum of [`heat`](Self::heat) shows how much rounding has changed the solution. It is `∫ ∫ ρ c dT dV` from `T_initial`, where
    /// this is the field before prescribed temperatures took effect.
    pub stored: f64,
}

/// Diagonally implicit Runge–Kutta method for `C dT/dt = r`, `r = f - K T`. The last stage is the end of the step.
struct Method {
    /// Weight of the residual of a stage in its own equation, the same for all stages.
    diagonal: f64,
    /// For each stage, its time as a fraction of the step, and the weights of the residuals at the start of the step
    /// and at the stages before.
    stages: &'static [(f64, &'static [f64])],
    /// Weights of the same residuals and of the last stage in the difference from a method of the next higher order. None
    /// if there is no such method with these stages.
    error: Option<&'static [f64]>,
}

const BACKWARD_EULER: Method = Method { diagonal: 1.0, stages: &[(1.0, &[0.0])], error: None };

/// Fraction of the step taken by the trapezoidal stage. This value gives both stages the same matrix.
const GAMMA: f64 = 2.0 - SQRT_2;
const TR_BDF2: Method = Method {
    diagonal: GAMMA / 2.0,
    stages: &[(GAMMA, &[GAMMA / 2.0]), (1.0, &[SQRT_2 / 4.0, SQRT_2 / 4.0])],
    error: Some(&[(SQRT_2 - 1.0) / 3.0, -1.0 / 3.0, GAMMA / 3.0]),
};

/// Number of times that an interval can be halved so that a step to `time` still contains enough different times to read
/// functions close to its end. The limit of 60 lets the number of steps fit into an integer.
fn finest_level(length: f64, time: f64) -> u32 {
    (length / (32.0 * time_resolution(time))).log2().floor().clamp(0.0, 60.0) as u32
}

/// Distance in s from a jump at `time` at which functions of time are read: far below any change of a load that the step
/// resolves, but at least some digits above the rounding of the time.
fn jump_distance(time: f64, step: f64) -> f64 {
    (1e-6 * step).max(8.0 * time_resolution(time))
}

/// Temperature in K at which a transient starts. A [`Value`] converts into it, and so do the temperatures of an earlier result.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum InitialTemperature<'a> {
    /// The same everywhere or a function of the position. One that depends on time is taken at time 0.
    Value(Value<'a>),
    /// By node of the mesh that is solved, such as the values of a [`SteadyTemperature`](super::SteadyTemperature) or a [`TransientTemperature`]. Only this can describe a jump at a joint,
    /// where two nodes have the same position.
    Nodal(&'a [f64]),
}

impl<'a> From<Value<'a>> for InitialTemperature<'a> {
    fn from(value: Value<'a>) -> Self {
        Self::Value(value)
    }
}

impl<'a> From<&'a [f64]> for InitialTemperature<'a> {
    fn from(values: &'a [f64]) -> Self {
        Self::Nodal(values)
    }
}

impl<'a> From<&'a Vec<f64>> for InitialTemperature<'a> {
    fn from(values: &'a Vec<f64>) -> Self {
        Self::Nodal(values)
    }
}

/// Temperatures at time 0 relative to `reference`, before prescribed ones jump.
struct Start {
    values: Vec<f64>,
    reference: f64,
}

/// `r = f - K T`, plus radiation, at one instant, with the heat flows in W except those at prescribed temperatures.
#[derive(Clone)]
struct Flows {
    residual: Vec<f64>,
    heat: HeatBalance,
}

/// Matrix `C + diagonal * step * K` of all nodes, and the factorization for the free ones once it is needed. If the equations are not linear, the
/// matrix lacks what depends on the temperature, and the factorization contains it for the temperature of some stage before.
struct StepMatrix {
    step: f64,
    matrix: SymmetricMatrix,
    factorization: Option<Box<dyn Factorization>>,
    /// Number of factorizations so far.
    factorizations: usize,
}

impl StepMatrix {
    fn factorized(
        &mut self,
        elimination: &Elimination,
        analysis: &dyn Analysis,
    ) -> Result<&dyn Factorization, ThermalError> {
        let factorization = match self.factorization.take() {
            Some(known) => known,
            None => {
                self.factorizations += 1;
                analysis.factorize(elimination.reduce_matrix(&self.matrix))?
            }
        };
        Ok(&**self.factorization.insert(factorization))
    }
}

/// A step that was calculated but not yet accepted.
struct Attempt<'n> {
    /// Flows at the start of the step and at each stage.
    stages: Vec<Flows>,
    /// Temperature at the end, relative to the reference of `case`.
    values: Vec<f64>,
    /// The load case. If the equations are not linear, the reference follows the temperature.
    case: Case<'n>,
    /// Names that prescribe the temperatures of the nodes.
    owners: Vec<Option<&'n str>>,
    /// Whether the properties are known at the temperatures of all stages.
    is_inside: Result<(), ThermalError>,
}

/// Interval lengths carry rounding errors. A difference this small shifts the time by far less than the error of any
/// time integration.
fn is_same_step(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * b
}

impl std::fmt::Debug for TransientConduction<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TransientConduction").field("solver", &self.solver_name()).finish_non_exhaustive()
    }
}

impl<'a> TransientConduction<'a> {
    /// Checks the model and assembles its matrices. `capacities` holds the heat capacity of every region.
    ///
    /// Unlike in a steady problem, nothing has to hold the temperature of a part.
    ///
    /// # Errors
    /// If a name is not in the mesh, a region has no conductivity or heat capacity, or a value is not valid.
    pub fn new(
        mesh: &'a Mesh,
        model: &ConductionModel,
        capacities: &BTreeMap<String, HeatCapacity>,
        solver: &dyn LinearSolver,
    ) -> Result<Self, ThermalError> {
        let system = System::new(mesh, model, Some(capacities))?;
        let by_region = system.variable.constant_capacities();
        let mut capacity = system.matrix.zeroed();
        // Products of shape functions have degree 2 and 4 in straight elements.
        match mesh.elements() {
            Elements::Tet4(all) => add_capacity::<Tet4, 4>(&mut capacity, mesh, all, &TET_4, &by_region),
            Elements::Tet10(all) => add_capacity::<Tet10, 10>(&mut capacity, mesh, all, &TET_14, &by_region),
        }
        let nodal_capacity = capacity.multiply(&vec![1.0; mesh.nodes().len()]);
        // The pattern matters, but a solver may also look at the values, so that none should be missing.
        let complete = system.with_capacity(&capacity, &vec![0.0; mesh.nodes().len()], 0.0);
        let analysis = system.analyse(&system.elimination.reduce_matrix(&complete), solver)?;
        let mut nodal_convection = vec![0.0; mesh.nodes().len()];
        for &(surface, film) in system.films.values() {
            integrate_surface(mesh, surface, |point| {
                point.add_to(&mut nodal_convection, film * point.measure);
                Ok(())
            })?;
        }
        Ok(Self { system, capacity, nodal_capacity, nodal_convection, analysis })
    }

    /// [Name](Analysis::name) of the linear solver, which may have been chosen for this problem.
    pub fn solver_name(&self) -> &'static str {
        self.analysis.name()
    }

    /// Names and view factors of the enclosures.
    pub fn view_factors(&self) -> impl Iterator<Item = (&str, &ViewFactors)> {
        self.system.view_factors()
    }

    /// Integrates one load case from the temperature `initial` in K, and calls `output` at time 0 and at the end
    /// of every step. To continue an earlier result or to start from a steady one, give its values by node. Times of loads count from this start.
    ///
    /// Loads may jump only at the ends of intervals. There, a step uses the values that its own interval gives.
    /// Prescribed temperatures take effect at once, also at time 0, where they replace
    /// `initial`. Other nodes do not jump, except near a [tie](crate::mesh::Tie) without conductance: where temperatures differ across it, they even out at once without a loss of heat. The output at the end of an interval shows the state before a jump there.
    ///
    /// Each call factorizes once for each step size; sizes that differ only by rounding count as the same. With radiation, a factorization is also
    /// replaced when the temperature has changed too much for it. The same holds for conductivities and heat capacities that depend on the temperature.
    ///
    /// # Errors
    /// Names, intervals and tables are checked before the first output, values when they are needed.
    pub fn solve<'i>(
        &self,
        initial: impl Into<InitialTemperature<'i>>,
        loads: &ThermalLoads<'_>,
        intervals: &[Interval],
        method: TimeMethod,
        mut output: impl FnMut(&TransientTemperature),
    ) -> Result<(), ThermalError> {
        self.try_solve(initial, loads, intervals, method, |state| {
            output(state);
            Ok(())
        })
    }

    /// Like [`solve`](Self::solve), but ends as soon as `output` returns an error, for example because a result cannot be stored.
    ///
    /// # Errors
    /// Those of `solve` and that of `output`.
    pub fn try_solve<'i, E: From<ThermalError>>(
        &self,
        initial: impl Into<InitialTemperature<'i>>,
        loads: &ThermalLoads<'_>,
        intervals: &[Interval],
        method: TimeMethod,
        mut output: impl FnMut(&TransientTemperature) -> Result<(), E>,
    ) -> Result<(), E> {
        let method = match method {
            TimeMethod::TrBdf2 => TR_BDF2,
            TimeMethod::BackwardEuler => BACKWARD_EULER,
        };
        for (index, interval) in intervals.iter().enumerate() {
            if interval.steps == 0 {
                return Err(ThermalError::Interval(index).into());
            }
        }
        let ends: Vec<f64> = intervals.iter().map(|interval| interval.end).collect();
        let step_sizes: Vec<f64> = std::iter::once(0.0)
            .chain(ends.iter().copied())
            .zip(intervals)
            .map(|(start, interval)| (interval.end - start) / interval.steps as f64)
            .collect();
        let tables = loads.tables_with_ends(&ends);
        let given = loads;
        let loads = &given.with_tables(&tables);
        let (mut case, initial, mut state) = self.start(initial.into(), given, loads, &ends)?;
        let mut output =
            |state: &TransientTemperature, case: Case<'_>| output(&absolute(state, case.reference));

        // Without intervals, any step size shows the state after a jump at time 0.
        let first_step = step_sizes.first().copied().unwrap_or(1.0);
        let mut flows = self.begin_interval(&mut state, case, jump_distance(0.0, first_step))?;
        state.stored = self.stored(&state.values, case, &initial);
        output(&state, case)?;

        let mut matrices: Vec<StepMatrix> = Vec::new();
        for (index, interval) in intervals.iter().enumerate() {
            if index > 0 {
                flows = {
                    let distance = jump_distance(state.time, step_sizes[index]);
                    self.begin_interval(&mut state, case, distance)?
                };
            }
            // A factorization can take most of the memory, so keep only those still needed.
            matrices.retain(|matrix| step_sizes[index..].iter().any(|&step| is_same_step(step, matrix.step)));
            let step = step_sizes[index];
            let known = matrices.iter().position(|matrix| is_same_step(step, matrix.step));
            let known = match known {
                Some(known) => known,
                None => {
                    matrices.push(self.step_matrix(step, &method));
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
                let mut attempt = self.attempt(&state, &flows, case, end, &method, &mut matrices[known])?;
                let is_inside = std::mem::replace(&mut attempt.is_inside, Ok(()));
                flows = self.accept(&mut state, &mut case, attempt, time, step, &method);
                self.system.check_result(&state.values, case.reference, &state.heat)?;
                is_inside?;
                state.stored = self.stored(&state.values, case, &initial);
                output(&state, case)?;
            }
        }
        Ok(())
    }

    /// Integrates one load case like [`solve`](Self::solve) with TR-BDF2, and chooses the steps itself.
    ///
    /// `ends` are the ends of intervals in s, ascending; the first one starts at time 0. Every end is met exactly, so they
    /// serve as output times, and loads may jump there. `output` is called at time 0 and after every accepted step.
    ///
    /// `tolerance` in K limits the estimated error that one step adds to the temperature of any node. The errors of
    /// many steps can add up to more than this. To judge the result, repeat the calculation with a smaller tolerance.
    /// Within a peak of the heat capacity, the error that remains after the peak counts.
    ///
    /// Each step is the length of its interval divided by a power of two, and starts at a multiple of itself, so that few
    /// different matrices occur. No step contains more than one time of a table, apart from its ends.
    ///
    /// A function of time is known only where it is read, which can be at three times of an interval. If it changes only for a
    /// while, give the start and the end of this change as `ends`, or use a table; otherwise it can remain unnoticed, also
    /// with a smaller tolerance. More `ends` limit the size of steps.
    ///
    /// Functions that jump at an end must do so within rounding, or if steps are longer than that, within 1e-12 of the length
    /// of the next interval. [`ThermalLoads::interval_ends`] finds the jumps of tables.
    /// A flux, source or ambient temperature given as a function may also jump inside an interval; small steps resolve this.
    /// A prescribed temperature must not.
    ///
    /// # Errors
    /// Those of [`solve`](Self::solve), [`ThermalError::Jump`] if a prescribed temperature given as a function jumps
    /// inside an interval and the search finds it, and [`ThermalError::StepTooSmall`] if no step meets the tolerance. The latter
    /// also happens if a load jumps late, very thin elements need short steps after it, and the time is too large to resolve
    /// them. Then start a new calculation at the jump, with time 0 there.
    pub fn solve_adaptive<'i>(
        &self,
        initial: impl Into<InitialTemperature<'i>>,
        loads: &ThermalLoads<'_>,
        ends: &[f64],
        tolerance: f64,
        mut output: impl FnMut(&TransientTemperature),
    ) -> Result<StepStatistics, ThermalError> {
        self.try_solve_adaptive(initial, loads, ends, tolerance, |state| {
            output(state);
            Ok(())
        })
    }

    /// Like [`solve_adaptive`](Self::solve_adaptive), but ends as soon as `output` returns an error, for example because a
    /// result cannot be stored.
    ///
    /// # Errors
    /// Those of `solve_adaptive` and that of `output`.
    pub fn try_solve_adaptive<'i, E: From<ThermalError>>(
        &self,
        initial: impl Into<InitialTemperature<'i>>,
        loads: &ThermalLoads<'_>,
        ends: &[f64],
        tolerance: f64,
        mut output: impl FnMut(&TransientTemperature) -> Result<(), E>,
    ) -> Result<StepStatistics, E> {
        if !(tolerance > 0.0 && tolerance.is_finite()) {
            return Err(ThermalError::Tolerance(tolerance).into());
        }
        let method = TR_BDF2;
        let tables = loads.tables_with_ends(ends);
        let given = loads;
        let loads = &given.with_tables(&tables);
        let (mut case, initial, mut state) = self.start(initial.into(), given, loads, ends)?;
        let mut output =
            |state: &TransientTemperature, case: Case<'_>| output(&absolute(state, case.reference));
        if ends.is_empty() {
            self.begin_interval(&mut state, case, jump_distance(0.0, 1.0))?;
            state.stored = self.stored(&state.values, case, &initial);
            output(&state, case)?;
        }

        let mut statistics = StepStatistics::default();
        let mut matrices: Vec<StepMatrix> = Vec::new();
        // Largest size that the errors so far allow, also if intervals were too short for it.
        let mut wanted_step = f64::INFINITY;
        let mut flows: Option<Flows> = None;
        for &end in ends {
            let start = state.time;
            let length = end - start;
            // The first step can be shorter than the interval by many orders of magnitude, and its size is not known yet.
            let distance = jump_distance(end, 1e-6 * length);
            let mut current = self.begin_interval(&mut state, case, distance)?;
            wanted_step =
                wanted_step.min(self.first_step(flows.as_ref(), &current, tolerance, &state.values, case));
            // Steps are `length / 2^level`, and `position` of them are done.
            let finest = f64::from(finest_level(length, start));
            let mut level = (length / wanted_step).log2().ceil().clamp(0.0, finest) as u32;
            let mut position = 0_u64;
            if start == 0.0 {
                state.stored = self.stored(&state.values, case, &initial);
                output(&state, case)?;
            }
            while position < 1 << level {
                let count = (1_u64 << level) as f64;
                let step = length / count;
                let (time, instant) = if position + 1 == 1 << level {
                    (end, Instant::Before { time: end, distance: jump_distance(end, step) })
                } else {
                    let time = start + length * ((position + 1) as f64 / count);
                    (time, Instant::At(time))
                };
                let finest = finest_level(length, time);
                // With one kink of a table inside a step, its stages are not on a line, which the error estimate contains.
                // With more, a pulse can lie between them.
                if has_kinks(loads, state.time, time) {
                    if level >= finest {
                        return Err(ThermalError::StepTooSmall { time: state.time }.into());
                    }
                    (level, position) = (level + 1, position * 2);
                    continue;
                }
                // The capacity matrix passes a jump on to other nodes at once, whatever the step size, so that the error
                // estimate goes to zero with the step although the solution is wrong.
                let first = if position == 0 { start + distance } else { state.time };
                let last = if time == end { end - jump_distance(end, step) } else { time };
                // The first step can end before the time at which its start was read.
                self.system.check_continuous(loads, [first.min(last), first.max(last)], tolerance)?;
                let matrix = match matrices.iter().position(|matrix| is_same_step(step, matrix.step)) {
                    Some(known) => matrices.remove(known),
                    None => {
                        // A factorization can take most of the memory. Keep one more, because steps often return to the
                        // size before.
                        matrices.truncate(1);
                        self.step_matrix(step, &method)
                    }
                };
                matrices.insert(0, matrix);
                let done = matrices[0].factorizations;
                let attempt = self.attempt(&state, &current, case, instant, &method, &mut matrices[0]);
                statistics.factorizations += matrices[0].factorizations - done;
                let mut attempt = match attempt {
                    // From closer, the iteration can succeed.
                    Err(ThermalError::NoConvergence { .. })
                        if !self.system.is_symmetric() && level < finest =>
                    {
                        statistics.rejected += 1;
                        (level, position) =
                            (level + 2.min(finest - level), position << 2.min(finest - level));
                        wanted_step = length / 2_f64.powi(level as i32);
                        continue;
                    }
                    result => result?,
                };
                let done = matrices[0].factorizations;
                let error = self.error(&attempt, &method, &mut matrices[0])?;
                statistics.factorizations += matrices[0].factorizations - done;
                // The error of a step grows with the third power of its size. Aim at half the tolerance.
                let doublings = (tolerance / 2.0 / error).log2() / 3.0;
                // An allowed error can lead below absolute zero, where a shorter step stays above it. In long steps, the error can be a few
                // times larger than its estimate. Temperatures much further below are not due to the size of the step.
                let lowest =
                    attempt.values.iter().copied().fold(f64::INFINITY, f64::min) + attempt.case.reference;
                let is_too_cold = lowest <= 0.0 && lowest >= -10.0 * tolerance && level < finest;
                if error <= tolerance && !is_too_cold {
                    statistics.accepted += 1;
                    // Within the tolerance, the temperatures of the stages are those of the solution. In a longer step, they can lie outside a table because of its error.
                    let is_inside = std::mem::replace(&mut attempt.is_inside, Ok(()));
                    current = self.accept(&mut state, &mut case, attempt, time, step, &method);
                    self.system.check_result(&state.values, case.reference, &state.heat)?;
                    is_inside?;
                    state.stored = self.stored(&state.values, case, &initial);
                    output(&state, case)?;
                    position += 1;
                    let mut growth = doublings.floor().clamp(0.0, 3.0) as u32;
                    let allowed = step * f64::from(1 << growth);
                    wanted_step = if growth == 3 { wanted_step.max(allowed) } else { allowed };
                    // Larger steps must start at a multiple of their size.
                    while growth > 0 && level > 0 && position % 2 == 0 {
                        (growth, level, position) = (growth - 1, level - 1, position / 2);
                    }
                } else {
                    statistics.rejected += 1;
                    if level >= finest {
                        return Err(ThermalError::StepTooSmall { time: state.time }.into());
                    }
                    let halvings = ((-doublings).ceil().clamp(1.0, 10.0) as u32).min(finest - level);
                    (level, position) = (level + halvings, position << halvings);
                    wanted_step = length / 2_f64.powi(level as i32);
                }
            }
            flows = Some(current);
        }
        Ok(statistics)
    }

    /// Checks a load case and evaluates the initial temperature. `loads` is the case `given` with [`move_to_ends`](super::move_to_ends) applied. Returns it relative to the reference of the case, and the
    /// state at time 0 before prescribed temperatures jump.
    fn start<'l>(
        &self,
        initial: InitialTemperature<'_>,
        given: &ThermalLoads<'_>,
        loads: &'l ThermalLoads<'l>,
        ends: &[f64],
    ) -> Result<(Case<'l>, Start, TransientTemperature), ThermalError> {
        self.system.check_names(loads)?;
        let mut start = 0.0;
        for (index, &end) in ends.iter().enumerate() {
            if !(end > start && end.is_finite() && !is_same_time(start, end)) {
                return Err(ThermalError::Interval(index));
            }
            start = end;
        }
        const INITIAL: (&str, &str) = ("initial temperature", "all nodes");
        let (expected, mesh) = (self.system.mesh.nodes().len(), self.system.mesh);
        match initial {
            InitialTemperature::Value(value) => check_table(INITIAL.0, INITIAL.1, &value)?,
            InitialTemperature::Nodal(values) if values.len() != expected => {
                return Err(ThermalError::StateSize { expected, found: values.len() });
            }
            InitialTemperature::Nodal(_) => {}
        }
        for (quantity, name, value) in given.all() {
            check_table(quantity, name, value)?;
        }
        check_jumps(loads, ends)?;

        let at_node = |(node, &at): (usize, &[f64; 3])| {
            let value = match initial {
                InitialTemperature::Value(value) => value,
                InitialTemperature::Nodal(values) => Value::Uniform(values[node]),
            };
            value.temperature_at(INITIAL.0, INITIAL.1, at, Instant::At(0.0))
        };
        let initial = mesh.nodes().iter().enumerate().map(at_node).collect::<Result<Vec<_>, _>>()?;
        // Any temperature can count as zero: the equations are linear apart from radiation, which is calculated from absolute
        // temperatures. With one close to the solution, rounding errors
        // of `K T` stay small; with absolute zero they heat bodies of thin layers noticeably in long steps. An insulated
        // body ends at the mean weighted with the heat capacity.
        // If no heat capacity is constant, the reference moves with the solution anyway.
        let capacity: f64 = self.nodal_capacity.iter().sum();
        let weighted: f64 = initial.iter().zip(&self.nodal_capacity).map(|(value, c)| value * c).sum();
        let reference = if capacity > 0.0 { weighted / capacity } else { initial[0] };
        let values: Vec<f64> = initial.iter().map(|value| value - reference).collect();
        // The heat of a jump at time 0 starts from these, also where temperatures are prescribed.
        self.system.check_tables(&values, reference)?;
        let heat = self.system.no_heat(loads);
        let state = TransientTemperature { time: 0.0, values: values.clone(), heat, stored: 0.0 };
        Ok((Case { loads, reference, is_change: false }, Start { values, reference }, state))
    }

    /// Step size whose error meets the tolerance after the flows have jumped from `before` to `after`, infinite if they
    /// have not.
    ///
    /// Each node is treated as a body of its own with the rate `λ = K_ii / C_ii`, whose temperature starts to change by
    /// `s = Δr_i / C_ii`. The leading term of the error estimate of TR-BDF2 is then `γ (1 - γ) / 6 s λ² Δt³`. If the node
    /// changes by less than the tolerance, `s / λ`, its own reaction needs no small steps.
    /// Whatever depends on the temperature is taken at the present one, including the tangent of radiation.
    fn first_step(
        &self,
        before: Option<&Flows>,
        after: &Flows,
        tolerance: f64,
        temperature: &[f64],
        case: Case<'_>,
    ) -> f64 {
        let system = &self.system;
        let conductance = system.with_conduction(&system.matrix, 1.0, temperature, case.reference);
        let conductance = system.tangent(&conductance, 1.0, temperature, case.reference);
        let capacity = system.with_capacity(&self.capacity, temperature, case.reference);
        let mut step = f64::INFINITY;
        let jump: Vec<_> = match before {
            Some(before) => after.residual.iter().zip(&before.residual).map(|(a, b)| a - b).collect(),
            None => after.residual.clone(),
        };
        let elimination = &self.system.elimination;
        for (&node, change) in elimination.free().iter().zip(elimination.reduce(&jump)) {
            let change = change.abs();
            let [capacity, conductance] = [&*capacity, &conductance].map(|m| m.diagonal(node));
            if change > tolerance * conductance {
                let error =
                    GAMMA * (1.0 - GAMMA) / 6.0 * change / capacity * (conductance / capacity).powi(2);
                step = step.min((tolerance / error).cbrt());
            }
        }
        step
    }

    /// Lets prescribed temperatures jump and returns the flows just after that. Functions of time are read at
    /// `distance` in s from the jump.
    fn begin_interval(
        &self,
        state: &mut TransientTemperature,
        case: Case<'_>,
        distance: f64,
    ) -> Result<Flows, ThermalError> {
        let time = Instant::After { time: state.time, distance };
        let (values, owners) = self.system.prescribed_values(case, time)?;
        let mut heat = vec![0.0; values.len()];
        let before = state.values.clone();
        for node in (0..values.len()).filter(|&node| owners[node].is_some()) {
            heat[node] = self.nodal_capacity[node] * (values[node] - before[node]);
            state.values[node] = values[node];
        }
        if state.values != before {
            let before = Before { temperature: &before, reference: case.reference };
            let stored = self.system.variable_stored_by_cause(&state.values, case.reference, before);
            heat.iter_mut().zip(stored).for_each(|(heat, stored)| *heat += stored);
        }
        state.heat.add_prescribed(&owners, &heat);
        self.even_out(state, case, time, (&values, &owners))?;
        self.system.check_temperatures(&state.values, case.reference)?;
        let (load, heat) = self.system.load(case, time)?;
        self.flows(case, time, &state.values, &load, heat)
    }

    /// Lets the temperatures satisfy the ties after a jump. They become the closest ones in the norm of the heat capacity, like in a step without duration:
    /// heat only moves between nodes near the tie (book chapter "Ties").
    fn even_out(
        &self,
        state: &mut TransientTemperature,
        case: Case<'_>,
        time: Instant,
        (values, owners): (&[f64], &[Option<&str>]),
    ) -> Result<(), ThermalError> {
        const ROUNDING: f64 = 1e-12;
        let system = &self.system;
        let largest = |values: &mut dyn Iterator<Item = f64>| values.fold(0.0, |a: f64, b| a.max(b.abs()));
        let tied = system.elimination.tied(state.values.clone());
        let difference = largest(&mut tied.iter().zip(&state.values).map(|(a, b)| a - b));
        if difference <= ROUNDING * (case.reference.abs() + largest(&mut state.values.iter().copied())) {
            return Ok(());
        }

        // With the structure of the matrices of all steps.
        let matrix = self.capacity.plus_scaled(0.0, &system.matrix);
        let load = matrix.multiply(&state.values);
        let after = if system.variable.storing.is_empty() {
            let reduced = system.elimination.reduce_load(&matrix, &load, values);
            let factorization = self.analysis.factorize(system.elimination.reduce_matrix(&matrix))?;
            system.elimination.expand(&factorization.solve(&reduced)?.values, values)
        } else {
            let before = Before { temperature: &state.values, reference: case.reference };
            let mut stage = Equations {
                case,
                time,
                matrix: &matrix,
                load: load.into(),
                weight: 0.0,
                before: Some(before),
            };
            let mut after = tied;
            let analysis = self.analysis.as_ref();
            system.solve_variable_stage(&mut stage, &self.nodal_capacity, &mut after, &mut None, analysis)?;
            let shift = stage.case.reference - case.reference;
            after.iter().map(|value| value + shift).collect()
        };
        let change: Vec<_> = after.iter().zip(&state.values).map(|(after, before)| after - before).collect();
        let mut warmed = self.capacity.multiply(&change);
        let before = Before { temperature: &state.values, reference: case.reference };
        let stored = system.variable_stored(&after, case.reference, before);
        warmed.iter_mut().zip(stored).for_each(|(warmed, stored)| *warmed += stored);
        state.heat.add_reactions(owners, system, &warmed);
        state.values = after;
        Ok(())
    }

    fn flows(
        &self,
        case: Case<'_>,
        time: Instant,
        temperature: &[f64],
        load: &[f64],
        mut heat: HeatBalance,
    ) -> Result<Flows, ThermalError> {
        self.system.add_exchange(case, time, temperature, &mut heat)?;
        let matrix = self.system.with_conduction(&self.system.matrix, 1.0, temperature, case.reference);
        let conducted = matrix.multiply(temperature);
        let mut residual: Vec<f64> = load.iter().zip(conducted).map(|(f, k)| f - k).collect();
        self.system.add_radiation(case, time, temperature, &mut residual, &mut heat.radiation)?;
        Ok(Flows { residual, heat })
    }

    fn step_matrix(&self, step: f64, method: &Method) -> StepMatrix {
        let matrix = self.capacity.plus_scaled(method.diagonal * step, &self.system.matrix);
        StepMatrix { step, matrix, factorization: None, factorizations: 0 }
    }

    /// Calculates one step from `state`, where the flows are `start`, to the time `end`.
    fn attempt<'s>(
        &'s self,
        state: &TransientTemperature,
        start: &Flows,
        case: Case<'s>,
        end: Instant,
        method: &Method,
        matrix: &mut StepMatrix,
    ) -> Result<Attempt<'s>, ThermalError> {
        let elimination = &self.system.elimination;
        let step = matrix.step;
        let before = self.capacity.multiply(&state.values);
        let mut attempt = Attempt {
            stages: vec![start.clone()],
            values: state.values.clone(),
            case,
            owners: Vec::new(),
            is_inside: Ok(()),
        };
        for &(fraction, weights) in method.stages {
            let time = if fraction < 1.0 { Instant::At(state.time + fraction * step) } else { end };
            let (load, heat) = self.system.load(case, time)?;
            let mut right = attempt.weighted_residuals(weights, step);
            for ((sum, before), f) in right.iter_mut().zip(&before).zip(&load) {
                *sum += before + step * method.diagonal * f;
            }
            let (values, owners) = self.system.prescribed_values(case, time)?;
            let load = if self.system.is_linear() {
                let reduced = elimination.reduce_load(&matrix.matrix, &right, &values);
                let solution = matrix.factorized(elimination, self.analysis.as_ref())?.solve(&reduced)?;
                attempt.values = elimination.expand(&solution.values, &values);
                load
            } else {
                // Start from the stage before, whose reference can be another one.
                let shift = attempt.case.reference - case.reference;
                let start: Vec<_> = attempt.values.iter().map(|value| value + shift).collect();
                attempt.values = elimination.expand(&elimination.restrict(&start), &values);
                let weight = step * method.diagonal;
                let uniform = self.nodal_capacity.iter().zip(&self.nodal_convection);
                let uniform: Vec<_> = uniform.map(|(capacity, film)| capacity + weight * film).collect();
                let before = Before { temperature: &state.values, reference: case.reference };
                let mut stage = Equations {
                    case,
                    time,
                    matrix: &matrix.matrix,
                    load: right.into(),
                    weight,
                    before: Some(before),
                };
                let values = &mut attempt.values;
                let (factorization, analysis) = (&mut matrix.factorization, self.analysis.as_ref());
                matrix.factorizations += if self.system.is_symmetric() {
                    self.system.solve_stage(&mut stage, &uniform, values, factorization, analysis)?
                } else {
                    self.system.solve_variable_stage(&mut stage, &uniform, values, factorization, analysis)?
                };
                attempt.case = stage.case;
                let shift = stage.case.reference - case.reference;
                load.iter().zip(&self.nodal_convection).map(|(load, film)| load - shift * film).collect()
            };
            attempt.owners = owners;
            if attempt.is_inside.is_ok() {
                attempt.is_inside = self.system.check_tables(&attempt.values, attempt.case.reference);
            }
            attempt.stages.push(self.flows(attempt.case, time, &attempt.values, &load, heat)?);
        }
        Ok(attempt)
    }

    /// Largest estimated error in K that the step adds to the temperature of a node. Infinite if the method has no estimate.
    ///
    /// Solving with the matrix of the step once more keeps the estimate from exaggerating the error of stiff
    /// components (book chapter "Time integration").
    fn error(
        &self,
        attempt: &Attempt<'_>,
        method: &Method,
        matrix: &mut StepMatrix,
    ) -> Result<f64, ThermalError> {
        let Some(weights) = method.error else { return Ok(f64::INFINITY) };
        let difference = attempt.weighted_residuals(weights, matrix.step);
        // Prescribed temperatures have no error.
        let free = self.system.elimination.reduce(&difference);
        // An estimate needs no more than its first digit.
        let weight = method.diagonal * matrix.step;
        let factorization = matrix.factorized(&self.system.elimination, self.analysis.as_ref())?;
        let error = factorization.solve_correction(&free)?.values;
        let zero = vec![0.0; difference.len()];
        let mut later: f64 = 0.0;
        let error = if self.system.is_symmetric() {
            self.system.elimination.expand(&error, &zero)
        } else {
            // The factorization can belong to a temperature at which the heat capacity was much larger.
            let (temperature, reference) = (&attempt.values[..], attempt.case.reference);
            let conducting = self.system.with_conduction(&matrix.matrix, weight, temperature, reference);
            let tangent = self.system.tangent(&conducting, weight, temperature, reference);
            let symmetric = self.system.with_capacity(&tangent, temperature, reference);
            let derivative = Derivative {
                system: &self.system,
                symmetric: &symmetric,
                weight,
                temperature,
                reference,
                has_gradients: true,
            };
            let factorization = matrix.factorized(&self.system.elimination, self.analysis.as_ref())?;
            // Measured with a factorization from a peak, errors at its nodes look small, so the first digit takes a reduction to 1e-5.
            const CHANGE: f64 = 1e-2;
            let mut found = derivative.useful(factorization, &error, CHANGE);
            if found.is_none() {
                // Without the correction, the error could seem far too small.
                matrix.factorizations += 1;
                let reduced = self.system.elimination.reduce_matrix(&symmetric);
                let factorization = &**matrix.factorization.insert(self.analysis.factorize(reduced)?);
                let start = factorization.solve_correction(&free)?.values;
                found = derivative.useful(factorization, &start, CHANGE);
            }
            let Some(found) = found else { return Ok(f64::INFINITY) };
            let all = self.system.elimination.expand(&found, &zero);
            later = self.system.later_error(temperature, reference, &all);
            all
        };
        Ok(error.iter().fold(later, |largest, error| error.abs().max(largest)))
    }

    /// Moves `state` to the end of a step at `time` and returns the flows there.
    fn accept<'c>(
        &self,
        state: &mut TransientTemperature,
        case: &mut Case<'c>,
        mut attempt: Attempt<'c>,
        time: f64,
        step: f64,
        method: &Method,
    ) -> Flows {
        // Heat over the step, with the weights of the last stage. What the balance `C ΔT = ∫ r dt` lacks at a node
        // with a prescribed temperature is the heat supplied there.
        let last = method.stages.last().map_or(&[][..], |stage| stage.1);
        let weights: Vec<f64> = last.iter().copied().chain([method.diagonal]).collect();
        let shift = attempt.case.reference - case.reference;
        let change: Vec<f64> =
            attempt.values.iter().zip(&state.values).map(|(now, before)| now - before + shift).collect();
        let explained = attempt.weighted_residuals(&weights, step);
        let mut warmed = self.capacity.multiply(&change);
        if !self.system.variable.is_empty() {
            let before = Before { temperature: &state.values, reference: case.reference };
            let stored = self.system.variable_stored(&attempt.values, attempt.case.reference, before);
            warmed.iter_mut().zip(stored).for_each(|(warmed, stored)| *warmed += stored);
        }
        let supplied: Vec<f64> = warmed.iter().zip(explained).map(|(warmed, sum)| warmed - sum).collect();
        state.heat.add_reactions(&attempt.owners, &self.system, &supplied);
        for (weight, stage) in weights.iter().zip(&attempt.stages) {
            state.heat.add_scaled(step * weight, &stage.heat);
        }
        state.time = time;
        state.values = attempt.values;
        *case = attempt.case;
        attempt.stages.swap_remove(attempt.stages.len() - 1)
    }

    fn stored(&self, temperature: &[f64], case: Case<'_>, initial: &Start) -> f64 {
        let shift = case.reference - initial.reference;
        let change = temperature.iter().zip(&initial.values).map(|(now, before)| now - before + shift);
        let stored: f64 =
            self.nodal_capacity.iter().zip(change).map(|(capacity, change)| capacity * change).sum();
        let before = Before { temperature: &initial.values, reference: initial.reference };
        stored + self.system.variable_stored(temperature, case.reference, before).iter().sum::<f64>()
    }
}

impl Attempt<'_> {
    /// Sum of the residuals of the stages with these weights, times the step size.
    fn weighted_residuals(&self, weights: &[f64], step: f64) -> Vec<f64> {
        let mut sum = vec![0.0; self.stages[0].residual.len()];
        for (weight, stage) in weights.iter().zip(&self.stages) {
            sum.iter_mut().zip(&stage.residual).for_each(|(sum, r)| *sum += step * weight * r);
        }
        sum
    }
}

/// The state with absolute temperatures.
fn absolute(state: &TransientTemperature, reference: f64) -> TransientTemperature {
    let values = state.values.iter().map(|value| value + reference).collect();
    TransientTemperature { values, heat: state.heat.clone(), ..*state }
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

/// Whether a table has more than one time between `start` and `end`, apart from these and from rounding.
fn has_kinks(loads: &ThermalLoads<'_>, start: f64, end: f64) -> bool {
    let (start, end) = (start + 8.0 * time_resolution(start), end - 8.0 * time_resolution(end));
    loads.all().any(|(_, _, value)| {
        let Value::Table(pairs) = value else { return false };
        let first = pairs.partition_point(|&(time, _)| time <= start);
        let last = pairs.partition_point(|&(time, _)| time < end);
        last > first + 1 && pairs[first].0 < pairs[last - 1].0
    })
}

/// Checks that tables jump only at the ends of intervals.
fn check_jumps(loads: &ThermalLoads<'_>, ends: &[f64]) -> Result<(), ThermalError> {
    let last = ends.last().copied().unwrap_or(0.0);
    for (quantity, name, value) in loads.all() {
        let Value::Table(pairs) = value else { continue };
        let is_jump = |pair: &&[(f64, f64)]| pair[0].0 == pair[1].0 && pair[0].1 != pair[1].1;
        let is_inside = |time: f64| time > 0.0 && time < last && !ends.contains(&time);
        if let Some(jump) = pairs.windows(2).filter(is_jump).find(|pair| is_inside(pair[0].0)) {
            return Err(ThermalError::Jump { quantity, name: name.clone(), time: jump[0].0 });
        }
    }
    Ok(())
}

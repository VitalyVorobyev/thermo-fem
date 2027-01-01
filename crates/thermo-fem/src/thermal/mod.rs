//! Steady and transient heat conduction (book chapters "Governing equations", "Heat conduction" and "Time
//! integration").
//!
//! Heat flow is positive into the body, temperatures are absolute, and boundaries without a condition are insulated.

mod cavity;
mod radiation;
mod transient;
mod variable;

use std::collections::{BTreeMap, BTreeSet, HashMap};

pub use transient::{
    InitialTemperature, Interval, StepStatistics, TimeMethod, TransientConduction, TransientTemperature,
};

use crate::assembly::SymmetricMatrix;
use crate::constraint::{Conditions, Elimination, residual};
use crate::element::quadrature::{QuadratureRule, TET_1, TET_4, TRI_7};
use crate::element::{ReferenceElement, TET4_FACES, Tet4, Tet10, Tri3, Tri6, map_surface, map_volume};
use crate::enclosure::{Enclosure, EnclosureError, ViewFactors};
use crate::integrate::{self, Point, dot, face_array, length};
use crate::linsolve::{Analysis, Factorization, LinearSolver, SolveError, Structure, Unknown};
use crate::material::{Conductivity, HeatCapacity};
use crate::mesh::{
    Elements, Face, Facet, LookupError, Mesh, MeshError, Pair, Region, SlowChanges, Surface, Tie, TiePoint,
    Weights, corners_and_middles,
};
use crate::table::Table;
use cavity::Cavity;
use radiation::Equations;
use variable::{Before, Derivative, Variable};

/// Stefan-Boltzmann constant σ in W/(m² K⁴), exact in the SI since 2019 up to the digits given.
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

/// Everything that determines the matrix, and that all load cases share. Keys are names in the mesh.
///
/// Later versions may add fields. To be prepared, create it with `..Default::default()`.
#[derive(Debug, Clone, Default)]
pub struct ConductionModel {
    /// Conductivity of every region. It can [depend on the temperature](Conductivity::table).
    pub conductivities: BTreeMap<String, Conductivity>,
    /// Film coefficient `h` in W/(m² K) of surfaces with convection, `q = h (T_ambient - T)`. Where surfaces
    /// overlap, their heat flows add.
    pub film_coefficients: BTreeMap<String, f64>,
    /// Emissivity `ε`, above 0 and up to 1, of surfaces that radiate to their surroundings, `q = ε σ (T_surroundings⁴ - T⁴)`. The same
    /// surface can also have convection. Where surfaces overlap, their heat flows add.
    pub emissivities: BTreeMap<String, f64>,
    /// Surfaces that radiate to each other, by a name of your choice for every enclosure. A surface belongs to one enclosure at most, and then not to [`emissivities`](Self::emissivities).
    /// It can also have convection.
    pub enclosures: BTreeMap<String, Enclosure>,
    /// Conductance `h_c` in W/(m² K) of every surface at which the mesh was [split](Mesh::split). The heat flux from one side
    /// to the other is `h_c (T_1 - T_2)`. Zero insulates the sides from each other.
    pub conductances: BTreeMap<String, f64>,
    /// Surfaces and node sets with a prescribed temperature.
    pub prescribed: BTreeSet<String>,
}

/// Value that may depend on the position in m and, for transient problems, on the time in s.
///
/// Functions are borrowed, so a closure that captures variables needs a name that lives as long as the loads:
/// `let warmer = |x: [f64; 3]| base + 10.0 * x[2];` and then `Value::Function(&warmer)`.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum Value<'a> {
    /// The same everywhere.
    Uniform(f64),
    /// Function of the global coordinates.
    Function(&'a (dyn Fn([f64; 3]) -> f64 + Sync)),
    /// The same everywhere, given by pairs of time and value in ascending order of time and linear in between.
    /// Before the first and after the last pair, their values continue. Two pairs with the same time make a jump:
    /// the first one ends the past, the second one starts the future.
    Table(&'a [(f64, f64)]),
    /// Function of the global coordinates and the time. At the ends of intervals it may jump. The values on both sides
    /// are extrapolated from about 1e-6 of a step away, and with automatic steps from 1e-12 of an interval after its start.
    /// Its value at exactly this time does not matter, but the jump must not be further from the end of the interval than
    /// that.
    History(&'a (dyn Fn([f64; 3], f64) -> f64 + Sync)),
}

/// Loads and prescribed values of one case. Keys are names in the mesh.
///
/// Later versions may add fields. To be prepared, create it with `..Default::default()`.
#[derive(Debug, Clone, Default)]
pub struct ThermalLoads<'a> {
    /// Temperature in K for exactly the names in [`ConductionModel::prescribed`].
    pub temperatures: BTreeMap<String, Value<'a>>,
    /// Ambient temperature in K for exactly the surfaces in [`ConductionModel::film_coefficients`].
    pub ambient: BTreeMap<String, Value<'a>>,
    /// Temperature in K of the surroundings that exactly the surfaces in [`ConductionModel::emissivities`] and the [open](Enclosure::is_open) enclosures radiate to. For an enclosure,
    /// the value at the centre of a face holds for all of this face.
    pub surroundings: BTreeMap<String, Value<'a>>,
    /// Heat flux in W/m² into the body through surfaces. On an internal surface it is the heat released there.
    pub fluxes: BTreeMap<String, Value<'a>>,
    /// Heat source in W/m³ in regions.
    pub sources: BTreeMap<String, Value<'a>>,
}

impl<'a> ThermalLoads<'a> {
    /// Ends of the intervals of time in which no table jumps, for
    /// [`solve_adaptive`](TransientConduction::solve_adaptive): the given output times after 0, and the times of all jumps
    /// before the last one. `outputs` must be in ascending order. Jumps that differ from one of the ends only by rounding are not
    /// repeated.
    pub fn interval_ends(&self, outputs: &[f64]) -> Vec<f64> {
        let last = outputs.last().copied().unwrap_or(0.0);
        let mut ends: Vec<f64> = outputs.iter().copied().filter(|&time| time > 0.0).collect();
        for (_, _, value) in self.all() {
            let Value::Table(pairs) = value else { continue };
            for pair in pairs.windows(2) {
                let [time, after] = [pair[0].0, pair[1].0];
                let is_jump = is_same_time(time, after) && pair[0].1 != pair[1].1;
                let is_end = ends.iter().any(|&end| is_same_time(end, time) || is_same_time(end, after));
                if is_jump && !is_end && time > 0.0 && time < last {
                    ends.push(time);
                }
            }
        }
        ends.sort_by(f64::total_cmp);
        ends
    }

    /// All loads with the quantity and the name that they belong to.
    fn all(&self) -> impl Iterator<Item = (&'static str, &String, &Value<'a>)> {
        [
            ("temperature", &self.temperatures),
            ("ambient temperature", &self.ambient),
            ("temperature of the surroundings", &self.surroundings),
            ("heat flux", &self.fluxes),
            ("heat source", &self.sources),
        ]
        .into_iter()
        .flat_map(|(quantity, values)| values.iter().map(move |(name, value)| (quantity, name, value)))
    }

    /// Copies of all tables in the order of [`all`](Self::all), see [`move_to_ends`].
    fn tables_with_ends(&self, ends: &[f64]) -> Vec<Vec<(f64, f64)>> {
        let tables = self.all().filter_map(|(_, _, value)| match value {
            Value::Table(pairs) => Some(move_to_ends(pairs, ends)),
            _ => None,
        });
        tables.collect()
    }

    /// The same loads with other tables, in the order of [`all`](Self::all).
    fn with_tables(&self, tables: &'a [Vec<(f64, f64)>]) -> Self {
        let mut tables = tables.iter();
        let mut replace = |values: &BTreeMap<String, Value<'a>>| {
            let value = |value: &Value<'a>| match value {
                Value::Table(pairs) => Value::Table(tables.next().map_or(pairs, |table| table)),
                other => *other,
            };
            let mut value = value;
            values.iter().map(|(name, old)| (name.clone(), value(old))).collect()
        };
        Self {
            temperatures: replace(&self.temperatures),
            ambient: replace(&self.ambient),
            surroundings: replace(&self.surroundings),
            fluxes: replace(&self.fluxes),
            sources: replace(&self.sources),
        }
    }
}

/// Table without rounding in its times: consecutive times that differ only by rounding become equal, and equal to the end of
/// an interval if one of them differs from it only by rounding. After this, times can be compared exactly, and both sides
/// of a jump are where the integration reads them. Of several pairs with the same time, the first and the last one remain.
fn move_to_ends(pairs: &[(f64, f64)], ends: &[f64]) -> Vec<(f64, f64)> {
    let end_at = |time: f64| {
        let next = ends.partition_point(|&end| end < time);
        ends[next.saturating_sub(1)..].iter().take(2).copied().find(|&end| is_same_time(end, time))
    };
    let mut moved: Vec<(f64, f64)> = Vec::with_capacity(pairs.len());
    let mut rest = pairs;
    while let Some(&(first, _)) = rest.first() {
        // All of them are close to the first one. A chain of close neighbours could be a whole table.
        let count = rest.iter().take_while(|pair| is_same_time(first, pair.0)).count().max(1);
        let (group, later) = rest.split_at(count);
        let time = group.iter().find_map(|pair| end_at(pair.0)).unwrap_or(first);
        for &(_, value) in group {
            if let [.., before, last] = &mut moved[..]
                && before.0 == time
            {
                *last = (time, value);
            } else {
                moved.push((time, value));
            }
        }
        rest = later;
    }
    moved
}

/// Assembled and factorized conduction problem, ready for any number of load cases.
pub struct SteadyConduction<'a> {
    system: System<'a>,
    solver: SteadySolver,
    solver_name: &'static str,
}

/// Prepared solution of steady problems.
enum SteadySolver {
    /// The matrix is the same for all load cases.
    Linear(Box<dyn Factorization>),
    /// With radiation or a conductivity that depends on it, the matrix changes with the temperature, but not its pattern.
    Newton(Box<dyn Analysis>),
}

/// What steady and transient problems share: `K T = f` with its loads and heat flows.
#[derive(Clone)]
struct System<'a> {
    mesh: &'a Mesh,
    /// Surfaces with convection and their film coefficients.
    films: BTreeMap<String, (&'a Surface, f64)>,
    /// Surfaces with radiation and their emissivities.
    radiators: BTreeMap<String, (&'a Surface, f64)>,
    /// Surfaces that radiate to each other.
    cavities: BTreeMap<String, Cavity<'a>>,
    /// Surfaces at which the mesh is split and their conductances.
    interfaces: BTreeMap<String, (&'a Surface, f64)>,
    /// Ties with a conductance.
    joints: BTreeMap<String, (&'a Tie, f64)>,
    /// Names of the other ties, in the order of the elimination.
    bonded: Vec<String>,
    /// Nodes with a prescribed temperature by name; a node can have several names.
    prescribed: BTreeMap<String, Vec<usize>>,
    /// Conductivities that depend on the temperature.
    variable: Variable,
    /// Matrix of all nodes, before elimination, without the conduction in `variable`.
    matrix: SymmetricMatrix,
    elimination: Elimination,
    /// What the ties change for multigrid.
    slow_changes: SlowChanges,
}

/// Load case, with the temperature that counts as zero in the calculation.
#[derive(Clone, Copy)]
struct Case<'l> {
    loads: &'l ThermalLoads<'l>,
    /// In K. [`System`] takes and returns all temperatures relative to this one.
    reference: f64,
    /// Whether the loads are changes of a state. Then temperatures can be zero or negative.
    is_change: bool,
}

impl Case<'_> {
    fn temperature(
        &self,
        quantity: &'static str,
        name: &str,
        value: &Value<'_>,
        at: [f64; 3],
        time: Instant,
    ) -> Result<f64, ThermalError> {
        let value = match self.is_change {
            true => value.at(quantity, name, at, time)?,
            false => value.temperature_at(quantity, name, at, time)?,
        };
        Ok(value - self.reference)
    }
}

/// When a value is needed.
#[derive(Debug, Clone, Copy)]
enum Instant {
    /// The problem has no time.
    Steady,
    /// At this time in s, where nothing jumps.
    At(f64),
    /// Before a jump at `time` in s. The state before it lasts for much longer than `distance`.
    Before { time: f64, distance: f64 },
    /// After a jump at `time` in s. The state after it lasts for much longer than `distance`.
    After { time: f64, distance: f64 },
}

/// Temperature field of one load case.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SteadyTemperature {
    /// Temperature in K at every node of the mesh.
    pub values: Vec<f64>,
    /// Where the heat comes from and where it goes.
    pub heat: HeatBalance,
    /// See [`crate::linsolve::Solution::backward_error`]. With radiation, the largest net heat into a node that is not prescribed, relative to
    /// `‖K + J‖ ‖T‖ + ‖f‖` with the tangent `J` of radiation and absolute temperatures. The same holds with a conductivity that depends on the temperature.
    pub backward_error: f64,
    /// Largest change of any nodal temperature in K in each step of Newton's method. Empty if the equations are linear. Close to the
    /// solution, each entry is proportional to the square of the one before, until rounding dominates. The last corrections, which
    /// only remove rounding errors, and the steps of abandoned attempts are not listed.
    pub corrections: Vec<f64>,
}

/// Small change of a steady state, see [`SteadyConduction::respond`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TemperatureChange {
    /// Change of the temperature in K at every node of the mesh.
    pub values: Vec<f64>,
    /// Change of the heat flows.
    pub heat: HeatBalance,
    /// See [`crate::linsolve::Solution::backward_error`].
    pub backward_error: f64,
}

/// Net heat that enters the body, negative where it leaves. Keys are names in the mesh. In W for steady problems, and
/// in J since time 0 for transient ones.
///
/// The flows of a discrete steady solution always balance up to rounding. A larger imbalance reveals a failed solution, but
/// a small one says nothing about the mesh or the input.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct HeatBalance {
    /// Through surfaces and nodes with a prescribed temperature. A node with several names counts for the first
    /// one in alphabetical order, so the division between adjacent surfaces is accurate only to the size of the
    /// elements at their common edge. Their sum is not affected.
    pub prescribed: BTreeMap<String, f64>,
    /// Through surfaces with convection.
    pub convection: BTreeMap<String, f64>,
    /// Through surfaces by radiation.
    pub radiation: BTreeMap<String, f64>,
    /// Through surfaces with a given flux.
    pub fluxes: BTreeMap<String, f64>,
    /// From sources in regions.
    pub sources: BTreeMap<String, f64>,
    /// Through interfaces with a conductance, positive if it flows out of the side whose normal is that of the surface, see
    /// [`Facet::face`](crate::mesh::Facet::face). This heat stays in the body and is not part of the sums.
    /// Where a surface has the same region on both sides, this direction is arbitrary for each facet, and the sum has no meaning.
    /// Through a [tie](crate::mesh::Tie), bonded or with a conductance, it is positive from the dependent to the independent side.
    pub interfaces: BTreeMap<String, f64>,
}

/// A conduction problem is not valid or could not be solved.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ThermalError {
    /// The mesh has no region, surface or node set of this name.
    #[error("the mesh has no {kind} `{name}`")]
    UnknownName {
        /// Kind of group that was looked up.
        kind: &'static str,
        /// Name given.
        name: String,
    },
    /// The mesh has both a surface and a node set of this name.
    #[error("`{0}` is the name of a surface and of a node set")]
    AmbiguousName(String),
    /// A condition is given on a surface that is tied to another one.
    #[error("surface `{name}` has a condition, but belongs to the tie `{tie}`; divide it in the mesh")]
    TiedSurface {
        /// Name of the surface.
        name: String,
        /// Name of the tie.
        tie: String,
    },
    /// Prescribed temperatures leave a tie without enough vertices of its own.
    #[error(transparent)]
    Tie(MeshError),
    /// A split surface has no conductance.
    #[error("the mesh is split at `{0}`, which needs a conductance")]
    MissingConductance(String),
    /// A conductance is given for a surface at which the mesh is not split.
    #[error("the mesh is not split at `{0}`, which therefore cannot have a conductance")]
    NotSplit(String),
    /// Two interfaces have faces in common, so that it is not clear which conductance applies there.
    #[error("the interfaces `{first}` and `{second}` have faces in common")]
    OverlappingInterfaces {
        /// First name.
        first: String,
        /// Second name.
        second: String,
    },
    /// A conductance is negative or not finite.
    #[error("the conductance of `{name}` must be zero or positive and finite, not {value}")]
    Conductance {
        /// Surface.
        name: String,
        /// Value given in W/(m² K).
        value: f64,
    },
    /// A region has no conductivity.
    #[error("region `{0}` has no conductivity")]
    MissingConductivity(String),
    /// The names in a load case are not those of the model.
    #[error("{quantity} for `{name}`: {problem}")]
    Mismatch {
        /// Quantity in the load case.
        quantity: &'static str,
        /// Name concerned.
        name: String,
        /// `missing in the load case` or `not part of the model`.
        problem: &'static str,
    },
    /// Film coefficient that is not positive and finite.
    #[error("the film coefficient of `{name}` must be positive and finite, not {value}")]
    FilmCoefficient {
        /// Surface.
        name: String,
        /// Value given.
        value: f64,
    },
    /// Emissivity that is not above 0 and at most 1.
    #[error("the emissivity of `{name}` must be above 0 and at most 1, not {value}")]
    Emissivity {
        /// Surface.
        name: String,
        /// Value given.
        value: f64,
    },
    /// Radiation on a surface that has material on both sides, at least in part.
    #[error("surface `{0}` lies inside the body and cannot radiate to the surroundings")]
    InternalRadiation(String),
    /// The view factors of an enclosure cannot be calculated.
    #[error("enclosure `{name}`: {error}")]
    Enclosure {
        /// Name of the enclosure.
        name: String,
        /// Cause.
        error: EnclosureError,
    },
    /// Radiation escapes from an enclosure that is not declared as open.
    #[error(
        "enclosure `{enclosure}` has an opening: {:.1} % of the radiation of the face at ({}, {}, {}) meets none of its surfaces; \
         add the missing surfaces or declare it as open",
        100.0 * share, at[0], at[1], at[2]
    )]
    Opening {
        /// Name of the enclosure.
        enclosure: String,
        /// Largest share of the radiation of a face that escapes.
        share: f64,
        /// Centre of this face in m.
        at: [f64; 3],
    },
    /// The view factors of a face add up to clearly more than 1, so the calculation failed there.
    #[error(
        "the view factors of enclosure `{enclosure}` add up to {sum:.3} instead of 1 for the face at ({}, {}, {}); use smaller faces there",
        at[0], at[1], at[2]
    )]
    ViewFactors {
        /// Name of the enclosure.
        enclosure: String,
        /// Largest sum for a face, with its covered share.
        sum: f64,
        /// Centre of this face in m.
        at: [f64; 3],
    },
    /// A face belongs to two enclosures, or to one and to a surface that radiates to surroundings.
    #[error("surfaces `{first}` and `{second}` share a face, which would radiate twice")]
    RadiatesTwice {
        /// Surface of an enclosure.
        first: String,
        /// The other surface, which can be the same one.
        second: String,
    },
    /// An open enclosure has the name of a surface that radiates to surroundings, so their temperature would be ambiguous.
    #[error("`{0}` is the name of an open enclosure and of a surface that radiates to surroundings")]
    AmbiguousSurroundings(String),
    /// The equations have a solution, but it is no possible state: more heat is removed than the surroundings can supply, the
    /// temperature changes too steeply near absolute zero for the mesh and the steps, or the steps of TR-BDF2 are too long for a body that cools towards it.
    #[error("the temperature at ({}, {}, {}) would be {temperature} K, below absolute zero", at[0], at[1], at[2])]
    BelowAbsoluteZero {
        /// Lowest temperature in K.
        temperature: f64,
        /// Its position in m.
        at: [f64; 3],
    },
    /// The state given for a linear response or the start of a transient does not belong to the mesh.
    #[error("the state has {found} temperatures, but the mesh has {expected} nodes")]
    StateSize {
        /// Nodes of the mesh.
        expected: usize,
        /// Temperatures given.
        found: usize,
    },
    /// The solution has a temperature for which a property is not known.
    #[error(
        "region `{region}` reaches {temperature} K, but the table of its {property} only covers {} K to {} K",
        range[0], range[1]
    )]
    OutsideTable {
        /// Name of the property.
        property: &'static str,
        /// Name of the region.
        region: String,
        /// Temperature in K.
        temperature: f64,
        /// Lowest and highest temperature of the table in K.
        range: [f64; 2],
    },
    /// Newton's method did not reach the solution.
    #[error("the temperatures still change by {correction} K after {iterations} steps of Newton's method")]
    NoConvergence {
        /// Steps of the last attempt.
        iterations: usize,
        /// Largest change of a temperature in the last step in K.
        correction: f64,
    },
    /// A heat flux on a split surface. It is not known how much of the heat goes to each side.
    #[error("the mesh is split at `{0}`, which therefore cannot have a heat flux")]
    FluxAtInterface(String),
    /// Convection on a surface that has material on both sides, at least in part.
    #[error("surface `{0}` lies inside the body and cannot have convection")]
    InternalSurface(String),
    /// A value is not finite, or a temperature not positive.
    #[error("{quantity} of `{name}` is {value} at ({}, {}, {})", at[0], at[1], at[2])]
    InvalidValue {
        /// Quantity in the load case.
        quantity: &'static str,
        /// Name concerned.
        name: String,
        /// Value found.
        value: f64,
        /// Position in m.
        at: [f64; 3],
    },
    /// Two names prescribe temperatures at a node that differ by more than 1e-9 of their value.
    #[error("`{first}` and `{second}` prescribe different temperatures at node {node}")]
    ConflictingTemperatures {
        /// First name.
        first: String,
        /// Second name.
        second: String,
        /// Tag of the node.
        node: u64,
    },
    /// Nothing determines the temperature of a part of the mesh, that is, of elements joined by faces. A common
    /// edge or node does not join parts, and a surface holds only parts with a face on it. Names the region of one
    /// of its elements. Parts that only see surroundings in an [enclosure](ConductionModel::enclosures) need to send at least 0.1 % of their radiation there, because less is not known accurately.
    #[error(
        "the part with region `{0}` has no prescribed temperature, convection or radiation to surroundings, or hardly sees them"
    )]
    Floating(String),
    /// A steady problem has a value that depends on time.
    #[error("{quantity} of `{name}` depends on time, but the problem is steady")]
    TimeDependent {
        /// Quantity in the load case.
        quantity: &'static str,
        /// Name concerned.
        name: String,
    },
    /// The heat capacity of a region is missing.
    #[error("the heat capacity of region `{0}` must be given")]
    Capacity(String),
    /// The intervals do not divide the time axis. Counted from 0.
    #[error("interval {0} must end clearly later than it starts and have at least one step")]
    Interval(usize),
    /// The tolerance for automatic steps is not positive and finite.
    #[error("the tolerance must be positive and finite, not {0} K")]
    Tolerance(f64),
    /// Automatic steps became too small to continue.
    #[error(
        "no step from {time} s on meets the tolerance, not even the shortest that the time can resolve; does a load change abruptly there?"
    )]
    StepTooSmall {
        /// Start of the step in s.
        time: f64,
    },
    /// A table is empty, not finite, or not in ascending order of time, or has more than two pairs with the same
    /// time.
    #[error("the table for {quantity} of `{name}` must have finite values in ascending order of time")]
    Table {
        /// Quantity in the load case.
        quantity: &'static str,
        /// Name concerned.
        name: String,
    },
    /// A table jumps inside an interval, or a prescribed temperature given as a function. The latter is checked only for
    /// automatic steps. Jumps at time 0 and outside the intervals are allowed.
    #[error("{quantity} of `{name}` jumps at {time} s, which is not the end of an interval")]
    Jump {
        /// Quantity in the load case.
        quantity: &'static str,
        /// Name concerned.
        name: String,
        /// Time of the jump in s.
        time: f64,
    },
    /// The linear system could not be solved.
    #[error(transparent)]
    Solve(#[from] SolveError),
}

impl From<LookupError> for ThermalError {
    fn from(error: LookupError) -> Self {
        match error {
            LookupError::Unknown { kind, name } => Self::UnknownName { kind, name },
            LookupError::Ambiguous(name) => Self::AmbiguousName(name),
        }
    }
}

impl std::fmt::Debug for Value<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Uniform(value) => write!(f, "Uniform({value})"),
            Self::Function(_) => f.write_str("Function"),
            Self::Table(pairs) => write!(f, "Table({pairs:?})"),
            Self::History(_) => f.write_str("History"),
        }
    }
}

impl HeatBalance {
    /// Net heat that enters the body: the sum of all entries. For steady problems it is zero up to rounding, which grows with the stiffness of the
    /// conductors: for metals cooled by weak convection it can exceed 1e-9 of the heat flow. For transient problems
    /// it is the heat stored.
    pub fn net_flow(&self) -> f64 {
        self.flows().sum()
    }

    /// Sum of the net flows that enter the body. Heat that enters and leaves under the same name cancels, so
    /// the sum can be close to zero although heat flows.
    pub fn total_inflow(&self) -> f64 {
        self.flows().filter(|&flow| flow > 0.0).sum()
    }

    /// Adds the flows that hold a solution: at nodes with a prescribed temperature under the names in `owners`, and through bonded ties.
    fn add_reactions(&mut self, owners: &[Option<&str>], system: &System<'_>, residual: &[f64]) {
        let reactions = system.elimination.reactions(residual);
        self.add_prescribed(owners, &reactions.prescribed);
        for (tie, [flow, ..]) in system.bonded.iter().zip(reactions.ties) {
            *self.interfaces.entry(tie.clone()).or_default() -= flow;
        }
    }

    /// Adds the flows at nodes with a prescribed temperature under the names in `owners`.
    fn add_prescribed(&mut self, owners: &[Option<&str>], flows: &[f64]) {
        for (owner, flow) in owners.iter().zip(flows) {
            if let Some(total) = owner.and_then(|name| self.prescribed.get_mut(name)) {
                *total += flow;
            }
        }
    }

    /// Adds `factor` times the entries of `other`.
    fn add_scaled(&mut self, factor: f64, other: &Self) {
        for (total, flows) in [
            (&mut self.prescribed, &other.prescribed),
            (&mut self.convection, &other.convection),
            (&mut self.fluxes, &other.fluxes),
            (&mut self.sources, &other.sources),
            (&mut self.interfaces, &other.interfaces),
            (&mut self.radiation, &other.radiation),
        ] {
            for (name, flow) in flows {
                *total.entry(name.clone()).or_default() += factor * flow;
            }
        }
    }

    fn flows(&self) -> impl Iterator<Item = f64> + '_ {
        [&self.prescribed, &self.convection, &self.radiation, &self.fluxes, &self.sources]
            .into_iter()
            .flat_map(|m| m.values())
            .copied()
    }
}

impl std::fmt::Debug for SteadyConduction<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SteadyConduction").field("solver", &self.solver_name).finish_non_exhaustive()
    }
}

impl<'a> SteadyConduction<'a> {
    /// Checks the model, assembles the matrix and factorizes it.
    ///
    /// # Errors
    /// If a name is not in the mesh, a region has no conductivity, a value is not valid, nothing holds the temperature of a part, or the matrix cannot be factorized.
    pub fn new(
        mesh: &'a Mesh,
        model: &ConductionModel,
        solver: &dyn LinearSolver,
    ) -> Result<Self, ThermalError> {
        let system = System::new(mesh, model, None)?;
        check_connected(&system, &model.prescribed)?;
        let reduced = system.elimination.reduce_matrix(&system.matrix);
        let analysis = system.analyse(&reduced, solver)?;
        let solver_name = analysis.name();
        let solver = match system.is_linear() {
            true => SteadySolver::Linear(analysis.factorize(reduced)?),
            false => SteadySolver::Newton(analysis),
        };
        Ok(Self { system, solver, solver_name })
    }

    /// [Name](Analysis::name) of the linear solver, which may have been chosen for this problem.
    pub fn solver_name(&self) -> &'static str {
        self.solver_name
    }

    /// Names and view factors of the enclosures.
    pub fn view_factors(&self) -> impl Iterator<Item = (&str, &ViewFactors)> {
        self.system.view_factors()
    }

    /// Solves one load case. With radiation or a conductivity that depends on the temperature, this takes a few steps of Newton's method, each with a factorization of its own.
    ///
    /// # Errors
    /// If the names are not those of the model, a value is not valid, two prescribed temperatures contradict each other, or the solution is not accurate. With radiation also
    /// if a temperature falls below absolute zero. With a table of the conductivity, a solution outside it is an error. Newton's method may not converge if the conductivity changes about tenfold or more within a few kelvin.
    pub fn solve(&self, loads: &ThermalLoads<'_>) -> Result<SteadyTemperature, ThermalError> {
        self.system.check_names(loads)?;
        match &self.solver {
            SteadySolver::Linear(factorization) => {
                let [low, high] = self.system.given_temperatures(loads)?;
                let case = Case { loads, reference: low.midpoint(high), is_change: false };
                self.solve_linear(case, factorization.as_ref())
            }
            SteadySolver::Newton(analysis) => self.system.solve_nonlinear(loads, analysis.as_ref()),
        }
    }

    fn solve_linear(
        &self,
        case: Case<'_>,
        factorization: &dyn Factorization,
    ) -> Result<SteadyTemperature, ThermalError> {
        let System { matrix, elimination, .. } = &self.system;
        let (load, mut heat) = self.system.load(case, Instant::Steady)?;
        let (values, owners) = self.system.prescribed_values(case, Instant::Steady)?;
        let solution = factorization.solve(&elimination.reduce_load(matrix, &load, &values))?;
        let mut temperature = elimination.expand(&solution.values, &values);
        heat.add_reactions(&owners, &self.system, &residual(matrix, &load, &temperature));
        self.system.add_exchange(case, Instant::Steady, &temperature, &mut heat)?;
        temperature.iter_mut().for_each(|value| *value += case.reference);
        if !case.is_change {
            self.system.check_result(&temperature, 0.0, &heat)?;
        }
        Ok(SteadyTemperature {
            values: temperature,
            heat,
            backward_error: solution.backward_error,
            corrections: Vec::new(),
        })
    }

    /// Change of the solution of `loads` in proportion to a small change of the load, given as a load case with the quantities per unit
    /// of the change: temperatures, ambient temperatures and surroundings in K, fluxes in W/m² and sources in W/m³. Every name of
    /// the model must have a value, which can be zero or negative.
    ///
    /// `state` is the temperature in K at every node of the mesh that solves `loads`, such as [`SteadyTemperature::values`]. If the equations are linear, the response does not depend on it. Otherwise it is the derivative at this
    /// state, with `∫ 4 ε σ T³ N N dA` as the conductance to the surroundings and with the change of the conductivity.
    ///
    /// # Errors
    /// Those of [`solve`](Self::solve), and [`ThermalError::StateSize`] if the state does not fit the mesh.
    pub fn respond(
        &self,
        loads: &ThermalLoads<'_>,
        state: &[f64],
        change: &ThermalLoads<'_>,
    ) -> Result<TemperatureChange, ThermalError> {
        self.system.check_names(loads)?;
        self.system.check_names(change)?;
        let (expected, found) = (self.system.mesh.nodes().len(), state.len());
        if found != expected {
            return Err(ThermalError::StateSize { expected, found });
        }
        match &self.solver {
            SteadySolver::Linear(factorization) => {
                let case = Case { loads: change, reference: 0.0, is_change: true };
                let SteadyTemperature { values, heat, backward_error, .. } =
                    self.solve_linear(case, factorization.as_ref())?;
                Ok(TemperatureChange { values, heat, backward_error })
            }
            SteadySolver::Newton(analysis) => self.system.respond(loads, state, change, analysis.as_ref()),
        }
    }
}

impl<'a> System<'a> {
    /// Checks the model and assembles the matrix.
    fn new(
        mesh: &'a Mesh,
        model: &ConductionModel,
        capacities: Option<&BTreeMap<String, HeatCapacity>>,
    ) -> Result<Self, ThermalError> {
        for name in model.conductivities.keys().chain(capacities.into_iter().flatten().map(|(name, _)| name))
        {
            mesh.find_region(name)?;
        }
        let conductivity = |region: &Region| match model.conductivities.get(region.name()) {
            Some(conductivity) => Ok(conductivity.tensors().clone()),
            None => Err(ThermalError::MissingConductivity(region.name().into())),
        };
        let conductivities = mesh.regions().iter().map(conductivity).collect::<Result<Vec<_>, _>>()?;

        let capacity = |capacities: &BTreeMap<String, HeatCapacity>, region: &Region| {
            let capacity = capacities.get(region.name()).map(|capacity| capacity.values().clone());
            capacity.ok_or_else(|| ThermalError::Capacity(region.name().into()))
        };
        let capacities = match capacities {
            Some(all) => {
                mesh.regions().iter().map(|region| capacity(all, region)).collect::<Result<Vec<_>, _>>()?
            }
            None => Vec::new(),
        };

        let mut films = BTreeMap::new();
        for (name, &value) in &model.film_coefficients {
            let surface = mesh.find_surface(name)?;
            if !(value > 0.0 && value.is_finite()) {
                return Err(ThermalError::FilmCoefficient { name: name.clone(), value });
            }
            if surface.facets().iter().any(|facet| facet.opposite.is_some()) {
                return Err(ThermalError::InternalSurface(name.clone()));
            }
            check_untied(mesh, surface)?;
            films.insert(name.clone(), (surface, value));
        }
        let mut radiators = BTreeMap::new();
        for (name, &value) in &model.emissivities {
            let surface = mesh.find_surface(name)?;
            if !(value > 0.0 && value <= 1.0) {
                return Err(ThermalError::Emissivity { name: name.clone(), value });
            }
            if surface.facets().iter().any(|facet| facet.opposite.is_some()) {
                return Err(ThermalError::InternalRadiation(name.clone()));
            }
            check_untied(mesh, surface)?;
            radiators.insert(name.clone(), (surface, value));
        }
        let cavities = cavities(mesh, model, &radiators)?;
        let (mut interfaces, mut joints) = (BTreeMap::new(), BTreeMap::new());
        for (name, &value) in &model.conductances {
            if !(value >= 0.0 && value.is_finite()) {
                return Err(ThermalError::Conductance { name: name.clone(), value });
            }
            if let Some(tie) = mesh.tie(name) {
                joints.insert(name.clone(), (tie, value));
                continue;
            }
            let surface = mesh.find_surface(name)?;
            if !mesh.is_split(surface) {
                return Err(ThermalError::NotSplit(name.clone()));
            }
            interfaces.insert(name.clone(), (surface, value));
        }
        let mut names = HashMap::new();
        for (name, (surface, _)) in &interfaces {
            for facet in surface.facets() {
                let face = |face: Face| (face.element, face.local);
                // Two surfaces can list the sides of a face inside one region in different order.
                let key = facet.opposite.map_or(face(facet.face), |other| face(other).min(face(facet.face)));
                if let Some(first) = names.insert(key, name)
                    && first != name
                {
                    let (first, second) = (first.clone(), name.clone());
                    return Err(ThermalError::OverlappingInterfaces { first, second });
                }
            }
        }
        let mut split = mesh.surfaces().iter().filter(|surface| mesh.is_split(surface));
        if let Some(surface) = split.find(|surface| !interfaces.contains_key(surface.name())) {
            return Err(ThermalError::MissingConductance(surface.name().into()));
        }
        let mut prescribed = BTreeMap::new();
        for name in &model.prescribed {
            prescribed.insert(name.clone(), mesh.named_nodes(name)?);
        }

        let constant = |table: &Table<3, 3>| table.as_constant().unwrap_or_default();
        let (constant, variable): (Vec<_>, _) =
            (conductivities.iter().map(constant).collect(), Variable::new(mesh, conductivities, capacities));
        let matrix = match mesh.elements() {
            Elements::Tet4(elements) => assemble::<Tet4, Tri3, 4, 3, 6>(
                mesh,
                elements,
                &TET_1,
                &constant,
                &films,
                &interfaces,
                &joints,
            ),
            Elements::Tet10(elements) => assemble::<Tet10, Tri6, 10, 6, 12>(
                mesh,
                elements,
                &TET_4,
                &constant,
                &films,
                &interfaces,
                &joints,
            ),
        };
        let all: BTreeSet<_> = prescribed.values().flatten().copied().collect();
        let (mut bonded, mut conditions, mut bonds) = (Vec::new(), Vec::new(), Vec::new());
        for tie in mesh.ties().iter().filter(|tie| !joints.contains_key(tie.name())) {
            let is_prescribed = |node: usize| all.contains(&node);
            let weights = tie.weights.without(mesh.nodes(), is_prescribed, is_prescribed);
            let weights = weights.ok_or_else(|| ThermalError::Tie(tie.too_coarse()))?;
            bonded.push(tie.name().to_owned());
            conditions.push(Conditions::of_values(&weights));
            bonds.push((tie, weights));
        }
        let owners: Vec<_> = (0..mesh.nodes().len()).collect();
        let entities = corners_and_middles(mesh, &owners);
        let follows = |weights: &Weights| weights.multipliers.iter().map(|m| m.pivot.is_some()).collect();
        let bonds = bonds.iter().map(|(tie, weights)| (*tie, weights, follows(weights)));
        let slow_changes = SlowChanges::new(mesh, &owners, &entities, bonds);
        let all: Vec<_> = all.into_iter().collect();
        let elimination = Elimination::new(matrix.size(), &all, conditions);
        Ok(Self {
            mesh,
            films,
            radiators,
            cavities,
            interfaces,
            joints,
            bonded,
            prescribed,
            variable,
            matrix,
            elimination,
            slow_changes,
        })
    }

    /// Whether one matrix serves all temperatures.
    fn is_linear(&self) -> bool {
        !self.radiates() && self.variable.is_empty()
    }

    /// Whether heat flows depend on the fourth power of the temperature.
    fn radiates(&self) -> bool {
        !(self.radiators.is_empty() && self.cavities.is_empty())
    }

    /// Whether the derivative of the equations is symmetric.
    fn view_factors(&self) -> impl Iterator<Item = (&str, &ViewFactors)> {
        self.cavities.iter().map(|(name, cavity)| (name.as_str(), cavity.factors()))
    }

    fn is_symmetric(&self) -> bool {
        self.variable.is_empty() && self.cavities.is_empty()
    }

    /// Prepares the solver for `reduced`, the free part of a matrix with the pattern of [`matrix`](Self::matrix).
    fn analyse(
        &self,
        reduced: &SymmetricMatrix,
        solver: &dyn LinearSolver,
    ) -> Result<Box<dyn Analysis>, ThermalError> {
        let free = self.elimination.free();
        let unknowns: Vec<_> = free.iter().map(|&entity| Unknown { entity, component: 0 }).collect();
        let mut structure = Structure::new(&unknowns, self.mesh.nodes());
        let mut entities = Vec::new();
        if self.slow_changes != SlowChanges::default() {
            let owners: Vec<_> = (0..self.mesh.nodes().len()).collect();
            entities = corners_and_middles(self.mesh, &owners);
            (structure.means, structure.coupled) =
                (self.slow_changes.means.clone(), self.slow_changes.coupled.clone());
        }
        structure.entities = &entities;
        Ok(solver.analyse(reduced, &structure)?)
    }

    fn check_names(&self, loads: &ThermalLoads<'_>) -> Result<(), ThermalError> {
        check_names("temperature", self.prescribed.keys(), &loads.temperatures)?;
        check_names("ambient temperature", self.films.keys(), &loads.ambient)?;
        let open = self.cavities.iter().filter(|(_, cavity)| cavity.is_open).map(|(name, _)| name);
        let names = self.radiators.keys().chain(open);
        check_names("temperature of the surroundings", names, &loads.surroundings)
    }

    /// Checks that no prescribed temperature given as a function jumps by more than `tolerance` in K between two times.
    /// Tables are checked beforehand.
    fn check_continuous(
        &self,
        loads: &ThermalLoads<'_>,
        [start, end]: [f64; 2],
        tolerance: f64,
    ) -> Result<(), ThermalError> {
        for (name, nodes) in &self.prescribed {
            let Value::History(function) = &loads.temperatures[name] else { continue };
            for &node in nodes {
                let value = |time| function(self.mesh.nodes()[node], time);
                if let Some(time) = find_jump(value, start, end, tolerance) {
                    // A jump to an invalid value is reported as such.
                    let position = self.mesh.nodes()[node];
                    loads.temperatures[name].temperature_at(
                        "temperature",
                        name,
                        position,
                        Instant::At(time),
                    )?;
                    return Err(ThermalError::Jump { quantity: "temperature", name: name.clone(), time });
                }
            }
        }
        Ok(())
    }

    /// Zero for every name that has a heat flow.
    fn no_heat(&self, loads: &ThermalLoads<'_>) -> HeatBalance {
        fn zeros<'n>(names: impl Iterator<Item = &'n String>) -> BTreeMap<String, f64> {
            names.map(|name| (name.clone(), 0.0)).collect()
        }
        let enclosed = self.cavities.values().flat_map(Cavity::surfaces).map(|surface| &surface.name);
        HeatBalance {
            prescribed: zeros(self.prescribed.keys()),
            convection: zeros(self.films.keys()),
            radiation: zeros(self.radiators.keys().chain(enclosed)),
            fluxes: zeros(loads.fluxes.keys()),
            sources: zeros(loads.sources.keys()),
            interfaces: self
                .mesh
                .ties()
                .iter()
                .map(Tie::name)
                .chain(self.interfaces.keys().map(String::as_str))
                .map(|name| (name.to_owned(), 0.0))
                .collect(),
        }
    }

    /// Lowest and highest temperature that a steady load case prescribes or surrounds the body with.
    ///
    /// Calculations count from their middle. Only differences of temperature drive heat. Relative to a value close to the solution,
    /// rounding errors of `K T` follow these differences; relative to absolute zero, they would be the same for a difference of
    /// 100 K and of 0.01 K.
    fn given_temperatures(&self, loads: &ThermalLoads<'_>) -> Result<[f64; 2], ThermalError> {
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut include = |value: f64| (low, high) = (low.min(value), high.max(value));
        for (name, value) in &loads.temperatures {
            for &node in &self.prescribed[name] {
                include(value.temperature_at(
                    "temperature",
                    name,
                    self.mesh.nodes()[node],
                    Instant::Steady,
                )?);
            }
        }
        for (name, value) in &loads.ambient {
            integrate_surface(self.mesh, self.films[name].0, |point| {
                include(value.temperature_at(
                    "ambient temperature",
                    name,
                    point.position,
                    Instant::Steady,
                )?);
                Ok(())
            })?;
        }
        self.at_surroundings(loads, |name, value, at| {
            include(value.temperature_at("temperature of the surroundings", name, at, Instant::Steady)?);
            Ok(())
        })?;
        // Every part of a valid model has at least one of them.
        Ok(if low <= high { [low, high] } else { [0.0, 0.0] })
    }

    /// Load vector, and the heat flows that do not depend on the temperature. The others are zero.
    fn load(&self, case: Case<'_>, time: Instant) -> Result<(Vec<f64>, HeatBalance), ThermalError> {
        let loads = case.loads;
        let mut heat = self.no_heat(loads);
        let mut load = vec![0.0; self.mesh.nodes().len()];
        for (name, value) in &loads.sources {
            let region = self.mesh.find_region(name)?;
            let mut total = 0.0;
            integrate_region(self.mesh, region, |point| {
                let source = value.at("heat source", name, point.position, time)? * point.measure;
                total += source;
                point.add_to(&mut load, source);
                Ok(())
            })?;
            heat.sources.insert(name.clone(), total);
        }
        for (name, value) in &loads.fluxes {
            let surface = self.mesh.find_surface(name)?;
            // The faces can also belong to a split surface of another name.
            if surface.facets().iter().any(|&facet| self.mesh.is_open(facet)) {
                return Err(ThermalError::FluxAtInterface(name.clone()));
            }
            check_untied(self.mesh, surface)?;
            let mut total = 0.0;
            integrate_surface(self.mesh, surface, |point| {
                let flow = value.at("heat flux", name, point.position, time)? * point.measure;
                total += flow;
                point.add_to(&mut load, flow);
                Ok(())
            })?;
            heat.fluxes.insert(name.clone(), total);
        }
        for (name, value) in &loads.ambient {
            let (surface, film) = self.films[name];
            integrate_surface(self.mesh, surface, |point| {
                let ambient = case.temperature("ambient temperature", name, value, point.position, time)?;
                point.add_to(&mut load, film * ambient * point.measure);
                Ok(())
            })?;
        }
        Ok((load, heat))
    }

    /// Adds the heat flows that depend on the temperature: through surfaces with convection and through interfaces.
    fn add_exchange(
        &self,
        case: Case<'_>,
        time: Instant,
        temperature: &[f64],
        heat: &mut HeatBalance,
    ) -> Result<(), ThermalError> {
        for (name, value) in &case.loads.ambient {
            let (surface, film) = self.films[name];
            let mut total = 0.0;
            integrate_surface(self.mesh, surface, |point| {
                let ambient = case.temperature("ambient temperature", name, value, point.position, time)?;
                total += film * (ambient - point.interpolate(temperature)) * point.measure;
                Ok(())
            })?;
            *heat.convection.entry(name.clone()).or_default() += total;
        }
        for (name, &(surface, conductance)) in &self.interfaces {
            let mut total = 0.0;
            for facet in surface.facets() {
                // Where several parts meet, a node has other partners on the next facet.
                let partners = self.mesh.opposite_nodes(*facet).unwrap_or_default();
                integrate_facets(self.mesh, std::slice::from_ref(facet), |point| {
                    let opposite = Point { nodes: &partners, ..point };
                    let jump = point.interpolate(temperature) - opposite.interpolate(temperature);
                    total += conductance * jump * point.measure;
                    Ok(())
                })?;
            }
            *heat.interfaces.entry(name.clone()).or_default() += total;
        }
        for (name, &(tie, conductance)) in &self.joints {
            let jump = |pair: &Pair, point: &TiePoint| {
                let values = [0, 1].map(|side| {
                    let nodes = self.mesh.face_nodes(pair.faces[side]);
                    nodes.zip(face_shape(self.mesh, point.xi[side])).map(|(node, n)| n * temperature[node])
                });
                let [dependent, independent] = values.map(Iterator::sum::<f64>);
                (dependent - independent) * point.measure
            };
            let total: f64 =
                tie.pairs.iter().flat_map(|pair| pair.points.iter().map(|p| jump(pair, p))).sum();
            *heat.interfaces.entry(name.clone()).or_default() += conductance * total;
        }
        Ok(())
    }

    /// Checks that all temperatures, given relative to `reference`, are above absolute zero and inside the tables of the properties, and that no number has overflowed.
    fn check_result(
        &self,
        temperature: &[f64],
        reference: f64,
        heat: &HeatBalance,
    ) -> Result<(), ThermalError> {
        if !temperature.iter().copied().chain(heat.flows()).all(f64::is_finite) {
            return Err(SolveError::NotFinite("the solution").into());
        }
        self.check_temperatures(temperature, reference)
    }

    /// Checks that all temperatures, given relative to `reference`, are above absolute zero and inside the tables of the properties.
    fn check_temperatures(&self, temperature: &[f64], reference: f64) -> Result<(), ThermalError> {
        let lowest = temperature.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1));
        match lowest {
            Some((node, &lowest)) if lowest + reference <= 0.0 => Err(ThermalError::BelowAbsoluteZero {
                temperature: lowest + reference,
                at: self.mesh.nodes()[node],
            }),
            _ => self.check_tables(temperature, reference),
        }
    }

    /// Prescribed temperature of every node, zero for free ones, and the name that prescribes it.
    fn prescribed_values(
        &self,
        case: Case<'_>,
        time: Instant,
    ) -> Result<(Vec<f64>, Vec<Option<&str>>), ThermalError> {
        let mut values = vec![0.0; self.mesh.nodes().len()];
        let mut owners: Vec<Option<&str>> = vec![None; values.len()];
        // Difference between two values of one node, with the names that give them.
        let mut differences = Vec::new();
        for (name, nodes) in &self.prescribed {
            for &node in nodes {
                let position = self.mesh.nodes()[node];
                let value = &case.loads.temperatures[name];
                let value = case.temperature("temperature", name, value, position, time)?;
                match owners[node] {
                    None => (values[node], owners[node]) = (value, Some(name.as_str())),
                    Some(first) if values[node] != value => {
                        differences.push(((values[node] - value).abs(), value, node, first, name));
                    }
                    Some(_) => {}
                }
            }
        }
        // Functions may differ in the last digits where they should agree. A change can pass through zero, where only the size of
        // the other changes tells what the last digits are.
        let largest = values.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
        for (difference, value, node, first, second) in differences {
            let scale = if case.is_change { largest } else { value + case.reference };
            if difference > 1e-9 * scale {
                let node = self.mesh.node_tags()[node];
                let (first, second) = (first.into(), second.clone());
                return Err(ThermalError::ConflictingTemperatures { first, second, node });
            }
        }
        Ok((values, owners))
    }
}

impl Value<'_> {
    fn at(
        &self,
        quantity: &'static str,
        name: &str,
        at: [f64; 3],
        time: Instant,
    ) -> Result<f64, ThermalError> {
        self.checked(quantity, name, at, time, f64::is_finite)
    }

    /// Absolute temperatures are positive; zero or less suggests a value in °C.
    fn temperature_at(
        &self,
        quantity: &'static str,
        name: &str,
        at: [f64; 3],
        time: Instant,
    ) -> Result<f64, ThermalError> {
        self.checked(quantity, name, at, time, |value| value > 0.0 && value.is_finite())
    }

    fn checked(
        &self,
        quantity: &'static str,
        name: &str,
        at: [f64; 3],
        time: Instant,
        is_valid: impl Fn(f64) -> bool,
    ) -> Result<f64, ThermalError> {
        let value = match (self, time) {
            (Self::Uniform(value), _) => *value,
            (Self::Function(function), _) => function(at),
            (Self::Table(_) | Self::History(_), Instant::Steady) => {
                return Err(ThermalError::TimeDependent { quantity, name: name.into() });
            }
            (Self::Table(pairs), _) => interpolate_table(pairs, time),
            (Self::History(function), Instant::At(time)) => function(at, time),
            (Self::History(function), Instant::Before { time, distance }) => {
                beside_jump(|step| function(at, time - step), distance)
            }
            (Self::History(function), Instant::After { time, distance }) => {
                beside_jump(|step| function(at, time + step), distance)
            }
        };
        if is_valid(value) {
            Ok(value)
        } else {
            Err(ThermalError::InvalidValue { quantity, name: name.into(), value, at })
        }
    }
}

/// Value of a function on one side of a jump, extrapolated from its values one, two and three times `distance` away.
///
/// Reading at the jump itself would leave the side to chance, because functions round the time, for example in a
/// conversion to other units. The extrapolation makes the result exact for functions that are linear in time.
fn beside_jump(value: impl Fn(f64) -> f64, distance: f64) -> f64 {
    let [first, second, third] = [1.0, 2.0, 3.0].map(|factor| value(factor * distance));
    if (first - second).abs() > 2.0 * (second - third).abs() {
        // The jump lies between the first two values, so only the others are on this side.
        3.0 * second - 2.0 * third
    } else {
        2.0 * first - second
    }
}

/// Time between `start` and `end` at which a function jumps by more than `tolerance`, found by bisection.
///
/// Of the two halves, the one that is less straight is searched further. A smooth function becomes straight and its change
/// goes to zero, while a jump keeps its size. Two jumps that cancel, and small ones in a strongly curved course, can escape.
fn find_jump(value: impl Fn(f64) -> f64, mut start: f64, mut end: f64, tolerance: f64) -> Option<f64> {
    let [mut first, mut middle, mut last] = [start, start + (end - start) / 2.0, end].map(&value);
    if (middle - first).abs() <= tolerance && (last - middle).abs() <= tolerance {
        return None;
    }
    loop {
        let centre = start + (end - start) / 2.0;
        if centre <= start || centre >= end {
            return ((last - first).abs() > tolerance).then_some(end);
        }
        let [left, right] = [(start, centre), (centre, end)].map(|(a, b)| value(a + (b - a) / 2.0));
        let [bend_left, bend_right] =
            [(first, left, middle), (middle, right, last)].map(|(a, m, b)| (m - (a + b) / 2.0).abs());
        if bend_left >= bend_right {
            (end, last, middle) = (centre, middle, left);
        } else {
            (start, first, middle) = (centre, middle, right);
        }
    }
}

/// Distance between the numbers next to `time`.
fn time_resolution(time: f64) -> f64 {
    time.next_up() - time
}

/// Whether times differ only by rounding. The shortest automatic steps are not longer than this, so they separate all other
/// times, except close to time 0 in long intervals.
fn is_same_time(a: f64, b: f64) -> bool {
    (a - b).abs() <= 64.0 * time_resolution(a.max(b))
}

/// Value of a table, NaN if it is empty. [`move_to_ends`] has removed rounding from the times of jumps.
fn interpolate_table(pairs: &[(f64, f64)], time: Instant) -> f64 {
    // `next` is the first pair that is not yet over, so the pairs around it have different times.
    let (time, next) = match time {
        Instant::Steady => return f64::NAN,
        Instant::At(time) | Instant::Before { time, .. } => {
            (time, pairs.partition_point(|pair| pair.0 < time))
        }
        Instant::After { time, .. } => (time, pairs.partition_point(|pair| pair.0 <= time)),
    };
    match (next.checked_sub(1).map(|last| pairs[last]), pairs.get(next)) {
        (Some((t0, v0)), Some(&(t1, v1))) => v0 + (v1 - v0) * ((time - t0) / (t1 - t0)),
        (Some((_, value)), None) | (None, Some(&(_, value))) => value,
        (None, None) => f64::NAN,
    }
}

/// Checks that a load case has values for exactly the names of the model.
fn check_names<'n>(
    quantity: &'static str,
    model: impl Iterator<Item = &'n String>,
    case: &BTreeMap<String, Value<'_>>,
) -> Result<(), ThermalError> {
    let model: BTreeSet<_> = model.collect();
    let mismatch = |name: &String, problem| ThermalError::Mismatch { quantity, name: name.clone(), problem };
    if let Some(name) = model.iter().find(|name| !case.contains_key(**name)) {
        return Err(mismatch(name, "missing in the load case"));
    }
    match case.keys().find(|name| !model.contains(name)) {
        Some(name) => Err(mismatch(name, "not part of the model")),
        None => Ok(()),
    }
}

/// Checks that every part of the mesh exchanges heat with a known temperature.
///
/// A part consists of elements joined by faces. A common edge or node has no area to conduct heat: the
/// temperature it would give depends on the mesh. For the same reason, a surface holds only the parts that have a
/// face on it, while a node set is an explicit choice and holds every part at its nodes.
fn check_connected(
    System { mesh, films, radiators, cavities, interfaces, joints, .. }: &System<'_>,
    prescribed: &BTreeSet<String>,
) -> Result<(), ThermalError> {
    let elements = mesh.elements();
    // Each element points to another one of its part, and the representative to itself.
    let mut parent: Vec<usize> = (0..elements.len()).collect();
    fn representative(parent: &mut [usize], mut element: usize) -> usize {
        while parent[element] != element {
            parent[element] = parent[parent[element]];
            element = parent[element];
        }
        element
    }
    let mut open_faces = HashMap::new();
    for element in 0..elements.len() {
        for local in 0..TET4_FACES.len() {
            // The corners come first and identify the face.
            let mut corners = [0; 3];
            corners.iter_mut().zip(mesh.face_nodes(Face { element, local })).for_each(|(c, node)| *c = node);
            corners.sort_unstable();
            match open_faces.remove(&corners) {
                None => {
                    open_faces.insert(corners, element);
                }
                Some(neighbour) => {
                    let [a, b] = [element, neighbour].map(|e| representative(&mut parent, e));
                    parent[a] = b;
                }
            }
        }
    }
    let conducting = interfaces.values().filter(|(_, conductance)| *conductance > 0.0);
    for facet in conducting.flat_map(|(surface, _)| surface.facets()) {
        let Some(opposite) = facet.opposite else { continue };
        let [a, b] = [facet.face, opposite].map(|face| representative(&mut parent, face.element));
        parent[a] = b;
    }
    let insulates = |tie: &&Tie| joints.get(tie.name()).is_some_and(|(_, conductance)| *conductance == 0.0);
    for pair in mesh.ties().iter().filter(|tie| !insulates(tie)).flat_map(|tie| &tie.pairs) {
        let [a, b] = pair.faces.map(|face| representative(&mut parent, face.element));
        parent[a] = b;
    }
    let mut is_held = vec![false; elements.len()];
    let parts_of = |parent: &mut [usize], cavity: &Cavity<'_>| -> Vec<usize> {
        cavity.facets().iter().map(|facet| representative(parent, facet.face.element)).collect()
    };
    for cavity in cavities.values() {
        let parts = parts_of(&mut parent, cavity);
        for pair in cavity.connected(&parts) {
            let [a, b] = pair.map(|part| representative(&mut parent, part));
            parent[a] = b;
        }
    }
    // Once all parts are joined, because a view of the surroundings holds everything that sees the part with it.
    for cavity in cavities.values() {
        let parts = parts_of(&mut parent, cavity);
        cavity.held(&parts).into_iter().for_each(|part| is_held[part] = true);
    }
    let prescribed_surfaces = prescribed.iter().filter_map(|name| mesh.surface(name));
    let exchanging = films.values().chain(radiators.values()).map(|(surface, _)| *surface);
    for facet in exchanging.chain(prescribed_surfaces).flat_map(|s| s.facets()) {
        for face in [Some(facet.face), facet.opposite].into_iter().flatten() {
            is_held[representative(&mut parent, face.element)] = true;
        }
    }
    let mut has_temperature = vec![false; mesh.nodes().len()];
    for set in prescribed.iter().filter_map(|name| mesh.node_set(name)) {
        set.nodes().iter().for_each(|&node| has_temperature[node] = true);
    }
    for element in 0..elements.len() {
        if elements.nodes(element).iter().any(|&node| has_temperature[node]) {
            is_held[representative(&mut parent, element)] = true;
        }
    }
    match (0..elements.len()).find(|&element| !is_held[representative(&mut parent, element)]) {
        None => Ok(()),
        Some(element) => {
            let region = &mesh.regions()[mesh.element_regions()[element]];
            Err(ThermalError::Floating(region.name().into()))
        }
    }
}

/// Shape functions of the faces of the mesh, as many as they have nodes.
fn face_shape(mesh: &Mesh, xi: [f64; 2]) -> impl Iterator<Item = f64> {
    let mut shape = [0.0; 6];
    let count = match mesh.elements() {
        Elements::Tet4(_) => {
            shape[..3].copy_from_slice(&Tri3::values(xi));
            3
        }
        Elements::Tet10(_) => {
            shape = Tri6::values(xi);
            6
        }
    };
    shape.into_iter().take(count)
}

/// Enclosures of a model. None of their faces radiates a second time.
fn cavities<'a>(
    mesh: &'a Mesh,
    model: &ConductionModel,
    radiators: &BTreeMap<String, (&'a Surface, f64)>,
) -> Result<BTreeMap<String, Cavity<'a>>, ThermalError> {
    let mut owners = HashMap::new();
    for (name, (surface, _)) in radiators {
        owners.extend(surface.facets().iter().map(|facet| ((facet.face.element, facet.face.local), name)));
    }
    let mut cavities = BTreeMap::new();
    for (name, enclosure) in &model.enclosures {
        if enclosure.is_open && radiators.contains_key(name) {
            return Err(ThermalError::AmbiguousSurroundings(name.clone()));
        }
        let cavity = Cavity::new(mesh, name, enclosure)?;
        for part in enclosure.emissivities.keys() {
            for facet in mesh.find_surface(part)?.facets() {
                if let Some(other) = owners.insert((facet.face.element, facet.face.local), part) {
                    return Err(ThermalError::RadiatesTwice { first: part.clone(), second: other.clone() });
                }
            }
        }
        cavities.insert(name.clone(), cavity);
    }
    Ok(cavities)
}

/// A condition on a surface would also act on the part of it that the other side of a tie covers.
fn check_untied(mesh: &Mesh, surface: &Surface) -> Result<(), ThermalError> {
    match mesh.tie_at(surface) {
        Some(tie) => Err(ThermalError::TiedSurface { name: surface.name().into(), tie: tie.name().into() }),
        None => Ok(()),
    }
}

/// Assembles `∫ ∇N·k∇N dV + ∫ h N N dA` for volume elements `V` with faces `S`, and for interfaces `∫ h_c ΔN ΔN dA` with
/// the jump `ΔN`, which is `N` on the first side and `-N` on the other one. `NI` is twice `NS`. `joints` are interfaces between faces that do not match.
fn assemble<V, S, const NV: usize, const NS: usize, const NI: usize>(
    mesh: &Mesh,
    elements: &[[usize; NV]],
    rule: &QuadratureRule<3>,
    conductivities: &[[[f64; 3]; 3]],
    films: &BTreeMap<String, (&Surface, f64)>,
    interfaces: &BTreeMap<String, (&Surface, f64)>,
    joints: &BTreeMap<String, (&Tie, f64)>,
) -> SymmetricMatrix
where
    V: ReferenceElement<3, NV>,
    S: ReferenceElement<2, NS>,
{
    let interfaces: Vec<(Vec<[usize; NI]>, f64)> = interfaces
        .values()
        .map(|&(surface, conductance)| {
            (surface.facets().iter().map(|&f| both_sides(mesh, f)).collect(), conductance)
        })
        .collect();
    let joints: Vec<(Vec<[usize; NI]>, &Tie, f64)> = joints
        .values()
        .map(|&(tie, conductance)| {
            let nodes = |pair: &Pair| {
                let sides = pair.faces.map(|face| face_array::<NS>(mesh, face));
                std::array::from_fn(|a| sides[a / NS][a % NS])
            };
            (tie.pairs.iter().map(nodes).collect(), tie, conductance)
        })
        .collect();
    let groups = elements.iter().map(|nodes| &nodes[..]);
    let pairs = interfaces.iter().map(|(facets, _)| facets).chain(joints.iter().map(|(pairs, ..)| pairs));
    let groups = groups.chain(pairs.flatten().map(|nodes| &nodes[..]));
    let mut matrix = SymmetricMatrix::with_pattern(mesh.nodes().len(), groups);
    let conduction = |element: usize| {
        let x = elements[element].map(|node| mesh.nodes()[node]);
        let k = conductivities[mesh.element_regions()[element]];
        let mut local = [[0.0; NV]; NV];
        for point in rule.points {
            // The mesh excludes elements without a valid mapping.
            let Ok(map) = map_volume::<V, NV>(&x, point.xi) else { return Ok([[f64::NAN; NV]; NV]) };
            let volume = map.determinant * point.weight;
            for (b, gradient) in map.gradients.iter().enumerate() {
                let flux: [f64; 3] = std::array::from_fn(|i| dot(k[i], *gradient) * volume);
                for a in 0..=b {
                    local[a][b] += dot(map.gradients[a], flux);
                }
            }
        }
        Ok::<_, std::convert::Infallible>(local)
    };
    let Ok(()) = matrix.add(elements, conduction);
    for (surface, film) in films.values() {
        let faces: Vec<[usize; NS]> =
            surface.facets().iter().map(|facet| face_array(mesh, facet.face)).collect();
        let convection = |face: usize| {
            let x = faces[face].map(|node| mesh.nodes()[node]);
            let mut local = [[0.0; NS]; NS];
            for point in TRI_7.points {
                let shape = S::values(point.xi);
                let weight = film * length(map_surface::<S, NS>(&x, point.xi).area_vector) * point.weight;
                for b in 0..NS {
                    for a in 0..=b {
                        local[a][b] += weight * shape[a] * shape[b];
                    }
                }
            }
            Ok::<_, std::convert::Infallible>(local)
        };
        let Ok(()) = matrix.add(&faces, convection);
    }
    for (facets, conductance) in &interfaces {
        let exchange = |facet: usize| {
            let x: [_; NS] = std::array::from_fn(|a| mesh.nodes()[facets[facet][a]]);
            let mut local = [[0.0; NI]; NI];
            for point in TRI_7.points {
                let shape = S::values(point.xi);
                let jump: [f64; NI] = std::array::from_fn(|a| if a < NS { shape[a] } else { -shape[a - NS] });
                let area = length(map_surface::<S, NS>(&x, point.xi).area_vector) * point.weight;
                for b in 0..NI {
                    for a in 0..=b {
                        local[a][b] += conductance * area * jump[a] * jump[b];
                    }
                }
            }
            Ok::<_, std::convert::Infallible>(local)
        };
        let Ok(()) = matrix.add(facets, exchange);
    }
    for (pairs, tie, conductance) in &joints {
        let exchange = |pair: usize| {
            let mut local = [[0.0; NI]; NI];
            for point in &tie.pairs[pair].points {
                let shapes = point.xi.map(S::values);
                let jump: [f64; NI] =
                    std::array::from_fn(|a| if a < NS { shapes[0][a] } else { -shapes[1][a - NS] });
                for b in 0..NI {
                    for a in 0..=b {
                        local[a][b] += conductance * point.measure * jump[a] * jump[b];
                    }
                }
            }
            Ok::<_, std::convert::Infallible>(local)
        };
        let Ok(()) = matrix.add(pairs, exchange);
    }
    matrix
}

/// Adds `∫ c N N dV`, where `capacities` holds `c = ρ c_p` of every region.
fn add_capacity<V: ReferenceElement<3, N>, const N: usize>(
    matrix: &mut SymmetricMatrix,
    mesh: &Mesh,
    elements: &[[usize; N]],
    rule: &QuadratureRule<3>,
    capacities: &[f64],
) {
    let capacity = |element: usize| {
        let x = elements[element].map(|node| mesh.nodes()[node]);
        let mut local = [[0.0; N]; N];
        for point in rule.points {
            let shape = V::values(point.xi);
            // The mesh excludes elements without a valid mapping.
            let determinant = map_volume::<V, N>(&x, point.xi).map_or(f64::NAN, |map| map.determinant);
            let weight = capacities[mesh.element_regions()[element]] * determinant * point.weight;
            for b in 0..N {
                for a in 0..=b {
                    local[a][b] += weight * shape[a] * shape[b];
                }
            }
        }
        Ok::<_, std::convert::Infallible>(local)
    };
    let Ok(()) = matrix.add(elements, capacity);
}

fn integrate_region(
    mesh: &Mesh,
    region: &Region,
    each: impl FnMut(Point<'_>) -> Result<(), ThermalError>,
) -> Result<(), ThermalError> {
    integrate::over_region(mesh, region, each)
}

fn integrate_surface(
    mesh: &Mesh,
    surface: &Surface,
    each: impl FnMut(Point<'_>) -> Result<(), ThermalError>,
) -> Result<(), ThermalError> {
    integrate_facets(mesh, surface.facets(), each)
}

/// Integrates over the first side of facets.
fn integrate_facets(
    mesh: &Mesh,
    facets: &[Facet],
    mut each: impl FnMut(Point<'_>) -> Result<(), ThermalError>,
) -> Result<(), ThermalError> {
    integrate::over_facets(mesh, facets, |point, _| each(point))
}

/// Nodes of the first side of an internal facet, then those of the other side in the same order.
fn both_sides<const N: usize>(mesh: &Mesh, facet: Facet) -> [usize; N] {
    let mut nodes = [0; N];
    let first = mesh.face_nodes(facet.face);
    let opposite = mesh.opposite_nodes(facet).unwrap_or_default();
    nodes.iter_mut().zip(first.chain(opposite)).for_each(|(slot, node)| *slot = node);
    nodes
}

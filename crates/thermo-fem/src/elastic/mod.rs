//! Linear elasticity of assemblies (book chapters "Governing equations" and "Thermo-elasticity").
//!
//! Displacements and strains are small. Stress is positive in tension, in Voigt order xx, yy, zz, yz, xz, xy.

mod bubble;
mod inertia;
mod joint;
mod motion;
mod properties;
mod seat;
mod support;
mod tie;

use std::collections::BTreeMap;

use crate::assembly::SymmetricMatrix;
use crate::constraint::{Elimination, residual};
use crate::element::quadrature::{QuadratureRule, TET_1, TET_4};
use crate::element::{ReferenceElement, Tet4, Tet10, map_volume};
use crate::integrate::{self, Point};
use crate::linsolve::{Analysis, Entity, Factorization, LinearSolver, SolveError, Structure, Unknown};
use crate::material::{Elasticity, Expansion};
use crate::mesh::{Elements, LookupError, Mesh, MeshError, Region, Surface, corners_and_middles};
use crate::thermal::Value;
use bubble::{BubbleMap, Eliminated};
pub use inertia::Acceleration;
use inertia::Inertia;
pub use joint::ElasticJoint;
use joint::Joints;
pub use motion::RigidMotion;
use properties::{Heat, Stiffnesses};
use support::{HeldNode, largest_displacement};
use tie::ElasticTies;

/// Everything that determines the matrix, and that all load cases share. Keys are names in the mesh.
///
/// Later versions may add fields. To be prepared, create it with `..Default::default()`.
#[derive(Debug, Clone, Default)]
pub struct ElasticModel {
    /// Elasticity of every region.
    pub elasticities: BTreeMap<String, Elasticity>,
    /// Density in kg/m³ of regions, needed only for gravity and [without supports](Elastostatics::unsupported).
    pub densities: BTreeMap<String, f64>,
    /// Thermal expansion of regions. Every region needs one if a load case has a temperature.
    pub expansions: BTreeMap<String, Expansion>,
    /// Absolute temperature in K at which a region is free of stress if nothing holds it. Every region needs one if a load case has a temperature.
    pub stress_free_temperatures: BTreeMap<String, f64>,
    /// Supported surfaces and node sets. A node with several names has the supports of all of them. To hold a face of a
    /// [nearly incompressible](Formulation::NearlyIncompressible) region, name its surface: a node set holds nothing between its nodes.
    pub supports: BTreeMap<String, Support>,
    /// Elements of regions. Those not listed are [standard](Formulation::Standard).
    pub formulations: BTreeMap<String, Formulation>,
    /// Surfaces at which the mesh is [split](Mesh::split) and whose sides can move against each other. The others are bonded, as if the mesh were not split there.
    ///
    /// Where a joint ends inside the body, both sides share the nodes at its edge. A support on a surface of one part holds only this side of a joint that it reaches. A node set contains the nodes of both sides, and a support on the joint itself holds both.
    pub joints: BTreeMap<String, ElasticJoint>,
}

/// How the elements of a region describe the displacement. See the book chapter "Nearly incompressible materials".
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Formulation {
    /// The shape functions of the element alone. Much too stiff if Poisson's ratio is close to 0.5.
    #[default]
    Standard,
    /// Quadratic tetrahedra with further unknowns at the centres of their faces and elements (bubbles), whose change of volume is projected onto linear functions.
    /// As accurate for materials that hardly change their volume as for others, with about 2.5 times as many unknowns. Needs [Tet10](Elements::Tet10) elements.
    /// For any elasticity, also orthotropic.
    ///
    /// Only supports on surfaces hold the unknowns of faces. With a node set instead, even one that has all nodes of the surface, the
    /// material can move between the nodes, and a thin bond is several times too soft.
    NearlyIncompressible,
}

/// Directions in which the displacement is prescribed at every node of a surface or node set. The nodes can move freely at right angles to them.
/// Directions of different supports at the same node count as equal if they are less than 1e-5 rad apart, and must otherwise be at least 1e-3 rad apart.
#[derive(Debug, Clone, PartialEq)]
pub struct Support {
    directions: Vec<[f64; 3]>,
}

/// Vector that may depend on the position in m.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum VectorValue<'a> {
    /// The same everywhere.
    Uniform([f64; 3]),
    /// Function of the global coordinates.
    Function(&'a (dyn Fn([f64; 3]) -> [f64; 3] + Sync)),
}

/// Loads and prescribed values of one case. Keys are names in the mesh.
///
/// Later versions may add fields. To be prepared, create it with `..Default::default()`.
#[derive(Debug, Clone, Default)]
pub struct ElasticLoads<'a> {
    /// Displacement in m of names in [`ElasticModel::supports`]. Only its components along the directions of the support matter, but all must be
    /// finite. Zero where a support is not listed. On surfaces of [nearly incompressible](Formulation::NearlyIncompressible) regions, functions are evaluated
    /// at the centres of faces too. Two supports of a node must agree in common directions.
    pub displacements: BTreeMap<String, VectorValue<'a>>,
    /// Pressure in Pa on surfaces of the boundary, positive if it pushes on the body.
    pub pressures: BTreeMap<String, Value<'a>>,
    /// Force per area in Pa on surfaces. On an internal surface it acts on both parts together, but not on [joints](ElasticModel::joints).
    pub tractions: BTreeMap<String, VectorValue<'a>>,
    /// Force in N on every single node of node sets, which must not lie on [joints](ElasticModel::joints).
    pub forces: BTreeMap<String, VectorValue<'a>>,
    /// Force per volume in N/m³ in regions.
    pub body_forces: BTreeMap<String, VectorValue<'a>>,
    /// Acceleration of gravity in m/s². Every region then needs a density.
    pub gravity: Option<[f64; 3]>,
    /// Absolute temperature in K at every node of the mesh, such as the result of heat conduction. On a split mesh, the sides of a joint have their own
    /// temperatures. Without it, nothing expands.
    pub temperature: Option<&'a [f64]>,
}

/// Assembled and factorized elastic problem, ready for any number of load cases.
pub struct Elastostatics<'a> {
    mesh: &'a Mesh,
    /// Elasticity and density of every region of the mesh.
    elasticities: Vec<Elasticity>,
    densities: Vec<Option<f64>>,
    /// Thermal expansion and stress-free temperature of every region.
    expansions: Vec<(Option<Expansion>, Option<f64>)>,
    /// Supports and their nodes, each once and as listed in `owners`.
    supports: BTreeMap<String, (Support, Vec<usize>)>,
    /// Surfaces whose sides can move against each other.
    joints: Joints<'a>,
    /// For every node the one whose displacement it shares. The sides of a split surface without a joint move together.
    owners: Vec<usize>,
    /// Faces and elements with unknowns of their own. Face `f` follows the nodes as entity `owners.len() + f`.
    bubbles: BubbleMap,
    /// Supported nodes and faces.
    held: BTreeMap<usize, HeldNode>,
    /// Of a body without supports.
    inertia: Option<Inertia>,
    elimination: Elimination,
    analysis: Box<dyn Analysis>,
    /// For all load cases, unless the elasticity depends on their temperatures.
    factorized: Option<Factorized>,
}

/// Equations for one temperature field, ready for any load.
struct Factorized {
    /// For the elements with bubbles of their own, which are not in the matrix.
    eliminated: Vec<Eliminated>,
    /// Matrix of all nodes and faces in the [axes](HeldNode::axes) of their supports, before elimination.
    matrix: SymmetricMatrix,
    factorization: Box<dyn Factorization>,
}

/// Displacement field of one load case.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct Displacement {
    /// Displacement in m at every node of the mesh.
    pub values: Vec<[f64; 3]>,
    /// What [`Formulation::NearlyIncompressible`] adds between the nodes. Without it, the displacement is that of the nodes alone.
    pub bubbles: Bubbles,
    /// Forces on the body.
    pub forces: ForceBalance,
    /// Of a body [without supports](Elastostatics::unsupported).
    pub acceleration: Option<Acceleration>,
    /// See [`crate::linsolve::Solution::backward_error`].
    pub backward_error: f64,
}

/// Displacement in m at the centres of faces and elements, in excess of what the nodes give there. Only for [`Elastostatics::stresses`] of the
/// problem that it comes from.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Bubbles {
    faces: Vec<[f64; 3]>,
    elements: Vec<[f64; 3]>,
}

/// Resultants of the forces on the body in N. Keys are names in the mesh.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct ForceBalance {
    /// Of supports. Each one pushes only along its own directions. Directions at a node that several supports hold together mostly count for the first
    /// ones in alphabetical order, so the division between adjacent surfaces is accurate only to the size of the elements at their common edge.
    pub supports: BTreeMap<String, [f64; 3]>,
    /// Of pressures.
    pub pressures: BTreeMap<String, [f64; 3]>,
    /// Of tractions.
    pub tractions: BTreeMap<String, [f64; 3]>,
    /// Of nodal forces.
    pub forces: BTreeMap<String, [f64; 3]>,
    /// Of volume forces.
    pub body_forces: BTreeMap<String, [f64; 3]>,
    /// Of gravity on each region.
    pub gravity: BTreeMap<String, [f64; 3]>,
    /// Of the inertia of each region of a body [without supports](Elastostatics::unsupported).
    pub inertia: BTreeMap<String, [f64; 3]>,
    /// Through [ties](crate::mesh::Tie), on the part with the dependent surface. The opposite force acts on the other part, so these do not count in the sum.
    pub ties: BTreeMap<String, [f64; 3]>,
    /// Through [joints](ElasticModel::joints), on the side whose outward normal the surface has. The opposite force acts on the other side, so these do not count in the sum.
    /// A joint with the same region on both sides is not listed: its faces have no common direction there.
    pub joints: BTreeMap<String, [f64; 3]>,
}

/// An elastic problem is not valid or could not be solved.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ElasticError {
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
    /// A load acts on a surface that is tied to another one.
    #[error("surface `{name}` has a load, but belongs to the tie `{tie}`; divide it in the mesh")]
    TiedSurface {
        /// Name of the surface.
        name: String,
        /// Name of the tie.
        tie: String,
    },
    /// A joint is given for a surface at which the mesh is not split.
    #[error("the mesh is not split at `{0}`, which therefore cannot be a joint that gives way")]
    NotSplit(String),
    /// The stiffness of a joint is not finite, negative, or zero along the normal.
    #[error("the {direction} stiffness of the joint `{name}` must be {} and finite, not {value} N/m³", if *direction == "normal" { "positive" } else { "zero or positive" })]
    JointStiffness {
        /// Name of the joint.
        name: String,
        /// `normal` or `tangential`.
        direction: &'static str,
        /// Value given in N/m³.
        value: f64,
    },
    /// Two joints have faces in common, so that it is not clear which stiffness applies there.
    #[error("the joints `{first}` and `{second}` have faces in common")]
    OverlappingJoints {
        /// First name.
        first: String,
        /// Second name.
        second: String,
    },
    /// A region at a joint has unknowns between the nodes, for which joints are not made.
    #[error(
        "region `{region}` at the joint `{joint}` is nearly incompressible, which is not possible next to a joint that gives way"
    )]
    JointFormulation {
        /// Name of the joint.
        joint: String,
        /// Name of the region.
        region: String,
    },
    /// The faces that a tie connects, or dependent ones next to them, contain nodes of a joint.
    #[error(
        "the joint `{joint}` reaches the faces that the tie `{tie}` connects or those next to them, and the tie would hold its sides together; keep them apart by two elements"
    )]
    JointAtTie {
        /// Name of the joint.
        joint: String,
        /// Name of the tie.
        tie: String,
    },
    /// The sides of a joint, or of a separate piece of it, share all nodes.
    #[error(
        "the joint `{0}` cannot open, because a piece of it has no nodes inside its edge; use smaller elements"
    )]
    ClosedJoint(String),
    /// A force acts on a joint, where it is not clear which side it pushes.
    #[error(
        "the load on `{name}` acts on the joint `{joint}`, whose sides move separately; apply it to another surface or node set"
    )]
    JointLoad {
        /// Name of the surface or node set.
        name: String,
        /// Name of the joint.
        joint: String,
    },
    /// Supports leave a tie without enough vertices of its own.
    #[error(transparent)]
    Tie(MeshError),
    /// A region of linear tetrahedra has a formulation that needs quadratic ones.
    #[error("the formulation of region `{0}` needs quadratic elements (Tet10)")]
    LinearElements(String),
    /// A region has no elasticity.
    #[error("region `{0}` has no elasticity")]
    MissingElasticity(String),
    /// Gravity or inertia acts on a region without density.
    #[error("region `{0}` has no density, which gravity and inertia need")]
    MissingDensity(String),
    /// A density is not positive or not finite.
    #[error("the density of `{name}` must be positive and finite, not {value}")]
    Density {
        /// Region.
        name: String,
        /// Value given in kg/m³.
        value: f64,
    },
    /// A displacement is given where the model has no support.
    #[error("`{0}` has a displacement but no support")]
    NotSupported(String),
    /// The directions of a support are zero, not finite, or not independent.
    #[error("the directions of a support must be one to three independent vectors")]
    Directions,
    /// Pressure acts on an internal surface, where it has no direction.
    #[error("`{0}` is not on the boundary, so that a pressure on it has no direction")]
    InternalPressure(String),
    /// A load or displacement is not finite.
    #[error("{quantity} of `{name}` is not finite at ({}, {}, {})", at[0], at[1], at[2])]
    NotFinite {
        /// Quantity in the load case.
        quantity: &'static str,
        /// Name concerned.
        name: String,
        /// Position in m.
        at: [f64; 3],
    },
    /// A displacement from which stress is calculated is infinite or not a number.
    #[error("the displacement of node {0} is not finite")]
    DisplacementNotFinite(u64),
    /// A displacement comes from a problem with other elements.
    #[error("the displacement belongs to another problem: it has a different number of bubbles")]
    OtherProblem,
    /// A load depends on time, which a static problem does not have.
    #[error("the {quantity} of `{name}` depends on time, but the problem is static")]
    TimeDependent {
        /// Quantity in the load case.
        quantity: &'static str,
        /// Name concerned.
        name: String,
    },
    /// A region has no thermal expansion or no stress-free temperature, but the load case has a temperature.
    #[error("region `{region}` has no {property}, which a temperature needs")]
    MissingExpansion {
        /// Region.
        region: String,
        /// `thermal expansion` or `stress-free temperature`.
        property: &'static str,
    },
    /// The elasticity of a region depends on the temperature, but there is none.
    #[error("the elasticity of region `{0}` depends on the temperature, but the load case has none")]
    MissingTemperature(String),
    /// A temperature is outside the table of a property.
    #[error(
        "the {quantity} of region `{region}` is {temperature} K, but the table of its {property} only covers {} K to {} K",
        range[0], range[1]
    )]
    OutsideTable {
        /// `temperature` or `stress-free temperature`.
        quantity: &'static str,
        /// `elasticity` or `thermal expansion`.
        property: &'static str,
        /// Name of the region.
        region: String,
        /// Temperature in K.
        temperature: f64,
        /// Lowest and highest temperature of the table in K.
        range: [f64; 2],
    },
    /// An absolute temperature is not positive or not finite.
    #[error("the {quantity} of {place} must be positive and finite, not {value} K")]
    Temperature {
        /// `stress-free temperature` or `temperature`.
        quantity: &'static str,
        /// The region, or the node by its tag in the mesh file.
        place: String,
        /// Value given in K.
        value: f64,
    },
    /// A field does not have one value for each node.
    #[error("{found} values of the {quantity} for {expected} nodes")]
    Size {
        /// `displacement` or `temperature`.
        quantity: &'static str,
        /// Number of nodes.
        expected: usize,
        /// Number of values.
        found: usize,
    },
    /// Two supports prescribe different displacements of a node in the same direction.
    #[error("the supports `{first}` and `{second}` prescribe different displacements at ({}, {}, {})", at[0], at[1], at[2])]
    Conflict {
        /// First name.
        first: String,
        /// Second name.
        second: String,
        /// Position in m.
        at: [f64; 3],
    },
    /// A support holds a node almost, but not exactly, in the line or plane that others hold already. Together they would hold it at right angles to that, too, by
    /// huge opposite forces.
    #[error("a direction of the support `{second}` is off those that other supports, such as `{first}`, hold at ({}, {}, {}) by less than 1e-3 rad; use exactly the same line or plane", at[0], at[1], at[2])]
    NearlyParallel {
        /// The one of the other supports with the most similar direction.
        first: String,
        /// The support that deviates.
        second: String,
        /// Position in m.
        at: [f64; 3],
    },
    /// A part can move without deforming. Parts that share only an edge or a node can turn against each other.
    #[error("the supports leave the part of `{}` with its centre at ({:.6}, {:.6}, {:.6}) m free to move: {}", regions.join("`, `"), centre[0], centre[1], centre[2], list(motions))]
    Free {
        /// Regions of the part.
        regions: Vec<String>,
        /// Mean position of its nodes in m.
        centre: [f64; 3],
        /// Independent motions. All their combinations are free as well.
        motions: Vec<RigidMotion>,
    },
    /// Joints without tangential stiffness have curved faces, and the mesh does not show that these hold a part. A shaft or a ball is free to turn in a round seat, but the facets
    /// of the mesh resist a little.
    #[error("without tangential stiffness, the curved faces of `{}` do not clearly hold the part of `{}` with its centre at ({:.6}, {:.6}, {:.6}) m: {}. Give a joint tangential stiffness or the part a support; for a seat that does hold it, use smaller elements with their nodes on the real surface", joints.join("`, `"), regions.join("`, `"), centre[0], centre[1], centre[2], list(motions))]
    CurvedSeat {
        /// Names of the joints at the part, or of all that hold it together with others.
        joints: Vec<String>,
        /// Regions of the part.
        regions: Vec<String>,
        /// Mean position of its nodes in m.
        centre: [f64; 3],
        /// Independent motions that are free or in doubt. They follow the facets of the mesh, so that an axis can be slightly tilted.
        motions: Vec<RigidMotion>,
    },
    /// A body without supports consists of parts that can move against each other, or that only a curved seat without tangential stiffness seems to hold.
    #[error("without supports, all parts must move as one body, but the part of `{}` with its centre at ({:.6}, {:.6}, {:.6}) m can move against others", regions.join("`, `"), centre[0], centre[1], centre[2])]
    Separate {
        /// Regions of the part.
        regions: Vec<String>,
        /// Mean position of its nodes in m.
        centre: [f64; 3],
    },
    /// A model has supports, but the problem is one without them.
    #[error("the model has the support `{0}`, but inertia alone must balance the loads")]
    Supported(String),
    /// Rounding could change the deformation of a body without supports, because its stiffnesses differ too much.
    #[error(
        "rounding could change the deformation of the body without supports: it is too slender, or a material too close to incompressible"
    )]
    Imprecise,
    /// Too many parts touch only at edges, nodes or joints and are not held on their own. The effort of checking them together grows as the cube of their number.
    #[error("{count} parts hang together only at edges, nodes or joints, but at most {limit} can be checked")]
    DependentParts {
        /// Parts found.
        count: usize,
        /// Largest number allowed.
        limit: usize,
    },
    /// The coordinates are too large or too small to check the supports.
    #[error("the supports could not be checked, because the coordinates are out of range")]
    SupportCheck,
    /// The system of equations could not be solved.
    #[error(transparent)]
    Solve(#[from] SolveError),
}

fn list(motions: &[RigidMotion]) -> String {
    motions.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
}

impl From<LookupError> for ElasticError {
    fn from(error: LookupError) -> Self {
        match error {
            LookupError::Unknown { kind, name } => Self::UnknownName { kind, name },
            LookupError::Ambiguous(name) => Self::AmbiguousName(name),
        }
    }
}

impl ForceBalance {
    /// Sum of all forces, zero up to rounding. In very slender bodies of a nearly incompressible material, rounding can reach 1e-4 of the
    /// load, although the displacement is accurate.
    pub fn imbalance(&self) -> [f64; 3] {
        let maps = [
            &self.supports,
            &self.pressures,
            &self.tractions,
            &self.forces,
            &self.body_forces,
            &self.gravity,
            &self.inertia,
        ];
        let mut sum = [0.0; 3];
        maps.into_iter().flat_map(BTreeMap::values).for_each(|force| add(&mut sum, *force));
        sum
    }
}

impl std::fmt::Debug for Elastostatics<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Elastostatics").field("solver", &self.solver_name()).finish_non_exhaustive()
    }
}

/// The solver takes a matrix that is almost singular for a part that is not held. Without supports, this has been excluded.
fn without_supports(error: ElasticError) -> ElasticError {
    match error {
        ElasticError::Solve(SolveError::NotPositiveDefinite { .. } | SolveError::IllConditioned) => {
            ElasticError::Imprecise
        }
        other => other,
    }
}

impl<'a> Elastostatics<'a> {
    /// Checks the model and that its supports hold every part, assembles the matrix and factorizes it. If an elasticity depends on temperature, [`solve`](Self::solve)
    /// does the last two steps for every load case instead.
    ///
    /// Where the mesh is [split](Mesh::split), both sides have the same displacement, except at the [joints](ElasticModel::joints) of the model.
    ///
    /// Use [`SparseCholesky`](crate::linsolve::SparseCholesky) as the solver. Conjugate gradients, which [`Automatic`](crate::linsolve::Automatic) chooses for large
    /// models, need far too many iterations for thin parts.
    ///
    /// # Errors
    /// If a name is not in the mesh, a region has no elasticity, a value is not valid, the supports leave a part free to move, or the matrix cannot be factorized.
    pub fn new(
        mesh: &'a Mesh,
        model: &ElasticModel,
        solver: &dyn LinearSolver,
    ) -> Result<Self, ElasticError> {
        Self::build(mesh, model, solver, false)
    }

    /// Like [`new`](Self::new), for a single body without supports that the loads accelerate, such as one in free flight.
    ///
    /// The forces of inertia balance the loads. The displacement is relative to the mean motion of the mass: the means over the mass of the
    /// displacement and of the rotation about the centre of mass are zero. The body starts from rest, so there are no centrifugal forces. Every region needs a density.
    ///
    /// # Errors
    /// Like `new`, and if the model has supports or parts that can move against each other.
    pub fn unsupported(
        mesh: &'a Mesh,
        model: &ElasticModel,
        solver: &dyn LinearSolver,
    ) -> Result<Self, ElasticError> {
        if let Some(name) = model.supports.keys().next() {
            return Err(ElasticError::Supported(name.clone()));
        }
        Self::build(mesh, model, solver, true).map_err(|error| match error {
            ElasticError::Free { regions, centre, .. } | ElasticError::CurvedSeat { regions, centre, .. } => {
                ElasticError::Separate { regions, centre }
            }
            other => without_supports(other),
        })
    }

    fn build(
        mesh: &'a Mesh,
        model: &ElasticModel,
        solver: &dyn LinearSolver,
        is_unsupported: bool,
    ) -> Result<Self, ElasticError> {
        for name in model.elasticities.keys() {
            mesh.find_region(name)?;
        }
        for (name, &value) in &model.densities {
            mesh.find_region(name)?;
            if !(value > 0.0 && value.is_finite()) {
                return Err(ElasticError::Density { name: name.clone(), value });
            }
        }
        for name in model.expansions.keys() {
            mesh.find_region(name)?;
        }
        for (name, formulation) in &model.formulations {
            mesh.find_region(name)?;
            let is_linear = matches!(mesh.elements(), Elements::Tet4(_));
            if *formulation == Formulation::NearlyIncompressible && is_linear {
                return Err(ElasticError::LinearElements(name.clone()));
            }
        }
        for (name, &value) in &model.stress_free_temperatures {
            mesh.find_region(name)?;
            check_temperature("stress-free temperature", value, || format!("region `{name}`"))?;
        }
        let elasticity = |region: &Region| match model.elasticities.get(region.name()) {
            Some(elasticity) => Ok(elasticity.clone()),
            None => Err(ElasticError::MissingElasticity(region.name().into())),
        };
        let elasticities = mesh.regions().iter().map(elasticity).collect::<Result<Vec<_>, _>>()?;
        let densities: Vec<_> =
            mesh.regions().iter().map(|r| model.densities.get(r.name()).copied()).collect();

        let expansion = |region: &Region| {
            let expansion = model.expansions.get(region.name()).cloned();
            (expansion, model.stress_free_temperatures.get(region.name()).copied())
        };
        let expansions = mesh.regions().iter().map(expansion).collect();

        let joints = Joints::new(mesh, model)?;
        let owners = joints.owners.clone();
        let formulation =
            |region: &Region| model.formulations.get(region.name()).copied().unwrap_or_default();
        let formulations: Vec<_> = mesh.regions().iter().map(formulation).collect();
        let bubbles = BubbleMap::new(mesh, &owners, &formulations);
        let centres: Vec<_> = bubbles.nodes.iter().map(|nodes| centre(mesh, nodes)).collect();
        let mut supports = BTreeMap::new();
        let mut supports_of: BTreeMap<usize, Vec<(&String, &Support)>> = BTreeMap::new();
        for (name, support) in &model.supports {
            let nodes = owned_nodes(mesh.named_nodes(name)?, &owners);
            nodes.iter().for_each(|&node| supports_of.entry(node).or_default().push((name, support)));
            supports.insert(name.clone(), (support.clone(), nodes));
        }
        let hold = |(node, supports)| Ok((node, HeldNode::new(supports, mesh.nodes()[node])?));
        let mut held = supports_of.into_iter().map(hold).collect::<Result<BTreeMap<_, _>, ElasticError>>()?;
        let inertia =
            is_unsupported.then(|| Inertia::new(mesh, &densities, &owners, &bubbles)).transpose()?;
        if is_unsupported {
            for (i, (node, support)) in inertia::temporary_supports(mesh, &owners)?.iter().enumerate() {
                held.insert(*node, HeldNode::new([(&i.to_string(), support)], mesh.nodes()[*node])?);
            }
        }
        let ties = ElasticTies::new(mesh, &owners, &mut held)?;
        ties.check_supports(&joints, &held)?;
        // Faces do not matter for rigid motions, in which their bubbles are zero.
        let mut supports_of: BTreeMap<usize, BTreeMap<&String, &Support>> = BTreeMap::new();
        for (name, support) in &model.supports {
            let surface = mesh.surface(name).into_iter();
            for face in surface.flat_map(|surface| bubbles.on(mesh, surface, &owners)) {
                supports_of.entry(face).or_default().insert(name, support);
            }
        }
        for (face, supports) in supports_of {
            held.insert(owners.len() + face, HeldNode::new(supports, centres[face])?);
        }

        // For a property that depends on the temperature, any value shows the structure of the matrix.
        let matrix = assemble(mesh, &Stiffnesses::new(&elasticities, None), &joints, &held, &bubbles);
        let supported = held.iter().flat_map(|(node, held)| (0..held.count()).map(move |i| 3 * node + i));
        let unused = (0..owners.len()).filter(|&node| owners[node] != node);
        let unused = unused.flat_map(|node| (0..3).map(move |i| 3 * node + i));
        let prescribed: Vec<_> = supported.chain(unused).collect();
        let elimination = Elimination::new(matrix.size(), &prescribed, ties.for_unknowns(&held, &bubbles));

        let reduced = elimination.reduce_matrix(&matrix);
        let unknown = |&index: &usize| Unknown { entity: index / 3, component: index % 3 };
        let unknowns: Vec<_> = elimination.free().iter().map(unknown).collect();
        let places: Vec<_> = mesh.nodes().iter().chain(&centres).copied().collect();
        let mut structure = Structure::new(&unknowns, &places);
        let entities = entities(mesh, &owners, centres.len());
        structure.entities = &entities;
        let changes = ties.slow_changes(&entities);
        (structure.means, structure.coupled) = (changes.means, changes.coupled);
        structure.axes = held.iter().map(|(&entity, held)| (entity, held.axes)).collect();
        let analysis = solver.analyse(&reduced, &structure)?;
        let mut problem = Self {
            mesh,
            elasticities,
            densities,
            expansions,
            supports,
            joints,
            owners,
            bubbles,
            held,
            inertia,
            elimination,
            analysis,
            factorized: None,
        };
        if problem.elasticities.iter().all(|elasticity| elasticity.range().is_none()) {
            problem.factorized = Some(problem.factorize(matrix, reduced, None)?);
        }
        Ok(problem)
    }

    fn factorize(
        &self,
        matrix: SymmetricMatrix,
        reduced: SymmetricMatrix,
        temperature: Option<&[f64]>,
    ) -> Result<Factorized, ElasticError> {
        let stiffnesses = Stiffnesses::new(&self.elasticities, temperature);
        let eliminated = bubble::for_cells(&self.bubbles, |element| {
            stiffness_with_bubbles(self.mesh, &stiffnesses, &self.owners, &self.held, &self.bubbles, element)
                .1
        });
        Ok(Factorized { eliminated, factorization: self.analysis.factorize(reduced)?, matrix })
    }

    /// [Name](crate::linsolve::Analysis::name) of the linear solver, which may have been chosen for this problem.
    pub fn solver_name(&self) -> &'static str {
        self.analysis.name()
    }

    /// Solves one load case.
    ///
    /// If an elasticity depends on the temperature, every call assembles and factorizes the matrix for the temperatures of its load case.
    ///
    /// # Errors
    /// If a name does not belong to the model or the mesh, a value is not finite, a region lacks a property that the load needs, a temperature is outside a table, or the solution is not accurate.
    pub fn solve(&self, loads: &ElasticLoads<'_>) -> Result<Displacement, ElasticError> {
        let result = self.solve_case(loads);
        if self.inertia.is_some() { result.map_err(without_supports) } else { result }
    }

    fn solve_case(&self, loads: &ElasticLoads<'_>) -> Result<Displacement, ElasticError> {
        let (mut load, mut forces) = self.load(loads)?;
        // Before inertia balances them: in free fall, nothing but rounding remains.
        let size_of_loads: f64 = load.shared.iter().map(|f| integrate::length(*f)).sum();
        let acceleration = self.inertia.as_ref().map(|inertia| {
            let (acceleration, by_region) = inertia.balance(self.mesh, &mut load);
            let names = self.mesh.regions().iter().map(|region| region.name().to_owned());
            forces.inertia = names.zip(by_region).collect();
            acceleration
        });
        let of_case;
        let Factorized { eliminated, matrix, factorization } = match &self.factorized {
            Some(factorized) => factorized,
            None => {
                let stiffnesses = Stiffnesses::new(&self.elasticities, loads.temperature);
                let matrix = assemble(self.mesh, &stiffnesses, &self.joints, &self.held, &self.bubbles);
                let reduced = self.elimination.reduce_matrix(&matrix);
                of_case = self.factorize(matrix, reduced, loads.temperature)?;
                &of_case
            }
        };
        let mut by_unknown = self.to_unknowns(&load.shared);
        for (element, cell) in self.cells() {
            let by_others = &eliminated[cell].by_others;
            for (a, unknown) in self.unknowns_with_bubbles(element).into_iter().enumerate() {
                by_unknown[unknown] -= (0..3).map(|i| by_others[i][a] * load.cells[cell][i]).sum::<f64>();
            }
        }
        let prescribed = self.prescribed_values(loads)?;
        let reduced = self.elimination.reduce_load(matrix, &by_unknown, &prescribed);
        let solution = factorization.solve(&reduced)?;
        let unknowns = self.elimination.expand(&solution.values, &prescribed);

        let reactions = self.elimination.reactions(&residual(matrix, &by_unknown, &unknowns));
        let ties = self.mesh.ties().iter().map(|tie| tie.name().to_owned());
        forces.ties = ties.zip(reactions.ties).collect();
        // The shape functions of the nodes alone add up to one, so their forces already balance the loads.
        for (&node, held) in self.held.range(..self.owners.len()) {
            held.add_reactions(triple(&reactions.prescribed, node), &mut forces.supports);
        }
        if self.inertia.is_some() {
            inertia::check_reactions(&std::mem::take(&mut forces.supports), size_of_loads)?;
        }
        let displacement = |entity: usize| {
            let along = triple(&unknowns, entity);
            self.held.get(&entity).map_or(along, |held| held.to_global(along))
        };
        let mut values: Vec<_> = self.owners.iter().map(|&owner| displacement(owner)).collect();
        let faces =
            (0..self.bubbles.nodes.len()).map(|face| displacement(self.owners.len() + face)).collect();
        let mut elements = vec![[0.0; 3]; load.cells.len()];
        for (element, cell) in self.cells() {
            let Eliminated { inverse, by_others } = &eliminated[cell];
            let others = self.unknowns_with_bubbles(element).map(|unknown| unknowns[unknown]);
            elements[cell] = std::array::from_fn(|i| {
                let by_others: f64 = by_others[i].iter().zip(others).map(|(a, u)| a * u).sum();
                integrate::dot(inverse[i], load.cells[cell]) - by_others
            });
        }
        let bubbles = Bubbles { faces, elements };
        forces.joints = self.joints.forces(&values);
        if let Some(inertia) = &self.inertia {
            inertia.remove_mean(self.mesh, &self.owners, &mut values, &bubbles);
        }
        Ok(Displacement { values, bubbles, forces, acceleration, backward_error: solution.backward_error })
    }

    /// Stress in Pa at the four points of [`TET_4`] in every element, for a displacement such as that of [`solve`](Self::solve), and the temperature
    /// of the same load case. The only distinct value of a Tet4 element, which belongs to its mean temperature, is repeated.
    ///
    /// Without a temperature, nothing expands. After a load case with one, this would count the thermal strain as stress.
    ///
    /// # Errors
    /// If the displacement or the temperature does not fit the mesh or is not finite, a region has no expansion although there is a temperature, an elasticity depends on the temperature but
    /// there is none, or a temperature is outside a table.
    pub fn stresses(
        &self,
        displacement: &Displacement,
        temperature: Option<&[f64]>,
    ) -> Result<Vec<[[f64; 6]; 4]>, ElasticError> {
        let Displacement { values: displacement, bubbles, .. } = displacement;
        let expected = self.mesh.nodes().len();
        // Without bubbles, the displacement is given by the nodes alone.
        let has_bubbles = *bubbles != Bubbles::default();
        let sizes = (self.bubbles.nodes.len(), self.bubbles.cell_count());
        if has_bubbles && (bubbles.faces.len(), bubbles.elements.len()) != sizes {
            return Err(ElasticError::OtherProblem);
        }
        if displacement.len() != expected {
            return Err(ElasticError::Size { quantity: "displacement", expected, found: displacement.len() });
        }
        fn run<E: ReferenceElement<3, N>, const N: usize>(
            problem: &Elastostatics<'_>,
            elements: &[[usize; N]],
            rule: &QuadratureRule<3>,
            displacement: &[[f64; 3]],
            stiffnesses: &Stiffnesses<'_>,
            heat: Option<&Heat<'_>>,
        ) -> Vec<[[f64; 6]; 4]> {
            let stress = |(element, nodes): (usize, &[usize; N])| {
                let x = nodes.map(|node| problem.mesh.nodes()[node]);
                let region = problem.mesh.element_regions()[element];
                std::array::from_fn(|point| {
                    let point = point.min(rule.points.len() - 1);
                    // The mesh excludes elements without a valid mapping.
                    let Ok(map) = map_volume::<E, N>(&x, rule.points[point].xi) else {
                        return [f64::NAN; 6];
                    };
                    let mut strain = [0.0; 6];
                    for (gradient, &node) in map.gradients.iter().zip(nodes) {
                        let part =
                            strain_matrix(*gradient).map(|row| integrate::dot(row, displacement[node]));
                        strain.iter_mut().zip(part).for_each(|(strain, part)| *strain += part);
                    }
                    let shape = E::values(rule.points[point].xi);
                    if let Some(heat) = heat {
                        let thermal = heat.strain(region, nodes, &shape);
                        strain.iter_mut().zip(thermal).for_each(|(strain, thermal)| *strain -= thermal);
                    }
                    stiffnesses.at(region, nodes, &shape).map(|row| inner(&row, &strain))
                })
            };
            elements.iter().enumerate().map(stress).collect()
        }
        for (value, tag) in displacement.iter().zip(self.mesh.node_tags()) {
            if value.iter().any(|v| !v.is_finite()) {
                return Err(ElasticError::DisplacementNotFinite(*tag));
            }
        }
        let heat = temperature.map(|temperature| self.heat(temperature)).transpose()?;
        let heat = heat.as_ref();
        self.check_temperature_known(temperature)?;
        let stiffnesses = &Stiffnesses::new(&self.elasticities, temperature);
        let elements = match self.mesh.elements() {
            Elements::Tet4(elements) => {
                return Ok(run::<Tet4, 4>(self, elements, &TET_1, displacement, stiffnesses, heat));
            }
            Elements::Tet10(elements) => elements,
        };
        let mut stresses = run::<Tet10, 10>(self, elements, &TET_4, displacement, stiffnesses, heat);
        for (element, stress) in stresses.iter_mut().enumerate() {
            let Some(faces) = self.bubbles.of(element) else { continue };
            let (nodes, region) = (&elements[element], self.mesh.element_regions()[element]);
            let cell = self.bubbles.cell(element);
            let mut all = [[0.0; 3]; 15];
            all.iter_mut().zip(nodes).for_each(|(u, &node)| *u = displacement[node]);
            if has_bubbles {
                let given = faces.map(|face| face.map(|face| bubbles.faces[face]));
                let given = given.into_iter().chain([cell.map(|cell| bubbles.elements[cell])]);
                all[10..].iter_mut().zip(given).for_each(|(u, given)| *u = given.unwrap_or_default());
            }
            let thermal = heat.map(|heat| move |xi| heat.strain(region, nodes, &Tet10::values(xi)));
            let places = [0, 1, 2, 3].map(|i| TET_4.points[i].xi);
            *stress = bubble::Element::new(self.mesh, nodes, faces, cell.is_some()).stresses(
                |xi| stiffnesses.at(region, nodes, &Tet10::values(xi)),
                &all,
                thermal,
                places,
            );
        }
        Ok(stresses)
    }

    /// Checks a temperature and that every region can expand.
    fn heat<'t>(&self, temperature: &'t [f64]) -> Result<Heat<'t>, ElasticError> {
        let expected = self.mesh.nodes().len();
        if temperature.len() != expected {
            return Err(ElasticError::Size { quantity: "temperature", expected, found: temperature.len() });
        }
        for (&value, tag) in temperature.iter().zip(self.mesh.node_tags()) {
            check_temperature("temperature", value, || format!("node {tag}"))?;
        }
        let of_region = |(region, (expansion, stress_free)): (&Region, &(Option<Expansion>, Option<f64>))| {
            let missing =
                |property| ElasticError::MissingExpansion { region: region.name().into(), property };
            Ok((
                expansion.clone().ok_or_else(|| missing("thermal expansion"))?,
                stress_free.ok_or_else(|| missing("stress-free temperature"))?,
            ))
        };
        let regions = self.mesh.regions().iter().zip(&self.expansions).map(of_region);
        let heat = Heat { temperature, regions: regions.collect::<Result<_, ElasticError>>()? };
        properties::check_tables(self.mesh, &self.bubbles, &self.elasticities, &heat)?;
        Ok(heat)
    }

    /// Checks that there is a temperature if an elasticity depends on it.
    fn check_temperature_known(&self, temperature: Option<&[f64]>) -> Result<(), ElasticError> {
        let mut regions = self.mesh.regions().iter().zip(&self.elasticities);
        match regions.find(|(_, elasticity)| elasticity.range().is_some()) {
            Some((region, _)) if temperature.is_none() => {
                Err(ElasticError::MissingTemperature(region.name().into()))
            }
            _ => Ok(()),
        }
    }

    /// Adds the forces in N that would cause the thermal strain, `∫ Bᵀ D ε dV`, with the same points as the stiffness.
    fn add_thermal_load(&self, heat: &Heat<'_>, load: &mut Load) {
        let stiffnesses = &Stiffnesses::new(&self.elasticities, Some(heat.temperature));
        fn run<E: ReferenceElement<3, N>, const N: usize>(
            problem: &Elastostatics<'_>,
            elements: &[[usize; N]],
            rule: &QuadratureRule<3>,
            stiffnesses: &Stiffnesses<'_>,
            heat: &Heat<'_>,
            load: &mut [[f64; 3]],
        ) {
            let regions = problem.mesh.element_regions();
            for (element, (nodes, &region)) in elements.iter().zip(regions).enumerate() {
                if problem.bubbles.of(element).is_some() {
                    continue;
                }
                let x = nodes.map(|node| problem.mesh.nodes()[node]);
                for point in rule.points {
                    // The mesh excludes elements without a valid mapping.
                    let Ok(map) = map_volume::<E, N>(&x, point.xi) else { continue };
                    let volume = map.determinant * point.weight;
                    let shape = E::values(point.xi);
                    let strain = heat.strain(region, nodes, &shape);
                    let stress =
                        stiffnesses.at(region, nodes, &shape).map(|row| inner(&row, &strain) * volume);
                    for (gradient, &node) in map.gradients.iter().zip(nodes) {
                        let by_component = strain_matrix(*gradient);
                        let force =
                            |i: usize| by_component.iter().zip(stress).map(|(row, s)| row[i] * s).sum();
                        add(&mut load[problem.owners[node]], std::array::from_fn(force));
                    }
                }
            }
        }
        match self.mesh.elements() {
            Elements::Tet4(elements) => {
                run::<Tet4, 4>(self, elements, &TET_1, stiffnesses, heat, &mut load.shared)
            }
            Elements::Tet10(elements) => {
                run::<Tet10, 10>(self, elements, &TET_4, stiffnesses, heat, &mut load.shared);
                for (element, nodes) in elements.iter().enumerate() {
                    let Some(faces) = self.bubbles.of(element) else { continue };
                    let (region, cell) = (self.mesh.element_regions()[element], self.bubbles.cell(element));
                    let forces = bubble::Element::new(self.mesh, nodes, faces, cell.is_some()).thermal_load(
                        |xi| stiffnesses.at(region, nodes, &Tet10::values(xi)),
                        |xi| heat.strain(region, nodes, &Tet10::values(xi)),
                    );
                    for (&node, force) in nodes.iter().zip(forces) {
                        add(&mut load.shared[self.owners[node]], force);
                    }
                    for (face, force) in faces.into_iter().zip(&forces[10..]) {
                        if let Some(face) = face {
                            add(&mut load.shared[self.owners.len() + face], *force);
                        }
                    }
                    if let Some(cell) = cell {
                        add(&mut load.cells[cell], forces[14]);
                    }
                }
            }
        }
    }

    /// Elements with a bubble of their own, and their numbers among these.
    fn cells(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.mesh.elements().len()).filter_map(|element| Some((element, self.bubbles.cell(element)?)))
    }

    /// See [`unknowns_with_bubbles`].
    fn unknowns_with_bubbles(&self, element: usize) -> [usize; bubble::UNKNOWNS] {
        let faces = self.bubbles.of(element).unwrap_or_default();
        unknowns_with_bubbles(self.mesh.elements().nodes(element), faces, &self.owners)
    }

    /// Forces in N, and the resultants of all loads.
    fn load(&self, loads: &ElasticLoads<'_>) -> Result<(Load, ForceBalance), ElasticError> {
        let mut load = Load::new(self.owners.len(), &self.bubbles);
        let mut forces = ForceBalance {
            supports: self.supports.keys().map(|name| (name.clone(), [0.0; 3])).collect(),
            ..Default::default()
        };
        let spread = |point: Point<'_>, force: [f64; 3], load: &mut Load| {
            load.spread(point, force, &self.owners, &self.bubbles);
        };
        for (name, value) in &loads.pressures {
            let surface = self.mesh.find_surface(name)?;
            if surface.facets().iter().any(|facet| facet.opposite.is_some()) {
                return Err(ElasticError::InternalPressure(name.clone()));
            }
            check_untied(self.mesh, surface)?;
            let mut total = [0.0; 3];
            integrate::over_facets(self.mesh, surface.facets(), |point, area| {
                let pressure = static_value(value, "pressure", name, point.position)?;
                let force = area.map(|a| -pressure * a);
                add(&mut total, force);
                spread(point, force, &mut load);
                Ok::<_, ElasticError>(())
            })?;
            forces.pressures.insert(name.clone(), total);
        }
        for (name, value) in &loads.tractions {
            let surface = self.mesh.find_surface(name)?;
            check_untied(self.mesh, surface)?;
            if let Some(joint) = self.joints.at(surface) {
                return Err(ElasticError::JointLoad { name: name.clone(), joint: joint.into() });
            }
            let mut total = [0.0; 3];
            integrate::over_facets(self.mesh, surface.facets(), |point, _| {
                let force = value.at("traction", name, point.position)?.map(|t| t * point.measure);
                add(&mut total, force);
                spread(point, force, &mut load);
                Ok::<_, ElasticError>(())
            })?;
            forces.tractions.insert(name.clone(), total);
        }
        for (name, value) in &loads.forces {
            let set = self
                .mesh
                .node_set(name)
                .ok_or_else(|| ElasticError::UnknownName { kind: "node set", name: name.clone() })?;
            if let Some(joint) = self.joints.between(set.nodes().iter().copied()) {
                return Err(ElasticError::JointLoad { name: name.clone(), joint: joint.into() });
            }
            let mut total = [0.0; 3];
            for node in owned_nodes(set.nodes().to_vec(), &self.owners) {
                let force = value.at("force", name, self.mesh.nodes()[node])?;
                add(&mut total, force);
                add(&mut load.shared[node], force);
            }
            forces.forces.insert(name.clone(), total);
        }
        let mut add_volume_force = |region: &Region, quantity, value: &VectorValue<'_>, density: f64| {
            let mut total = [0.0; 3];
            integrate::over_region(self.mesh, region, |point| {
                let value = value.at(quantity, region.name(), point.position)?;
                let force = value.map(|f| f * density * point.measure);
                add(&mut total, force);
                spread(point, force, &mut load);
                Ok::<_, ElasticError>(())
            })?;
            Ok::<_, ElasticError>(total)
        };
        for (name, value) in &loads.body_forces {
            let total = add_volume_force(self.mesh.find_region(name)?, "body force", value, 1.0)?;
            forces.body_forces.insert(name.clone(), total);
        }
        if let Some(gravity) = loads.gravity {
            for (region, density) in self.mesh.regions().iter().zip(&self.densities) {
                let density = density.ok_or_else(|| ElasticError::MissingDensity(region.name().into()))?;
                let total = add_volume_force(region, "gravity", &VectorValue::Uniform(gravity), density)?;
                forces.gravity.insert(region.name().into(), total);
            }
        }
        self.check_temperature_known(loads.temperature)?;
        if let Some(temperature) = loads.temperature {
            self.add_thermal_load(&self.heat(temperature)?, &mut load);
        }
        Ok((load, forces))
    }

    /// Nodal vectors as components along the unknowns.
    fn to_unknowns(&self, vectors: &[[f64; 3]]) -> Vec<f64> {
        let along = |(node, vector): (usize, &[f64; 3])| {
            self.held.get(&node).map_or(*vector, |held| held.to_axes(*vector))
        };
        vectors.iter().enumerate().flat_map(along).collect()
    }

    /// Prescribed displacement at the index of its unknown, and zero for all others.
    fn prescribed_values(&self, loads: &ElasticLoads<'_>) -> Result<Vec<f64>, ElasticError> {
        let nodes = self.mesh.nodes();
        let largest = largest_displacement(&self.supports, nodes, loads)?;
        let mut values = vec![0.0; 3 * (self.owners.len() + self.bubbles.nodes.len())];
        for (&face, held) in self.held.range(self.owners.len()..) {
            // What the nodes do not give already. Zero for uniform displacements.
            let nodes_of_face = &self.bubbles.nodes[face - self.owners.len()];
            let at = centre(self.mesh, nodes_of_face);
            let mut given = BTreeMap::new();
            for support in held.supports() {
                if let Some(value @ VectorValue::Function(_)) = loads.displacements.get(support) {
                    let mut excess = value.at("displacement", support, at)?;
                    for (&node, shape) in nodes_of_face.iter().zip(bubble::AT_CENTRE) {
                        let at_node = value.at("displacement", support, nodes[node])?;
                        add(&mut excess, at_node.map(|u| -shape * u));
                    }
                    given.insert(support, excess);
                }
            }
            let of = |support: &str| given.get(support).copied().unwrap_or_default();
            values[3 * face..3 * face + 3].copy_from_slice(&held.values(of, largest, at)?);
        }
        for (&node, held) in self.held.range(..self.owners.len()) {
            // All values have been checked.
            let given = |support: &str| match loads.displacements.get(support) {
                Some(VectorValue::Uniform(value)) => *value,
                Some(VectorValue::Function(function)) => function(nodes[node]),
                None => [0.0; 3],
            };
            values[3 * node..3 * node + 3].copy_from_slice(&held.values(given, largest, nodes[node])?);
        }
        Ok(values)
    }
}

/// Forces in N on the shape functions.
struct Load {
    /// Of every node, followed by every face with a bubble.
    shared: Vec<[f64; 3]>,
    /// Of the bubbles of elements.
    cells: Vec<[f64; 3]>,
}

impl Load {
    fn new(nodes: usize, bubbles: &BubbleMap) -> Self {
        Self {
            shared: vec![[0.0; 3]; nodes + bubbles.nodes.len()],
            cells: vec![[0.0; 3]; bubbles.cell_count()],
        }
    }

    /// Distributes a force in N at a point over the shape functions.
    fn spread(&mut self, point: Point<'_>, force: [f64; 3], owners: &[usize], bubbles: &BubbleMap) {
        let Self { shared, cells } = self;
        for (&node, shape) in point.nodes.iter().zip(point.shape) {
            add(&mut shared[owners[node]], force.map(|f| shape * f));
        }
        bubbles.spread(
            point.element,
            point.barycentric,
            |face, shape| add(&mut shared[owners.len() + face], force.map(|f| shape * f)),
            |cell, shape| add(&mut cells[cell], force.map(|f| shape * f)),
        );
    }
}

fn check_temperature(
    quantity: &'static str,
    value: f64,
    place: impl Fn() -> String,
) -> Result<(), ElasticError> {
    if value > 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(ElasticError::Temperature { quantity, place: place(), value })
    }
}

/// Assembles the matrix of all nodes and faces.
fn assemble(
    mesh: &Mesh,
    stiffnesses: &Stiffnesses<'_>,
    joints: &Joints<'_>,
    held: &BTreeMap<usize, HeldNode>,
    bubbles: &BubbleMap,
) -> SymmetricMatrix {
    let mut matrix = match mesh.elements() {
        Elements::Tet4(elements) => {
            assemble_elements::<Tet4, 4, 12>(mesh, elements, &TET_1, stiffnesses, joints, held, bubbles)
        }
        Elements::Tet10(elements) => {
            assemble_elements::<Tet10, 10, 30>(mesh, elements, &TET_4, stiffnesses, joints, held, bubbles)
        }
    };
    joints.add_stiffness(&mut matrix, held);
    matrix
}

/// Assembles `∫ Bᵀ D B dV` in the axes of supported nodes, in a matrix with places for the `joints`. `M` is `3 N`.
fn assemble_elements<E: ReferenceElement<3, N>, const N: usize, const M: usize>(
    mesh: &Mesh,
    elements: &[[usize; N]],
    rule: &QuadratureRule<3>,
    stiffnesses: &Stiffnesses<'_>,
    joints: &Joints<'_>,
    held: &BTreeMap<usize, HeldNode>,
    bubbles: &BubbleMap,
) -> SymmetricMatrix {
    let owners = &joints.owners;
    let (with_bubbles, elements_without): (Vec<_>, Vec<_>) =
        (0..elements.len()).partition(|&element| bubbles.of(element).is_some());
    let owned = |&element: &usize| elements[element].map(|node| owners[node]);
    let nodes: Vec<[usize; N]> = elements_without.iter().map(owned).collect();
    let entities = |&element: &usize| -> Vec<usize> {
        let faces = bubbles.of(element).unwrap_or_default().into_iter().flatten();
        owned(&element).into_iter().chain(faces.map(|face| owners.len() + face)).collect()
    };
    let larger: Vec<Vec<usize>> = with_bubbles.iter().map(entities).collect();
    let across = joints.groups();
    let groups = nodes.iter().map(|nodes| &nodes[..]);
    let groups = groups.chain(larger.iter().chain(&across).map(|entities| &entities[..]));
    let mut matrix = SymmetricMatrix::with_block_pattern(owners.len() + bubbles.nodes.len(), 3, groups);
    let unknowns: Vec<[usize; M]> =
        nodes.iter().map(|nodes| std::array::from_fn(|i| 3 * nodes[i / 3] + i % 3)).collect();
    let stiffness = |index: usize| {
        let element = elements_without[index];
        let x = elements[element].map(|node| mesh.nodes()[node]);
        let region = mesh.element_regions()[element];
        let axes = nodes[index].map(|node| held.get(&node).map(|held| held.axes));
        let mut local = [[0.0; M]; M];
        for point in rule.points {
            // The mesh excludes elements without a valid mapping.
            let Ok(map) = map_volume::<E, N>(&x, point.xi) else { return Ok([[f64::NAN; M]; M]) };
            let volume = map.determinant * point.weight;
            let elasticity = stiffnesses.at(region, &elements[element], &E::values(point.xi));
            // Strain by a unit of each unknown, and the stress that it causes.
            let mut strains = [[0.0; 6]; M];
            for (a, gradient) in map.gradients.iter().enumerate() {
                let by_component = strain_matrix(*gradient);
                for i in 0..3 {
                    strains[3 * a + i] = match &axes[a] {
                        Some(axes) => by_component.map(|row| integrate::dot(row, axes[i])),
                        None => by_component.map(|row| row[i]),
                    };
                }
            }
            for b in 0..M {
                let stress = elasticity.map(|row| inner(&row, &strains[b]) * volume);
                for a in 0..=b {
                    local[a][b] += inner(&strains[a], &stress);
                }
            }
        }
        Ok::<_, std::convert::Infallible>(local)
    };
    let Ok(()) = matrix.add(&unknowns, stiffness);

    let unknowns: Vec<_> = with_bubbles
        .iter()
        .map(|&element| {
            unknowns_with_bubbles(&elements[element], bubbles.of(element).unwrap_or_default(), owners)
        })
        .collect();
    let stiffness = |index: usize| {
        let element = with_bubbles[index];
        let (stiffness, _) = stiffness_with_bubbles(mesh, stiffnesses, owners, held, bubbles, element);
        Ok::<_, std::convert::Infallible>(stiffness)
    };
    let Ok(()) = matrix.add(&unknowns, stiffness);
    matrix
}

/// Unknowns of an element with bubbles: those of its nodes and its faces. In place of a face without a bubble, it repeats the unknowns of the
/// first node. All entries of such a face are zero.
fn unknowns_with_bubbles(
    nodes: &[usize],
    faces: [Option<usize>; 4],
    owners: &[usize],
) -> [usize; bubble::UNKNOWNS] {
    std::array::from_fn(|unknown| {
        let entity = match unknown / 3 {
            node @ 0..10 => owners[nodes[node]],
            face => faces[face - 10].map_or(owners[nodes[0]], |face| owners.len() + face),
        };
        3 * entity + unknown % 3
    })
}

fn stiffness_with_bubbles(
    mesh: &Mesh,
    stiffnesses: &Stiffnesses<'_>,
    owners: &[usize],
    held: &BTreeMap<usize, HeldNode>,
    bubbles: &BubbleMap,
    element: usize,
) -> ([[f64; bubble::UNKNOWNS]; bubble::UNKNOWNS], Eliminated) {
    let mut nodes = [0; 10];
    nodes.copy_from_slice(mesh.elements().nodes(element));
    let faces = bubbles.of(element).unwrap_or_default();
    let axes = std::array::from_fn(|i| {
        let entity = match i {
            0..10 => Some(owners[nodes[i]]),
            _ => faces[i - 10].map(|face| owners.len() + face),
        };
        entity.and_then(|entity| held.get(&entity)).map(|held| held.axes)
    });
    let region = mesh.element_regions()[element];
    bubble::Element::new(mesh, &nodes, faces, bubbles.cell(element).is_some())
        .stiffness(|xi| stiffnesses.at(region, &nodes, &Tet10::values(xi)), &axes)
}

/// Centre of a quadratic face in reference coordinates.
fn centre(mesh: &Mesh, nodes: &[usize; 6]) -> [f64; 3] {
    let mut centre = [0.0; 3];
    for (&node, shape) in nodes.iter().zip(bubble::AT_CENTRE) {
        add(&mut centre, mesh.nodes()[node].map(|x| shape * x));
    }
    centre
}

/// Strain in Voigt order, with engineering shear strain, by unit displacements of a node with this gradient of its shape function.
fn strain_matrix([x, y, z]: [f64; 3]) -> [[f64; 3]; 6] {
    [[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z], [0.0, z, y], [z, 0.0, x], [y, x, 0.0]]
}

fn inner(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// A load on a surface would also act on the part of it that the other side of a tie covers.
fn check_untied(mesh: &Mesh, surface: &Surface) -> Result<(), ElasticError> {
    match mesh.tie_at(surface) {
        Some(tie) => Err(ElasticError::TiedSurface { name: surface.name().into(), tie: tie.name().into() }),
        None => Ok(()),
    }
}

/// How the displacement of every node and of the `faces` with bubbles follows a slowly varying one.
fn entities(mesh: &Mesh, owners: &[usize], faces: usize) -> Vec<Entity> {
    let mut entities = corners_and_middles(mesh, owners);
    entities.resize(owners.len() + faces, Entity::Bubble);
    entities
}

/// The nodes whose displacement `nodes` share, each once.
fn owned_nodes(nodes: Vec<usize>, owners: &[usize]) -> Vec<usize> {
    let mut nodes: Vec<_> = nodes.into_iter().map(|node| owners[node]).collect();
    nodes.sort_unstable();
    nodes.dedup();
    nodes
}

fn static_value(
    value: &Value<'_>,
    quantity: &'static str,
    name: &str,
    at: [f64; 3],
) -> Result<f64, ElasticError> {
    let value = match value {
        Value::Uniform(value) => *value,
        Value::Function(function) => function(at),
        Value::Table(_) | Value::History(_) => {
            return Err(ElasticError::TimeDependent { quantity, name: name.into() });
        }
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ElasticError::NotFinite { quantity, name: name.into(), at })
    }
}

fn triple(values: &[f64], node: usize) -> [f64; 3] {
    std::array::from_fn(|i| values[3 * node + i])
}

fn add(sum: &mut [f64; 3], v: [f64; 3]) {
    sum.iter_mut().zip(v).for_each(|(sum, v)| *sum += v);
}

impl std::fmt::Debug for VectorValue<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Uniform(value) => write!(f, "Uniform({value:?})"),
            Self::Function(_) => f.write_str("Function"),
        }
    }
}

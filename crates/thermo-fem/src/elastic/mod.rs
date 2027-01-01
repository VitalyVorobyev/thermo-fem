//! Linear elasticity of assemblies (book chapters "Governing equations" and "Thermo-elasticity").
//!
//! Displacements and strains are small. Stress is positive in tension, in Voigt order xx, yy, zz, yz, xz, xy.

mod motion;
mod support;

use std::collections::{BTreeMap, HashMap};

use crate::assembly::SymmetricMatrix;
use crate::constraint::Elimination;
use crate::element::quadrature::{QuadratureRule, TET_1, TET_4};
use crate::element::{ReferenceElement, Tet4, Tet10, map_volume};
use crate::integrate::{self, Point};
use crate::linsolve::{Factorization, LinearSolver, SolveError, Structure, Unknown};
use crate::material::{Elasticity, Expansion};
use crate::mesh::{Elements, LookupError, Mesh, Region};
use crate::thermal::Value;
pub use motion::RigidMotion;
use support::{HeldNode, largest_displacement};

/// Everything that determines the matrix, and that all load cases share. Keys are names in the mesh.
#[derive(Debug, Clone, Default)]
pub struct ElasticModel {
    /// Elasticity of every region.
    pub elasticities: BTreeMap<String, Elasticity>,
    /// Density in kg/m³ of regions, needed only for gravity.
    pub densities: BTreeMap<String, f64>,
    /// Thermal expansion of regions. Every region needs one if a load case has a temperature.
    pub expansions: BTreeMap<String, Expansion>,
    /// Absolute temperature in K at which a region is free of stress if nothing holds it. Every region needs one if a load case has a temperature.
    pub stress_free_temperatures: BTreeMap<String, f64>,
    /// Supported surfaces and node sets. A node with several names has the supports of all of them.
    pub supports: BTreeMap<String, Support>,
}

/// Directions in which the displacement is prescribed at every node of a surface or node set. The nodes can move freely at right angles to them.
/// Directions of different supports at the same node count as equal if they are less than 1e-5 rad apart, and must otherwise be at least 1e-3 rad apart.
#[derive(Debug, Clone, PartialEq)]
pub struct Support {
    directions: Vec<[f64; 3]>,
}

/// Vector that may depend on the position in m.
#[derive(Clone, Copy)]
pub enum VectorValue<'a> {
    /// The same everywhere.
    Uniform([f64; 3]),
    /// Function of the global coordinates.
    Function(&'a (dyn Fn([f64; 3]) -> [f64; 3] + Sync)),
}

/// Loads and prescribed values of one case. Keys are names in the mesh.
#[derive(Debug, Clone, Default)]
pub struct ElasticLoads<'a> {
    /// Displacement in m of names in [`ElasticModel::supports`]. Only its components along the directions of the support matter, but all must be
    /// finite. Zero where a support is not listed. Two supports of a node must agree in common directions.
    pub displacements: BTreeMap<String, VectorValue<'a>>,
    /// Pressure in Pa on surfaces of the boundary, positive if it pushes on the body.
    pub pressures: BTreeMap<String, Value<'a>>,
    /// Force per area in Pa on surfaces. On an internal surface it acts on both parts together.
    pub tractions: BTreeMap<String, VectorValue<'a>>,
    /// Force in N on every single node of node sets.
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
    /// Elasticity matrix and density of every region of the mesh.
    elasticities: Vec<[[f64; 6]; 6]>,
    densities: Vec<Option<f64>>,
    /// Strain per K in Voigt order and stress-free temperature of every region.
    expansions: Vec<(Option<[f64; 6]>, Option<f64>)>,
    /// Supports and their nodes, each once and as listed in `owners`.
    supports: BTreeMap<String, (Support, Vec<usize>)>,
    /// For every node the one whose displacement it shares. The sides of a split surface move together.
    owners: Vec<usize>,
    held: BTreeMap<usize, HeldNode>,
    /// Matrix of all nodes in the [axes](HeldNode::axes) of their supports, before elimination.
    matrix: SymmetricMatrix,
    elimination: Elimination,
    factorization: Box<dyn Factorization>,
}

/// Displacement field of one load case.
#[derive(Debug, Clone, PartialEq)]
pub struct Displacement {
    /// Displacement in m at every node of the mesh.
    pub values: Vec<[f64; 3]>,
    /// Forces on the body.
    pub forces: ForceBalance,
    /// See [`crate::linsolve::Solution::backward_error`].
    pub backward_error: f64,
}

/// Resultants of the forces on the body in N. Keys are names in the mesh.
#[derive(Debug, Clone, Default, PartialEq)]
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
    /// A region has no elasticity.
    #[error("region `{0}` has no elasticity")]
    MissingElasticity(String),
    /// Gravity acts on a region without density.
    #[error("region `{0}` has no density, which gravity needs")]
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
    /// Too many parts touch only at edges or nodes and are not held on their own. The effort of checking them together grows as the cube of their number.
    #[error("{count} parts hang together only at edges or nodes, but at most {limit} can be checked")]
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
    /// Sum of all forces, zero up to rounding.
    pub fn imbalance(&self) -> [f64; 3] {
        let maps = [
            &self.supports,
            &self.pressures,
            &self.tractions,
            &self.forces,
            &self.body_forces,
            &self.gravity,
        ];
        let mut sum = [0.0; 3];
        maps.into_iter().flat_map(BTreeMap::values).for_each(|force| add(&mut sum, *force));
        sum
    }
}

impl<'a> Elastostatics<'a> {
    /// Checks the model and that its supports hold every part, assembles the matrix and factorizes it.
    ///
    /// Where the mesh is [split](Mesh::split), both sides have the same displacement.
    pub fn new(
        mesh: &'a Mesh,
        model: &ElasticModel,
        solver: &dyn LinearSolver,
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
        for (name, &value) in &model.stress_free_temperatures {
            mesh.find_region(name)?;
            check_temperature("stress-free temperature", value, || format!("region `{name}`"))?;
        }
        let elasticity = |region: &Region| match model.elasticities.get(region.name()) {
            Some(elasticity) => Ok(elasticity.matrix()),
            None => Err(ElasticError::MissingElasticity(region.name().into())),
        };
        let elasticities = mesh.regions().iter().map(elasticity).collect::<Result<Vec<_>, _>>()?;
        let densities = mesh.regions().iter().map(|r| model.densities.get(r.name()).copied()).collect();

        let expansion = |region: &Region| {
            let strain = model.expansions.get(region.name()).map(|expansion| {
                let a = expansion.tensor();
                [a[0][0], a[1][1], a[2][2], 2.0 * a[1][2], 2.0 * a[0][2], 2.0 * a[0][1]]
            });
            (strain, model.stress_free_temperatures.get(region.name()).copied())
        };
        let expansions = mesh.regions().iter().map(expansion).collect();

        let owners = joined_nodes(mesh);
        let mut supports = BTreeMap::new();
        let mut supports_of: BTreeMap<usize, Vec<(&String, &Support)>> = BTreeMap::new();
        for (name, support) in &model.supports {
            let nodes = owned_nodes(mesh.named_nodes(name)?, &owners);
            nodes.iter().for_each(|&node| supports_of.entry(node).or_default().push((name, support)));
            supports.insert(name.clone(), (support.clone(), nodes));
        }
        let hold = |(node, supports)| Ok((node, HeldNode::new(supports, mesh.nodes()[node])?));
        let held = supports_of.into_iter().map(hold).collect::<Result<BTreeMap<_, _>, ElasticError>>()?;
        motion::check_supports(mesh, &owners, &held)?;

        let matrix = match mesh.elements() {
            Elements::Tet4(elements) => {
                assemble::<Tet4, 4, 12>(mesh, elements, &TET_1, &elasticities, &owners, &held)
            }
            Elements::Tet10(elements) => {
                assemble::<Tet10, 10, 30>(mesh, elements, &TET_4, &elasticities, &owners, &held)
            }
        };
        let supported = held.iter().flat_map(|(node, held)| (0..held.count()).map(move |i| 3 * node + i));
        let unused = (0..owners.len()).filter(|&node| owners[node] != node);
        let unused = unused.flat_map(|node| (0..3).map(move |i| 3 * node + i));
        let prescribed: Vec<_> = supported.chain(unused).collect();
        let elimination = Elimination::new(matrix.size(), &prescribed);

        let reduced = elimination.reduce_matrix(&matrix);
        let unknown = |&index: &usize| Unknown { entity: index / 3, component: index % 3 };
        let unknowns: Vec<_> = elimination.free().iter().map(unknown).collect();
        let analysis = solver.analyse(&reduced, &Structure::new(&unknowns, mesh.nodes()))?;
        let factorization = analysis.factorize(reduced)?;
        Ok(Self {
            mesh,
            elasticities,
            densities,
            expansions,
            supports,
            owners,
            held,
            matrix,
            elimination,
            factorization,
        })
    }

    /// Solves one load case.
    pub fn solve(&self, loads: &ElasticLoads<'_>) -> Result<Displacement, ElasticError> {
        let (load, mut forces) = self.load(loads)?;
        let load = self.to_unknowns(&load);
        let prescribed = self.prescribed_values(loads)?;
        let reduced = self.elimination.reduce_load(&self.matrix, &load, &prescribed);
        let solution = self.factorization.solve(&reduced)?;
        let unknowns = self.elimination.expand(&solution.values, &prescribed);

        let reactions = self.elimination.reactions(&self.matrix, &load, &unknowns);
        for (&node, held) in &self.held {
            held.add_reactions(triple(&reactions, node), &mut forces.supports);
        }
        let displacement = |&owner: &usize| {
            let along = triple(&unknowns, owner);
            self.held.get(&owner).map_or(along, |held| held.to_global(along))
        };
        let values = self.owners.iter().map(displacement).collect();
        Ok(Displacement { values, forces, backward_error: solution.backward_error })
    }

    /// Stress in Pa at the four points of [`TET_4`] in every element, for a displacement in m at every node, such as that of [`solve`](Self::solve), and the temperature
    /// of the same load case. The only distinct value of a Tet4 element, which belongs to its mean temperature, is repeated.
    ///
    /// Without a temperature, nothing expands. After a load case with one, this would count the thermal strain as stress.
    pub fn stresses(
        &self,
        displacement: &[[f64; 3]],
        temperature: Option<&[f64]>,
    ) -> Result<Vec<[[f64; 6]; 4]>, ElasticError> {
        let expected = self.mesh.nodes().len();
        if displacement.len() != expected {
            return Err(ElasticError::Size { quantity: "displacement", expected, found: displacement.len() });
        }
        fn run<E: ReferenceElement<3, N>, const N: usize>(
            problem: &Elastostatics<'_>,
            elements: &[[usize; N]],
            rule: &QuadratureRule<3>,
            displacement: &[[f64; 3]],
            heat: Option<&Heat<'_>>,
        ) -> Vec<[[f64; 6]; 4]> {
            let stress = |(element, nodes): (usize, &[usize; N])| {
                let x = nodes.map(|node| problem.mesh.nodes()[node]);
                let region = problem.mesh.element_regions()[element];
                let elasticity = &problem.elasticities[region];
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
                    if let Some(heat) = heat {
                        let thermal = heat.strain(region, nodes, &E::values(rule.points[point].xi));
                        strain.iter_mut().zip(thermal).for_each(|(strain, thermal)| *strain -= thermal);
                    }
                    elasticity.map(|row| inner(&row, &strain))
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
        Ok(match self.mesh.elements() {
            Elements::Tet4(elements) => run::<Tet4, 4>(self, elements, &TET_1, displacement, heat),
            Elements::Tet10(elements) => run::<Tet10, 10>(self, elements, &TET_4, displacement, heat),
        })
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
        let of_region = |(region, &(strain, stress_free)): (&Region, &(Option<_>, Option<_>))| {
            let missing =
                |property| ElasticError::MissingExpansion { region: region.name().into(), property };
            Ok((
                strain.ok_or_else(|| missing("thermal expansion"))?,
                stress_free.ok_or_else(|| missing("stress-free temperature"))?,
            ))
        };
        let regions = self.mesh.regions().iter().zip(&self.expansions).map(of_region);
        Ok(Heat { temperature, regions: regions.collect::<Result<_, ElasticError>>()? })
    }

    /// Adds the forces in N that would cause the thermal strain, `∫ Bᵀ D α (T - T_sf) dV`, with the same points as the stiffness.
    fn add_thermal_load(&self, heat: &Heat<'_>, load: &mut [[f64; 3]]) {
        fn run<E: ReferenceElement<3, N>, const N: usize>(
            problem: &Elastostatics<'_>,
            elements: &[[usize; N]],
            rule: &QuadratureRule<3>,
            heat: &Heat<'_>,
            load: &mut [[f64; 3]],
        ) {
            for (nodes, &region) in elements.iter().zip(problem.mesh.element_regions()) {
                let x = nodes.map(|node| problem.mesh.nodes()[node]);
                for point in rule.points {
                    // The mesh excludes elements without a valid mapping.
                    let Ok(map) = map_volume::<E, N>(&x, point.xi) else { continue };
                    let volume = map.determinant * point.weight;
                    let strain = heat.strain(region, nodes, &E::values(point.xi));
                    let stress = problem.elasticities[region].map(|row| inner(&row, &strain) * volume);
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
            Elements::Tet4(elements) => run::<Tet4, 4>(self, elements, &TET_1, heat, load),
            Elements::Tet10(elements) => run::<Tet10, 10>(self, elements, &TET_4, heat, load),
        }
    }

    /// Force in N on every node, and the resultants of all loads.
    fn load(&self, loads: &ElasticLoads<'_>) -> Result<(Vec<[f64; 3]>, ForceBalance), ElasticError> {
        let mut load = vec![[0.0; 3]; self.owners.len()];
        let mut forces = ForceBalance {
            supports: self.supports.keys().map(|name| (name.clone(), [0.0; 3])).collect(),
            ..Default::default()
        };
        let spread = |point: Point<'_>, force: [f64; 3], load: &mut [[f64; 3]]| {
            for (&node, shape) in point.nodes.iter().zip(point.shape) {
                add(&mut load[self.owners[node]], force.map(|f| shape * f));
            }
        };
        for (name, value) in &loads.pressures {
            let surface = self.mesh.find_surface(name)?;
            if surface.facets().iter().any(|facet| facet.opposite.is_some()) {
                return Err(ElasticError::InternalPressure(name.clone()));
            }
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
            let mut total = [0.0; 3];
            for node in owned_nodes(set.nodes().to_vec(), &self.owners) {
                let force = value.at("force", name, self.mesh.nodes()[node])?;
                add(&mut total, force);
                add(&mut load[node], force);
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
        let mut values = vec![0.0; self.matrix.size()];
        for (&node, held) in &self.held {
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

/// Temperature of a load case, checked.
struct Heat<'t> {
    /// Absolute temperature in K at every node.
    temperature: &'t [f64],
    /// Strain per K and stress-free temperature of every region.
    regions: Vec<([f64; 6], f64)>,
}

impl Heat<'_> {
    /// Strain `α (T - T_sf)` in Voigt order where the nodes of an element have the values `shape` of their shape functions.
    fn strain(&self, region: usize, nodes: &[usize], shape: &[f64]) -> [f64; 6] {
        let (per_kelvin, stress_free) = self.regions[region];
        // The difference first, which loses no digits by adding large numbers.
        let warmer =
            nodes.iter().zip(shape).map(|(&node, shape)| shape * (self.temperature[node] - stress_free));
        let warmer: f64 = warmer.sum();
        per_kelvin.map(|strain| strain * warmer)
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

/// Assembles `∫ Bᵀ D B dV` in the axes of supported nodes. `M` is `3 N`.
fn assemble<E: ReferenceElement<3, N>, const N: usize, const M: usize>(
    mesh: &Mesh,
    elements: &[[usize; N]],
    rule: &QuadratureRule<3>,
    elasticities: &[[[f64; 6]; 6]],
    owners: &[usize],
    held: &BTreeMap<usize, HeldNode>,
) -> SymmetricMatrix {
    let nodes: Vec<[usize; N]> = elements.iter().map(|nodes| nodes.map(|node| owners[node])).collect();
    let groups = nodes.iter().map(|nodes| &nodes[..]);
    let mut matrix = SymmetricMatrix::with_block_pattern(mesh.nodes().len(), 3, groups);
    let unknowns: Vec<[usize; M]> =
        nodes.iter().map(|nodes| std::array::from_fn(|i| 3 * nodes[i / 3] + i % 3)).collect();
    let stiffness = |element: usize| {
        let x = elements[element].map(|node| mesh.nodes()[node]);
        let elasticity = &elasticities[mesh.element_regions()[element]];
        let axes = nodes[element].map(|node| held.get(&node).map(|held| held.axes));
        let mut local = [[0.0; M]; M];
        for point in rule.points {
            // The mesh excludes elements without a valid mapping.
            let Ok(map) = map_volume::<E, N>(&x, point.xi) else { return Ok([[f64::NAN; M]; M]) };
            let volume = map.determinant * point.weight;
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
    matrix
}

/// Strain in Voigt order, with engineering shear strain, by unit displacements of a node with this gradient of its shape function.
fn strain_matrix([x, y, z]: [f64; 3]) -> [[f64; 3]; 6] {
    [[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z], [0.0, z, y], [z, 0.0, x], [y, x, 0.0]]
}

fn inner(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// For every node the first one with the same tag. Splitting a mesh gives every part its own copy of a node, also where it touches the split surface only at
/// an edge, and the copies keep the tag.
fn joined_nodes(mesh: &Mesh) -> Vec<usize> {
    let mut first = HashMap::new();
    mesh.node_tags().iter().enumerate().map(|(node, tag)| *first.entry(tag).or_insert(node)).collect()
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

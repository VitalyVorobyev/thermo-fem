//! Inertia of a body without supports (book chapter "Thermo-elasticity", section "Inertia relief").

use std::collections::{BTreeMap, BTreeSet};

use super::bubble::BubbleMap;
use super::motion::cross;
use super::support::{perpendicular, unit};
use super::{Bubbles, ElasticError, Load, Support, add};
use crate::integrate::{self, dot, length};
use crate::mesh::Mesh;

/// Motion of a body as a whole that the loads cause, starting from rest.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Acceleration {
    /// Mass of the body in kg.
    pub mass: f64,
    /// Centre of mass in m.
    pub centre: [f64; 3],
    /// Acceleration of the centre of mass in m/s².
    pub linear: [f64; 3],
    /// Angular acceleration in rad/s².
    pub angular: [f64; 3],
}

/// Mass of a body and the forces that accelerate it as a whole.
///
/// Mass, moments and forces come from the same integration points, and the shape functions of the nodes contain every rigid motion. So the forces of
/// inertia balance the loads up to rounding, also on curved elements, for which the integrals are not exact.
pub(super) struct Inertia {
    mass: f64,
    centre: [f64; 3],
    /// Inertia tensor about the centre of mass in kg m².
    tensor: [[f64; 3]; 3],
    /// Mass of each region in kg, and its first moment about the centre of mass of the body in kg m.
    regions: Vec<(f64, [f64; 3])>,
    /// Forces that cause a unit of acceleration along each axis, and of angular acceleration about each axis.
    by_motion: [Load; 6],
}

impl Inertia {
    pub fn new(
        mesh: &Mesh,
        densities: &[Option<f64>],
        owners: &[usize],
        bubbles: &BubbleMap,
    ) -> Result<Self, ElasticError> {
        let known = mesh.regions().iter().zip(densities).map(|(region, density)| {
            density.map(|d| (region, d)).ok_or_else(|| ElasticError::MissingDensity(region.name().into()))
        });
        let known = known.collect::<Result<Vec<_>, _>>()?;
        // Far from the origin, products of coordinates would lose digits.
        let start = mesh.nodes()[0];
        let mut regions = Vec::with_capacity(known.len());
        for &(region, density) in &known {
            let (mut mass, mut moment) = (0.0, [0.0; 3]);
            integrate::over_region(mesh, region, |point| {
                mass += density * point.measure;
                add(&mut moment, minus(point.position, start).map(|d| d * density * point.measure));
                Ok::<_, ElasticError>(())
            })?;
            regions.push((mass, moment));
        }
        let mass: f64 = regions.iter().map(|(mass, _)| mass).sum();
        let mut from_start = [0.0; 3];
        regions.iter().for_each(|(_, moment)| add(&mut from_start, moment.map(|m| m / mass)));
        for (mass, moment) in &mut regions {
            add(moment, from_start.map(|c| -c * *mass));
        }
        let centre = std::array::from_fn(|i| start[i] + from_start[i]);

        let mut tensor = [[0.0; 3]; 3];
        let mut by_motion = std::array::from_fn(|_| Load::new(owners.len(), bubbles));
        for &(region, density) in &known {
            integrate::over_region(mesh, region, |point| {
                let mass = density * point.measure;
                let from = minus(point.position, centre);
                for (i, row) in tensor.iter_mut().enumerate() {
                    for (j, entry) in row.iter_mut().enumerate() {
                        let diagonal = if i == j { dot(from, from) } else { 0.0 };
                        *entry += mass * (diagonal - from[i] * from[j]);
                    }
                }
                for (load, motion) in by_motion.iter_mut().zip(rigid_motions(from)) {
                    load.spread(point, motion.map(|v| v * mass), owners, bubbles);
                }
                Ok::<_, ElasticError>(())
            })?;
        }
        Ok(Self { mass, centre, tensor, regions, by_motion })
    }

    /// Adds the forces of inertia to the loads. Returns the acceleration and the force of inertia in N on each region.
    pub fn balance(&self, mesh: &Mesh, load: &mut Load) -> (Acceleration, Vec<[f64; 3]>) {
        // The shape functions of the nodes alone contain the rigid motions, so the forces on bubbles do not count.
        let (mut force, mut moment) = ([0.0; 3], [0.0; 3]);
        for (&x, &f) in mesh.nodes().iter().zip(&load.shared) {
            add(&mut force, f);
            add(&mut moment, cross(minus(x, self.centre), f));
        }
        let (linear, angular) = self.motion(force, moment);
        for (by_unit, size) in self.by_motion.iter().zip(linear.into_iter().chain(angular)) {
            let pairs = load.shared.iter_mut().zip(&by_unit.shared);
            pairs.chain(load.cells.iter_mut().zip(&by_unit.cells)).for_each(|(f, unit)| {
                add(f, unit.map(|unit| -size * unit));
            });
        }
        let of_region = |(mass, moment): &(f64, [f64; 3])| {
            let turning = cross(angular, *moment);
            std::array::from_fn(|i| -linear[i] * mass - turning[i])
        };
        let acceleration = Acceleration { mass: self.mass, centre: self.centre, linear, angular };
        (acceleration, self.regions.iter().map(of_region).collect())
    }

    /// Takes the mean motion of the mass out of a displacement. Bubbles stay as they are, but count in the mean.
    pub fn remove_mean(&self, mesh: &Mesh, owners: &[usize], values: &mut [[f64; 3]], bubbles: &Bubbles) {
        let momentum = self.by_motion.each_ref().map(|load| {
            let (of_nodes, of_faces) = load.shared.split_at(owners.len());
            let work = |forces: &[[f64; 3]], along: &[[f64; 3]]| -> f64 {
                forces.iter().zip(along).map(|(f, u)| dot(*f, *u)).sum()
            };
            // Nodes that share the displacement of another one have no forces of their own.
            work(of_nodes, values) + work(of_faces, &bubbles.faces) + work(&load.cells, &bubbles.elements)
        });
        let [a, b, c, d, e, f] = momentum;
        let (shift, rotation) = self.motion([a, b, c], [d, e, f]);
        for (u, &x) in values.iter_mut().zip(mesh.nodes()) {
            let turned = cross(rotation, minus(x, self.centre));
            *u = std::array::from_fn(|i| u[i] - shift[i] - turned[i]);
        }
    }

    /// Divides a force and a moment about the centre by mass and inertia tensor.
    fn motion(&self, force: [f64; 3], moment: [f64; 3]) -> ([f64; 3], [f64; 3]) {
        (force.map(|f| f / self.mass), solve(&self.tensor, moment))
    }
}

/// Displacements at `from`, relative to the centre, by a unit shift along each axis and a unit rotation about each.
fn rigid_motions([x, y, z]: [f64; 3]) -> [[f64; 3]; 6] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]
}

/// Solves a system with a symmetric positive definite matrix by Cholesky's method, which stays accurate for the small moment of inertia of a thin rod about its axis.
fn solve(matrix: &[[f64; 3]; 3], right: [f64; 3]) -> [f64; 3] {
    let mut lower = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let rest = matrix[i][j] - (0..j).map(|k| lower[i][k] * lower[j][k]).sum::<f64>();
            lower[i][j] = if i == j { rest.sqrt() } else { rest / lower[j][j] };
        }
    }
    let mut x = right;
    for i in 0..3 {
        x[i] = (x[i] - (0..i).map(|k| lower[i][k] * x[k]).sum::<f64>()) / lower[i][i];
    }
    for i in (0..3).rev() {
        x[i] = (x[i] - (i + 1..3).map(|k| lower[k][i] * x[k]).sum::<f64>()) / lower[i][i];
    }
    x
}

/// Three nodes far from each other with supports that prevent the six rigid motions and nothing else: all directions at the first one, those across the line to
/// the first at the second, and that across the plane of all at the third. They carry no force, because the loads are in balance.
///
/// Nodes whose displacement follows from a tie cannot have supports.
pub(super) fn temporary_supports(
    mesh: &Mesh,
    owners: &[usize],
) -> Result<[(usize, Support); 3], ElasticError> {
    let mut tied = BTreeSet::new();
    for tie in mesh.ties() {
        for facet in mesh.find_surface(tie.dependent())?.facets() {
            tied.extend(mesh.face_nodes(facet.face).map(|node| owners[node]));
        }
    }
    let nodes = mesh.nodes();
    let usable: Vec<_> =
        (0..owners.len()).filter(|node| owners[*node] == *node && !tied.contains(node)).collect();
    let farthest = |distance: &dyn Fn([f64; 3]) -> f64| {
        let all = usable.iter().map(|&node| (node, distance(nodes[node])));
        all.max_by(|a, b| a.1.total_cmp(&b.1)).filter(|(_, distance)| *distance > 0.0)
    };
    let find = |distance: &dyn Fn([f64; 3]) -> f64| {
        farthest(distance).map(|(node, _)| node).ok_or(ElasticError::SupportCheck)
    };
    let first = find(&|x| length(minus(x, nodes[0])))?;
    let second = find(&|x| length(minus(x, nodes[first])))?;
    let along = unit(minus(nodes[second], nodes[first]));
    let third = find(&|x| length(perpendicular(minus(x, nodes[first]), &[along])))?;
    let across = unit(perpendicular(minus(nodes[third], nodes[first]), &[along]));
    let normal = cross(along, across);
    Ok([
        (first, Support::fixed()),
        (second, Support::along(&[across, normal])?),
        (third, Support::along(&[normal])?),
    ])
}

/// Largest force of the temporary supports in relation to the sum of the sizes of all nodal loads.
///
/// The forces on the nodes are in balance, also across ties, whose conditions every rigid motion meets. So only rounding in the solution is left. In a rod of 1000 times its thickness it reaches 1e-5 with Poisson's
/// ratio 0.33 and 2.5e-3 with 0.499, where the deflection is wrong by 0.5 %.
const LARGEST_REACTION: f64 = 1e-3;

/// Checks that the temporary supports carry nothing. `loads` is the sum of the sizes of all nodal loads in N, without inertia.
pub(super) fn check_reactions(
    reactions: &BTreeMap<String, [f64; 3]>,
    loads: f64,
) -> Result<(), ElasticError> {
    let largest = reactions.values().map(|f| length(*f)).fold(0.0, f64::max);
    if largest > LARGEST_REACTION * loads { Err(ElasticError::Imprecise) } else { Ok(()) }
}

fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forces_of_temporary_supports() {
        let check = |force: f64| check_reactions(&[("0".into(), [0.0, force, 0.0])].into(), 100.0);
        assert_eq!([0.0, 0.09].map(check), [Ok(()), Ok(())]);
        assert_eq!(check(-0.11), Err(ElasticError::Imprecise));
    }

    #[test]
    fn small_moment_of_inertia() {
        // Thin rod along (1, 2, 2)/3, whose moments are 1e-6 about its axis and 1 across it.
        let axis = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
        let tensor: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| f64::from(i == j) - (1.0 - 1e-6) * axis[i] * axis[j])
        });
        // 2 rad/s² about the axis and 3 about (2, -2, 1)/3.
        let moment = std::array::from_fn(|i| 2e-6 * axis[i] + [2.0, -2.0, 1.0][i]);
        let expected: [f64; 3] = std::array::from_fn(|i| 2.0 * axis[i] + [2.0, -2.0, 1.0][i]);
        let found = solve(&tensor, moment);
        assert!(length(minus(found, expected)) < 1e-9, "{found:?}");
    }
}

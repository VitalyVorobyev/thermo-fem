//! Rigid motions that the supports leave free (book chapter "Thermo-elasticity", section "Supports").
//!
//! The check uses only the geometry. A factorization is no reliable test: rounding can turn the zero pivot of a free body into a small positive one,
//! and the result that follows is wrong but fulfils the equations.

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::fmt;

use faer::{Mat, Side};

use super::support::{HeldNode, perpendicular, unit};
use super::{ElasticError, add};
use crate::element::TET4_FACES;
use crate::integrate::{dot, length};
use crate::mesh::Mesh;

/// Square of the smallest displacement that counts, compared with that of the whole motion. Supports that hold a motion only by a lever arm
/// shorter than 1e-5 of the part do not hold it.
const NEGLIGIBLE: f64 = 1e-10;

/// Motion of a part as a whole, for small displacements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RigidMotion {
    /// Displacement without rotation.
    Translation {
        /// Unit vector.
        direction: [f64; 3],
    },
    /// Rotation about a fixed axis.
    Rotation {
        /// Unit vector along the axis.
        axis: [f64; 3],
        /// Point on the axis in m, the closest one to the centre of the part.
        through: [f64; 3],
    },
    /// Rotation with a displacement along the axis.
    Screw {
        /// Unit vector along the axis.
        axis: [f64; 3],
        /// Point on the axis in m, the closest one to the centre of the part.
        through: [f64; 3],
        /// Displacement along the axis per turn in m, positive for a right-handed screw.
        lead: f64,
    },
}

impl fmt::Display for RigidMotion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Adding zero turns -0 into 0.
        let vector = |v: [f64; 3], unit: f64| v.map(|v| (v / unit).round() * unit + 0.0);
        let direction = |v: [f64; 3]| {
            let [x, y, z] = vector(v, 1e-6);
            match [x, y, z] {
                [1.0, 0.0, 0.0] => "x".to_owned(),
                [0.0, 1.0, 0.0] => "y".to_owned(),
                [0.0, 0.0, 1.0] => "z".to_owned(),
                _ => format!("({x:.6}, {y:.6}, {z:.6})"),
            }
        };
        let point = |v: [f64; 3]| {
            let [x, y, z] = vector(v, 1e-9);
            format!("({x:.6}, {y:.6}, {z:.6}) m")
        };
        match *self {
            Self::Translation { direction: along } => write!(f, "translation along {}", direction(along)),
            Self::Rotation { axis, through } => {
                write!(f, "rotation about {} through {}", direction(axis), point(through))
            }
            Self::Screw { axis, through, lead } => {
                let (axis, through) = (direction(axis), point(through));
                write!(f, "rotation about {axis} through {through} with {lead:.3e} m per turn along it")
            }
        }
    }
}

/// Elements joined by faces, which can only move together. Parts that share just an edge or a node can turn against each other.
struct Part {
    regions: Vec<usize>,
    centre: [f64; 3],
    /// Largest distance of a node from the centre.
    radius: f64,
}

/// Sets that are joined step by step.
struct Groups(Vec<usize>);

impl Groups {
    fn find(&mut self, mut member: usize) -> usize {
        while self.0[member] != member {
            self.0[member] = self.0[self.0[member]];
            member = self.0[member];
        }
        member
    }

    /// Keeps the smaller representative, so that groups are numbered in the order of their first members.
    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        self.0[a.max(b)] = a.min(b);
    }

    /// Number of the group of every member, and the count of groups.
    fn numbered(mut self) -> (Vec<usize>, usize) {
        let mut numbers = vec![0; self.0.len()];
        let mut count = 0;
        for member in 0..numbers.len() {
            let first = self.find(member);
            if first == member {
                numbers[member] = count;
                count += 1;
            } else {
                numbers[member] = numbers[first];
            }
        }
        (numbers, count)
    }
}

/// Reports the first part that can move although nothing deforms. `owners` gives the node whose displacement each node shares.
pub(super) fn check_supports(
    mesh: &Mesh,
    owners: &[usize],
    held: &BTreeMap<usize, HeldNode>,
) -> Result<(), ElasticError> {
    let (parts, parts_of) = connected_parts(mesh, owners);

    // Parts that share nodes influence each other. Each node with its parts is a constraint.
    let mut groups = Groups((0..parts.len()).collect());
    parts_of.values().for_each(|sharing| sharing.iter().for_each(|&part| groups.join(sharing[0], part)));
    let (group_of, count) = groups.numbered();
    let mut members = vec![Vec::new(); count];
    let mut position = vec![0; parts.len()];
    for (part, &group) in group_of.iter().enumerate() {
        position[part] = members[group].len();
        members[group].push(part);
    }

    // For unknowns `v` and `w` of every part, both in m, a node at `x` moves by `v + w × (x - centre) / radius`. The motions that no constraint
    // prevents are the null space of the sum of `row rowᵀ` over all constraints, each a displacement in a direction that must be zero.
    let size = |group: usize| 6 * members[group].len();
    let mut sums: Vec<_> = (0..count).map(|group| vec![0.0; size(group) * size(group)]).collect();
    let mut constrain = |row: &[(usize, [f64; 6])]| {
        let Some(&(first, _)) = row.first() else { return };
        let group = group_of[first];
        for (a, left) in row {
            for (b, right) in row {
                for (i, left) in left.iter().enumerate() {
                    let start = (6 * position[*a] + i) * size(group) + 6 * position[*b];
                    let sums = &mut sums[group][start..start + 6];
                    sums.iter_mut().zip(right).for_each(|(sum, right)| *sum += left * right);
                }
            }
        }
    };
    let row = |part: usize, node: usize, direction: [f64; 3]| {
        let Part { centre, radius, .. } = parts[part];
        let from = std::array::from_fn(|i| (mesh.nodes()[node][i] - centre[i]) / radius);
        let [a, b, c] = direction;
        let [d, e, f] = cross(from, direction);
        [a, b, c, d, e, f]
    };
    for (&node, sharing) in &parts_of {
        if let Some(held) = held.get(&node) {
            for axis in &held.axes[..held.count()] {
                constrain(&[(sharing[0], row(sharing[0], node, *axis))]);
            }
        }
        for &other in &sharing[1..] {
            for axis in HeldNode::fixed_axes() {
                let against = row(other, node, axis).map(|v| -v);
                constrain(&[(sharing[0], row(sharing[0], node, axis)), (other, against)]);
            }
        }
    }

    for (group, sum) in sums.iter().enumerate() {
        let n = size(group);
        let (values, vectors) = eigen(n, |i, j| sum[i * n + j])?;
        // The sum of many constraints has larger rounding errors.
        let trace: f64 = values.iter().sum();
        let limit = NEGLIGIBLE.max(10.0 * f64::EPSILON * trace);
        let free: Vec<_> = (0..n).filter(|&j| values[j] <= limit).collect();
        for (position, &part) in members[group].iter().enumerate() {
            let of_part: Vec<[f64; 6]> =
                free.iter().map(|&j| std::array::from_fn(|i| vectors[(6 * position + i, j)])).collect();
            let motions = rigid_motions(&of_part, &parts[part])?;
            if !motions.is_empty() {
                let name = |&region: &usize| mesh.regions()[region].name().to_owned();
                let Part { regions, centre, .. } = &parts[part];
                return Err(ElasticError::Free {
                    regions: regions.iter().map(name).collect(),
                    centre: *centre,
                    motions,
                });
            }
        }
    }
    Ok(())
}

/// Parts joined by faces, and the parts of every node that owns its displacement.
fn connected_parts(mesh: &Mesh, owners: &[usize]) -> (Vec<Part>, BTreeMap<usize, Vec<usize>>) {
    let elements = mesh.elements();
    let mut faces = Vec::with_capacity(4 * elements.len());
    for element in 0..elements.len() {
        for face in TET4_FACES {
            let mut corners = face.map(|corner| owners[elements.nodes(element)[corner]]);
            corners.sort_unstable();
            faces.push((corners, element));
        }
    }
    faces.sort_unstable();
    let mut groups = Groups((0..elements.len()).collect());
    for pair in faces.windows(2) {
        if pair[0].0 == pair[1].0 {
            groups.join(pair[0].1, pair[1].1);
        }
    }
    let (part_of, count) = groups.numbered();

    let mut regions = vec![Vec::new(); count];
    let mut nodes = Vec::new();
    for (element, &part) in part_of.iter().enumerate() {
        let region = mesh.element_regions()[element];
        if !regions[part].contains(&region) {
            regions[part].push(region);
        }
        nodes.extend(elements.nodes(element).iter().map(|&node| (owners[node], part)));
    }
    nodes.sort_unstable();
    nodes.dedup();

    let mut centres = vec![([0.0; 3], 0.0); count];
    for &(node, part) in &nodes {
        add(&mut centres[part].0, mesh.nodes()[node]);
        centres[part].1 += 1.0;
    }
    let of_part = |(regions, (sum, count)): (_, ([f64; 3], f64))| Part {
        regions,
        centre: sum.map(|sum| sum / count),
        radius: 0.0,
    };
    let mut parts: Vec<_> = regions.into_iter().zip(centres).map(of_part).collect();
    let mut parts_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (node, part) in nodes {
        let Part { centre, radius, .. } = &mut parts[part];
        let from = std::array::from_fn(|i| mesh.nodes()[node][i] - centre[i]);
        *radius = radius.max(length(from));
        parts_of.entry(node).or_default().push(part);
    }
    (parts, parts_of)
}

/// Independent motions that span those with the given components `v` and `w`, along the global axes where possible.
fn rigid_motions(motions: &[[f64; 6]], part: &Part) -> Result<Vec<RigidMotion>, ElasticError> {
    // Orthonormal basis of the motions of this part. Others in its group may move without it.
    let (values, vectors) = eigen(6, |i, j| motions.iter().map(|m| m[i] * m[j]).sum())?;
    let basis: Vec<([f64; 3], [f64; 3])> = (0..6)
        .filter(|&j| values[j] > NEGLIGIBLE)
        .map(|j| (std::array::from_fn(|i| vectors[(i, j)]), std::array::from_fn(|i| vectors[(3 + i, j)])))
        .collect();

    // Motions without rotation, and others with perpendicular rotations of unit length.
    let (values, vectors) = eigen(basis.len(), |i, j| dot(basis[i].1, basis[j].1))?;
    let (mut translations, mut rotations) = (Vec::new(), Vec::new());
    for (j, &value) in values.iter().enumerate() {
        let (mut v, mut w) = ([0.0; 3], [0.0; 3]);
        for (i, motion) in basis.iter().enumerate() {
            add(&mut v, motion.0.map(|c| c * vectors[(i, j)]));
            add(&mut w, motion.1.map(|c| c * vectors[(i, j)]));
        }
        if value <= NEGLIGIBLE {
            translations.push(unit(v));
        } else {
            rotations.push((v.map(|c| c / value.sqrt()), w.map(|c| c / value.sqrt())));
        }
    }

    let axes: Vec<_> = rotations.iter().map(|rotation| rotation.1).collect();
    let rotation = |axis: [f64; 3]| {
        let mut v = [0.0; 3];
        for (shift, other) in &rotations {
            add(&mut v, shift.map(|c| c * dot(*other, axis)));
        }
        // Free translations can be added in any amount.
        let v = perpendicular(v, &translations);
        let to_axis = cross(axis, v);
        let through = std::array::from_fn(|i| part.centre[i] + part.radius * to_axis[i]);
        let pitch = dot(v, axis);
        if pitch * pitch <= NEGLIGIBLE {
            RigidMotion::Rotation { axis, through }
        } else {
            RigidMotion::Screw { axis, through, lead: TAU * pitch * part.radius }
        }
    };
    let along = aligned(&translations).into_iter().map(|direction| RigidMotion::Translation { direction });
    Ok(along.chain(aligned(&axes).into_iter().map(rotation)).collect())
}

/// Orthonormal basis of the space that the orthonormal `vectors` span, as close to the global axes as possible.
fn aligned(vectors: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let mut basis: Vec<[f64; 3]> = Vec::new();
    for _ in vectors {
        let projections = HeldNode::fixed_axes().map(|axis| {
            let mut projection = [0.0; 3];
            vectors.iter().for_each(|v| add(&mut projection, v.map(|c| c * dot(*v, axis))));
            perpendicular(projection, &basis)
        });
        let longest = projections.into_iter().reduce(|a, b| if length(b) > length(a) + 1e-9 { b } else { a });
        basis.extend(longest.map(unit));
    }
    basis
}

/// Eigenvalues in ascending order and eigenvectors as columns.
fn eigen(n: usize, value: impl Fn(usize, usize) -> f64) -> Result<(Vec<f64>, Mat<f64>), ElasticError> {
    if n == 0 {
        return Ok((Vec::new(), Mat::zeros(0, 0)));
    }
    let matrix = Mat::from_fn(n, n, value);
    let found = matrix.self_adjoint_eigen(Side::Lower).map_err(|_| ElasticError::SupportCheck)?;
    let values = found.S().column_vector().iter().copied().collect();
    Ok((values, found.U().to_owned()))
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

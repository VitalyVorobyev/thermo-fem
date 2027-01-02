//! Rigid motions that the supports leave free (book chapter "Thermo-elasticity", section "Supports").
//!
//! The check uses only the geometry. A factorization is no reliable test: rounding can turn the zero pivot of a free body into a small positive one,
//! and the result that follows is wrong but fulfils the equations.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;
use std::fmt;

use faer::{Mat, Side};
use rayon::prelude::*;

use super::joint::Contact;
use super::support::{HeldNode, perpendicular, unit};
use super::{ElasticError, add};
use crate::element::TET4_FACES;
use crate::integrate::{dot, length};
use crate::mesh::Mesh;

/// Smallest displacement that counts, compared with that of the whole motion: supports that hold a motion only by a lever arm shorter than
/// this fraction of the part do not hold it. Directions of supports may be rounded to six decimals.
const SMALLEST: f64 = 1e-5;

/// The same for sums of squares.
const NEGLIGIBLE: f64 = SMALLEST * SMALLEST;

/// Largest number of parts that are checked together, which takes a few seconds.
const MOST_PARTS: usize = 500;

/// Rows that are collected before the decisive ones are selected.
const MANY: usize = 10_000;

/// Motion of a part as a whole, for small displacements.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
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

/// A few of the constraints `rows` that together prevent the same motions, each the one that the motions left by those before violate most.
///
/// A sum over all constraints would let rounding errors grow with the number of nodes, and the result would depend on the mesh. Here it depends on the
/// largest displacement that a motion has anywhere along a direction held.
fn decisive<R: AsRef<[f64]> + AsMut<[f64]> + Clone>(rows: &[R]) -> Vec<R> {
    let product = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    let mut rest = rows.to_vec();
    let mut selected = Vec::new();
    while selected.len() < rows.first().map_or(0, |row| row.as_ref().len()) {
        let sizes = rest.iter().map(|row| product(row.as_ref(), row.as_ref())).enumerate();
        let Some((largest, size)) = sizes.max_by(|a, b| a.1.total_cmp(&b.1)) else { break };
        if size <= NEGLIGIBLE {
            break;
        }
        selected.push(rows[largest].clone());
        let mut axis = rest[largest].clone();
        axis.as_mut().iter_mut().for_each(|v| *v /= size.sqrt());
        let axis = axis.as_ref();
        for row in &mut rest {
            let along = product(row.as_ref(), axis);
            row.as_mut().iter_mut().zip(axis).for_each(|(v, axis)| *v -= along * axis);
        }
    }
    selected
}

/// Constraints on the motion of one part.
#[derive(Clone, Default)]
struct Constraints(Vec<[f64; 6]>);

impl Constraints {
    fn push(&mut self, row: [f64; 6]) {
        if self.0.len() >= MANY {
            self.select();
        }
        self.0.push(row);
    }

    fn select(&mut self) {
        self.0 = decisive(&self.0);
    }

    /// Whether they hold the part without the help of others, once the decisive ones are selected.
    fn hold(&self) -> bool {
        self.0.len() == 6
    }
}

/// Conditions between several parts. A row has six entries for each of them.
struct Coupling {
    parts: Vec<usize>,
    rows: Vec<Vec<f64>>,
}

/// Reports the first part that can move although nothing deforms. `owners` gives the node whose displacement each node shares, and `ties` conditions between
/// nodes: sums of their displacements along vectors that are zero. `contacts` are the facets of joints that give way.
pub(super) fn check_supports(
    mesh: &Mesh,
    owners: &[usize],
    held: &BTreeMap<usize, HeldNode>,
    ties: &[Vec<(usize, [f64; 3])>],
    contacts: &[Contact],
) -> Result<(), ElasticError> {
    let tied = ties.iter().flatten().map(|(node, _)| *node).collect();
    let (parts, parts_of, part_of) = connected_parts(mesh, owners, held, &tied);

    // For unknowns `v` and `w` of every part, both in m, a node at `x` moves by `v + w × (x - centre) / radius`. A row gives its displacement in one
    // direction, which a support or another part prescribes.
    let row = |part: usize, node: usize, direction: [f64; 3]| {
        let Part { centre, radius, .. } = parts[part];
        let from = std::array::from_fn(|i| (mesh.nodes()[node][i] - centre[i]) / radius);
        let [a, b, c] = direction;
        let [d, e, f] = cross(from, direction);
        [a, b, c, d, e, f]
    };
    let mut constraints = vec![Constraints::default(); parts.len()];
    let mut shared = vec![Vec::new(); parts.len()];
    for (&node, sharing) in &parts_of {
        if let Some(held) = held.get(&node) {
            for axis in &held.axes[..held.count()] {
                sharing.iter().for_each(|&part| constraints[part].push(row(part, node, *axis)));
            }
        }
        if sharing.len() > 1 {
            sharing.iter().for_each(|&part| shared[part].push(node));
        }
    }
    constraints.iter_mut().for_each(Constraints::select);
    let mut by_ties: BTreeMap<Vec<usize>, Vec<Vec<f64>>> = BTreeMap::new();
    for condition in ties {
        let mut by_part = BTreeMap::new();
        for (node, direction) in condition {
            // Conditions for shared nodes make the displacements of all their parts equal.
            let Some(&part) = parts_of.get(node).and_then(|sharing| sharing.first()) else { continue };
            let sum = by_part.entry(part).or_insert([0.0; 6]);
            sum.iter_mut().zip(row(part, *node, *direction)).for_each(|(sum, v)| *sum += v);
        }
        let rows = by_ties.entry(by_part.keys().copied().collect()).or_default();
        rows.push(by_part.into_values().flatten().collect());
    }
    let mut by_ties: Vec<_> =
        by_ties.into_iter().map(|(parts, rows)| Coupling { parts, rows: decisive(&rows) }).collect();
    by_ties.extend(by_joints(&parts, &part_of, contacts)?);
    let mut ties_of = vec![Vec::new(); parts.len()];
    for (index, coupling) in by_ties.iter().enumerate() {
        coupling.parts.iter().for_each(|&part| ties_of[part].push(index));
    }

    // A part that is held on its own fixes all its nodes, which may hold others in turn.
    let mut fixed: Vec<usize> = (0..parts.len()).filter(|&part| constraints[part].hold()).collect();
    while let Some(part) = fixed.pop() {
        let mut changed = BTreeSet::new();
        for &node in &shared[part] {
            for &other in parts_of.get(&node).into_iter().flatten() {
                if !constraints[other].hold() || changed.contains(&other) {
                    let rows = HeldNode::fixed_axes().map(|axis| row(other, node, axis));
                    rows.into_iter().for_each(|row| constraints[other].push(row));
                    changed.insert(other);
                }
            }
        }
        // So does a tie, once it has only one other part that can move.
        for Coupling { parts, rows } in ties_of[part].iter().map(|&tie| &by_ties[tie]) {
            let mut loose = (0..parts.len()).filter(|&i| !constraints[parts[i]].hold());
            if let (Some(i), None) = (loose.next(), loose.next()) {
                let of_part = |row: &Vec<f64>| std::array::from_fn(|k| row[6 * i + k]);
                rows.iter().for_each(|row| constraints[parts[i]].push(of_part(row)));
                changed.insert(parts[i]);
            }
        }
        for other in changed {
            constraints[other].select();
            if constraints[other].hold() {
                fixed.push(other);
            }
        }
    }

    // The others can still hold each other where they share nodes.
    let is_loose = |part: &usize| !constraints[*part].hold();
    let mut couplings: BTreeMap<(usize, usize), Vec<[f64; 12]>> = BTreeMap::new();
    let mut groups = Groups((0..parts.len()).collect());
    for (&node, sharing) in parts_of.iter().filter(|(_, sharing)| sharing.len() > 1) {
        let mut loose = sharing.iter().copied().filter(is_loose);
        let Some(first) = loose.next() else { continue };
        for other in loose {
            groups.join(first, other);
            let rows = couplings.entry((first, other)).or_default();
            for axis in HeldNode::fixed_axes() {
                let (a, b) = (row(first, node, axis), row(other, node, axis));
                rows.push(std::array::from_fn(|i| if i < 6 { a[i] } else { -b[i - 6] }));
            }
        }
    }
    let mut all: Vec<_> = couplings
        .into_iter()
        .map(|((first, other), rows)| Coupling {
            parts: vec![first, other],
            rows: decisive(&rows).iter().map(|row| row.to_vec()).collect(),
        })
        .collect();
    for Coupling { parts, rows } in by_ties {
        let loose: Vec<_> = (0..parts.len()).filter(|&i| is_loose(&parts[i])).collect();
        let Some(&first) = loose.first() else { continue };
        loose.iter().for_each(|&i| groups.join(parts[first], parts[i]));
        let of_loose = |row: Vec<f64>| loose.iter().flat_map(|&i| row[6 * i..6 * i + 6].to_vec()).collect();
        let rows = rows.into_iter().map(of_loose).collect();
        all.push(Coupling { parts: loose.iter().map(|&i| parts[i]).collect(), rows });
    }
    let (group_of, count) = groups.numbered();
    let mut members = vec![Vec::new(); count];
    (0..parts.len()).filter(is_loose).for_each(|part| members[group_of[part]].push(part));
    let mut couplings_of = vec![Vec::new(); count];
    for coupling in &all {
        couplings_of[group_of[coupling.parts[0]]].push(coupling);
    }

    for (members, couplings) in members.iter().zip(&couplings_of) {
        if members.len() > MOST_PARTS {
            return Err(ElasticError::DependentParts { count: members.len(), limit: MOST_PARTS });
        }
        // The free motions are the null space of the sum of `row rowᵀ`.
        let n = 6 * members.len();
        let start = |part: usize| 6 * members.partition_point(|&member| member < part);
        let mut sum = Mat::<f64>::zeros(n, n);
        let mut add_row = |row: &[(usize, f64)]| {
            for &(i, a) in row {
                row.iter().for_each(|&(j, b)| sum[(i, j)] += a * b);
            }
        };
        for &part in members {
            for row in &constraints[part].0 {
                add_row(&std::array::from_fn::<_, 6, _>(|i| (start(part) + i, row[i])));
            }
        }
        for Coupling { parts, rows } in couplings {
            for row in rows {
                let entry = |(i, &v): (usize, &f64)| (start(parts[i / 6]) + i % 6, v);
                add_row(&row.iter().enumerate().map(entry).collect::<Vec<_>>());
            }
        }
        let (values, vectors) = eigen(&sum)?;
        let free: Vec<_> = (0..n).filter(|&j| values[j] <= NEGLIGIBLE).collect();
        for &part in members {
            let component = |j: usize| std::array::from_fn(|i| vectors[(start(part) + i, j)]);
            let of_part: Vec<[f64; 6]> = free.iter().map(|&j| component(j)).collect();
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

/// Motions of the parts on both sides of each joint against each other that the joint prevents.
///
/// For a relative motion `d(x) = v + w × (x - c) / ρ` with the centre `c` and the radius `ρ` of the joint, `mᵀ C m` with `m = (v, w)` is the integral of the square of the displacement
/// that the joint resists, `n·d` or all of `d`, divided by its area. Every eigenvector of `C` is a motion that is either prevented or free.
///
/// The normals of a mesh deviate from those of the smooth surface that it stands for. So a ball in a cavity of flat faces is not quite free to turn, although that of a smooth one is, and the result would depend on
/// the mesh. If the normals are uncertain by the angle `δ`, `n·d` is uncertain by up to `δ |d|`. A motion counts as free if that explains all of its square.
fn by_joints(parts: &[Part], part_of: &[usize], contacts: &[Contact]) -> Result<Vec<Coupling>, ElasticError> {
    let mut between: BTreeMap<(usize, [usize; 2]), Vec<&Contact>> = BTreeMap::new();
    for contact in contacts {
        let mut sides = contact.elements.map(|element| part_of[element]);
        sides.sort_unstable();
        // The sides of a slit belong to one part.
        if sides[0] != sides[1] {
            between.entry((contact.joint, sides)).or_default().push(contact);
        }
    }
    let mut couplings = Vec::new();
    for ((_, sides), contacts) in between {
        let points = || contacts.iter().flat_map(|c| c.points.iter().map(move |point| (*c, point)));
        let area: f64 = points().map(|(_, point)| point.2).sum();
        let mut centre = [0.0; 3];
        points().for_each(|(_, (x, _, a))| add(&mut centre, x.map(|x| x * a / area)));
        let from = |x: [f64; 3], origin: [f64; 3]| -> [f64; 3] { std::array::from_fn(|i| x[i] - origin[i]) };
        let radius = points().map(|(_, (x, ..))| length(from(*x, centre))).fold(0.0, f64::max);
        // Components along a direction at a place by unit motions.
        let along = |direction: [f64; 3], from: [f64; 3], radius: f64| {
            let [a, b, c] = direction;
            let [d, e, f] = cross(from.map(|x| x / radius), direction);
            [a, b, c, d, e, f]
        };
        let (mut resisted, mut uncertain) = (Mat::<f64>::zeros(6, 6), Mat::<f64>::zeros(6, 6));
        let add_square = |sum: &mut Mat<f64>, row: [f64; 6], weight: f64| {
            for i in 0..6 {
                (0..6).for_each(|j| sum[(i, j)] += weight * row[i] * row[j]);
            }
        };
        for (contact, (x, normal, a)) in points() {
            let (from, weight) = (from(*x, centre), a / area);
            let all = HeldNode::fixed_axes().map(|axis| along(axis, from, radius));
            if contact.slides {
                add_square(&mut resisted, along(*normal, from, radius), weight);
                let weight = weight * contact.uncertainty.powi(2);
                all.into_iter().for_each(|row| add_square(&mut uncertain, row, weight));
            } else {
                all.into_iter().for_each(|row| add_square(&mut resisted, row, weight));
            }
        }
        let (values, vectors) = eigen(&resisted)?;
        let mut rows = Vec::new();
        for (j, value) in values.into_iter().enumerate() {
            let motion: [f64; 6] = std::array::from_fn(|i| vectors[(i, j)]);
            let error: f64 = (0..6)
                .flat_map(|i| (0..6).map(move |k| (i, k)))
                .map(|(i, k)| motion[i] * uncertain[(i, k)] * motion[k])
                .sum();
            if value <= NEGLIGIBLE + error {
                continue;
            }
            // The component of the relative motion along this one, from the motions of both parts. Scaled to the displacement that is prevented.
            let [a, b, c, d, e, f] = motion.map(|m| m * value.sqrt());
            let of_part = |part: usize, sign: f64| {
                let Part { centre: own, radius: size, .. } = &parts[part];
                let mut row = along([a, b, c], from(centre, *own), *size);
                row[3..].iter_mut().zip([d, e, f]).for_each(|(row, turn)| *row += turn * radius / size);
                row.map(|v| sign * v)
            };
            rows.push([of_part(sides[0], 1.0), of_part(sides[1], -1.0)].concat());
        }
        couplings.push(Coupling { parts: sides.to_vec(), rows });
    }
    Ok(couplings)
}

/// Parts joined by faces, the parts of every node that is held or `tied` or belongs to several, and the part of every element.
fn connected_parts(
    mesh: &Mesh,
    owners: &[usize],
    held: &BTreeMap<usize, HeldNode>,
    tied: &BTreeSet<usize>,
) -> (Vec<Part>, BTreeMap<usize, Vec<usize>>, Vec<usize>) {
    let elements = mesh.elements();
    let faces_of = |element: usize| {
        TET4_FACES.map(|face| {
            let mut corners = face.map(|corner| owners[elements.nodes(element)[corner]]);
            corners.sort_unstable();
            (corners, element)
        })
    };
    let mut faces: Vec<_> = (0..elements.len()).into_par_iter().flat_map_iter(faces_of).collect();
    faces.par_sort_unstable();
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
    nodes.par_sort_unstable();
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
    for &(node, part) in &nodes {
        let Part { centre, radius, .. } = &mut parts[part];
        let from = std::array::from_fn(|i| mesh.nodes()[node][i] - centre[i]);
        *radius = radius.max(length(from));
    }
    let needed =
        |all: &&[(usize, usize)]| all.len() > 1 || held.contains_key(&all[0].0) || tied.contains(&all[0].0);
    let of_node = |all: &[(usize, usize)]| (all[0].0, all.iter().map(|&(_, part)| part).collect());
    let parts_of = nodes.chunk_by(|a, b| a.0 == b.0).filter(needed).map(of_node).collect();
    (parts, parts_of, part_of)
}

/// Independent motions that span those with the given components `v` and `w`, along the global axes where possible.
fn rigid_motions(motions: &[[f64; 6]], part: &Part) -> Result<Vec<RigidMotion>, ElasticError> {
    // Orthonormal basis of the motions of this part. Others in its group may move without it.
    let (values, vectors) = eigen(&Mat::from_fn(6, 6, |i, j| motions.iter().map(|m| m[i] * m[j]).sum()))?;
    let basis: Vec<([f64; 3], [f64; 3])> = (0..6)
        .filter(|&j| values[j] > NEGLIGIBLE)
        .map(|j| (std::array::from_fn(|i| vectors[(i, j)]), std::array::from_fn(|i| vectors[(3 + i, j)])))
        .collect();

    // Motions without rotation, and others with perpendicular rotations of unit length.
    let (values, vectors) =
        eigen(&Mat::from_fn(basis.len(), basis.len(), |i, j| dot(basis[i].1, basis[j].1)))?;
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
fn eigen(matrix: &Mat<f64>) -> Result<(Vec<f64>, Mat<f64>), ElasticError> {
    if matrix.nrows() == 0 {
        return Ok((Vec::new(), Mat::zeros(0, 0)));
    }
    let found = matrix.self_adjoint_eigen(Side::Lower).map_err(|_| ElasticError::SupportCheck)?;
    let values = found.S().column_vector().iter().copied().collect();
    Ok((values, found.U().to_owned()))
}

pub(super) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

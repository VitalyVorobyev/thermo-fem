//! Rigid motions that the supports leave free (book chapter "Thermo-elasticity", section "Supports").
//!
//! The check uses only the geometry. A factorization is no reliable test: rounding can turn the zero pivot of a free body into a small positive one,
//! and the result that follows is wrong but fulfils the equations.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;
use std::fmt;

use faer::{Mat, Side};
use rayon::prelude::*;

use super::joint::{CurvedFacet, Joints};
use super::seat;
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

/// Largest number of free motions for which the seats are weighed against each other, and number of attempts.
const MOST_WEIGHED: usize = 100;
const MOST_ROUNDS: usize = 20;

/// Part of the largest square of a displacement below which a part does not take part in a motion in doubt.
const SMALL_SHARE: f64 = 0.01;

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
pub(super) struct Groups(Vec<usize>);

impl Groups {
    /// Every member is a set of its own.
    pub fn new(count: usize) -> Self {
        Self((0..count).collect())
    }

    /// The smallest member of the set of `member`.
    pub fn find(&mut self, mut member: usize) -> usize {
        while self.0[member] != member {
            self.0[member] = self.0[self.0[member]];
            member = self.0[member];
        }
        member
    }

    /// Keeps the smaller representative, so that groups are numbered in the order of their first members.
    pub fn join(&mut self, a: usize, b: usize) {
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

    /// Those of a part that cannot move at all.
    fn all() -> Self {
        Self((0..6).map(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 })).collect())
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

/// Smooth curved surface on which parts slide without friction, by the pairs of parts that meet there, the smaller number first.
type CurvedSeat = BTreeMap<[usize; 2], Meeting>;

/// Facets of a curved seat between two parts.
#[derive(Clone, Default)]
struct Meeting {
    joints: BTreeSet<String>,
    facets: usize,
    /// Whether smooth facets surround a corner.
    is_surrounded: bool,
    /// Area in m².
    area: f64,
    /// Sums of `row rowᵀ` with the twelve unknowns of both parts, for the directions in which the seat holds motions and for those in which its mesh leaves this in doubt.
    sums: [[[f64; 12]; 12]; 2],
}

/// The same sums for the motions in question, by the area.
struct Judgement {
    holds: Mat<f64>,
    doubts: Mat<f64>,
}

/// Judges the columns of `motions`, in which the unknowns of a part begin at the row `start`, or all others are zero if there is none.
fn judge<'s>(
    seats: impl Iterator<Item = &'s CurvedSeat>,
    motions: &Mat<f64>,
    start: impl Fn(usize) -> Option<usize>,
) -> Vec<Judgement> {
    let m = motions.ncols();
    let (mut judged, mut small) = (Vec::<Judgement>::new(), Vec::new());
    let mut add_unit = |meetings: &[(&[usize; 2], &Meeting)]| {
        let area: f64 = meetings.iter().map(|(_, meeting)| meeting.area).sum();
        let mut sums = [Mat::zeros(m, m), Mat::zeros(m, m)];
        for (pair, meeting) in meetings {
            let starts = pair.map(&start);
            let local =
                Mat::from_fn(12, m, |i, j| starts[i / 6].map_or(0.0, |start| motions[(start + i % 6, j)]));
            for (sum, of_pair) in sums.iter_mut().zip(&meeting.sums) {
                *sum += local.transpose() * Mat::from_fn(12, 12, |i, j| of_pair[i][j] / area) * &local;
            }
        }
        let [holds, doubts] = sums;
        match judged.first_mut() {
            // With many motions, one sum for all seats saves much time and memory.
            Some(all) if m > MOST_WEIGHED => {
                all.holds += holds;
                all.doubts += doubts;
            }
            _ => judged.push(Judgement { holds, doubts }),
        }
    };
    let mut large = Vec::new();
    for seat in seats {
        let here = seat.iter().filter(|(pair, _)| pair.iter().any(|&part| start(part).is_some()));
        let here: Vec<_> = here.collect();
        let is_surrounded = here.iter().any(|(_, meeting)| meeting.is_surrounded);
        if is_surrounded && here.iter().map(|(_, meeting)| meeting.facets).sum::<usize>() >= seat::MANY {
            large.push(here);
        } else {
            small.extend(here);
        }
    }
    // Small ones get no factor of their own, because a few facets can seem to hold what the whole seat leaves free.
    // They are judged with the largest between the same parts, or else together.
    small.retain(|&(pair, meeting)| {
        let area = |unit: &[(&[usize; 2], &Meeting)]| {
            unit.iter().filter(|(other, _)| *other == pair).map(|(_, meeting)| meeting.area).sum::<f64>()
        };
        let largest = large.iter_mut().max_by(|a, b| area(a).total_cmp(&area(b)));
        let largest = largest.filter(|unit| area(unit) > 0.0);
        largest.map(|unit| unit.push((pair, meeting))).is_none()
    });
    large.iter().for_each(|unit| add_unit(unit));
    if !small.is_empty() {
        add_unit(&small);
    }
    judged
}

/// Reports the first part that can move although nothing deforms, neither parts nor `joints`. `ties` gives conditions between
/// nodes: sums of their displacements along vectors that are zero.
pub(super) fn check_supports(
    mesh: &Mesh,
    joints: &Joints<'_>,
    held: &BTreeMap<usize, HeldNode>,
    ties: &[Vec<(usize, [f64; 3])>],
) -> Result<(), ElasticError> {
    let tied = ties.iter().flatten().map(|(node, _)| *node).chain(joints.nodes()).collect();
    let (parts, part_of, parts_of) = connected_parts(mesh, &joints.owners, held, &tied);

    // For unknowns `v` and `w` of every part, both in m, a node at `x` moves by `v + w × (x - centre) / radius`. A row gives its displacement in one
    // direction, which a support or another part prescribes.
    let row_at = |part: usize, x: [f64; 3], direction: [f64; 3]| {
        let Part { centre, radius, .. } = parts[part];
        let from = std::array::from_fn(|i| (x[i] - centre[i]) / radius);
        let [a, b, c] = direction;
        let [d, e, f] = cross(from, direction);
        [a, b, c, d, e, f]
    };
    let row = |part: usize, node: usize, direction: [f64; 3]| row_at(part, mesh.nodes()[node], direction);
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
    let mut add_condition = |condition: &[(usize, [f64; 3])]| {
        let mut by_part = BTreeMap::new();
        for (node, direction) in condition {
            // Conditions for shared nodes make the displacements of all their parts equal.
            let Some(&part) = parts_of.get(node).and_then(|sharing| sharing.first()) else { continue };
            let sum = by_part.entry(part).or_insert([0.0; 6]);
            sum.iter_mut().zip(row(part, *node, *direction)).for_each(|(sum, v)| *sum += v);
        }
        let rows = by_ties.entry(by_part.keys().copied().collect()).or_default();
        if rows.len() >= MANY {
            *rows = decisive(rows);
        }
        rows.push(by_part.into_values().flatten().collect());
    };
    ties.iter().for_each(|condition| add_condition(condition));
    joints.for_each_condition(add_condition);
    let by_ties: Vec<_> =
        by_ties.into_iter().map(|(parts, rows)| Coupling { parts, rows: decisive(&rows) }).collect();
    let mut ties_of = vec![Vec::new(); parts.len()];
    for (index, coupling) in by_ties.iter().enumerate() {
        coupling.parts.iter().for_each(|&part| ties_of[part].push(index));
    }

    let mut seats: BTreeMap<usize, CurvedSeat> = BTreeMap::new();
    let mut seats_at = vec![BTreeSet::new(); parts.len()];
    for CurvedFacet { joint, facet, curve } in joints.curved() {
        let Some(opposite) = facet.opposite else { continue };
        let mut pair = [facet.face, opposite].map(|face| part_of[face.element]);
        pair.sort_unstable();
        if pair[0] == pair[1] {
            continue;
        }
        pair.iter().for_each(|&part| _ = seats_at[part].insert(curve.patch));
        let meeting = seats.entry(curve.patch).or_default().entry(pair).or_default();
        if !meeting.joints.contains(joint) {
            meeting.joints.insert(joint.to_owned());
        }
        let (holds, doubts) = seat::directions(mesh, facet, curve);
        meeting.facets += 1;
        meeting.is_surrounded |= curve.is_surrounded;
        meeting.area += holds.iter().map(|hold| hold.weight).sum::<f64>();
        for (directions, sum) in [holds, doubts].into_iter().zip(&mut meeting.sums) {
            for seat::Direction { at, along, weight } in directions {
                let [a, b] = pair.map(|part| row_at(part, at, along));
                let row: [f64; 12] = std::array::from_fn(|i| if i < 6 { a[i] } else { -b[i - 6] });
                for (sums, a) in sum.iter_mut().zip(row) {
                    sums.iter_mut().zip(row).for_each(|(sum, b)| *sum += weight * a * b);
                }
            }
        }
    }
    // Whether the curved seats on parts that are held prevent all motions that the other constraints of a part leave.
    let is_held_by_seats = |part: usize, constraints: &[Constraints]| -> Result<bool, ElasticError> {
        let rows = &constraints[part].0;
        let (values, vectors) = eigen(&products(rows))?;
        let free: Vec<_> = (0..6).filter(|&j| values[j] <= NEGLIGIBLE).collect();
        let free = Mat::from_fn(6, free.len(), |i, j| vectors[(i, free[j])]);
        let on_held = |pair: &&[usize; 2]| {
            pair.contains(&part) && pair.iter().all(|&other| other == part || constraints[other].hold())
        };
        let here: Vec<CurvedSeat> = seats_at[part]
            .iter()
            .map(|patch| {
                let meetings = seats[patch].iter().filter(|(pair, _)| on_held(pair));
                meetings.map(|(pair, meeting)| (*pair, meeting.clone())).collect()
            })
            .collect();
        let judged = judge(here.iter(), &free, |other| (other == part).then_some(0));
        let [definite, doubtful] = not_held(&judged, free.ncols())?;
        Ok(definite.ncols() + doubtful.ncols() == 0)
    };

    // A part that is held on its own fixes all its nodes, which may hold others in turn.
    let mut fixed: Vec<usize> = (0..parts.len()).filter(|&part| constraints[part].hold()).collect();
    let mut on_seats: BTreeSet<usize> = (0..parts.len()).filter(|&part| !seats_at[part].is_empty()).collect();
    loop {
        let Some(part) = fixed.pop() else {
            let Some(part) = on_seats.pop_first() else { break };
            if !constraints[part].hold() && is_held_by_seats(part, &constraints)? {
                constraints[part] = Constraints::all();
                fixed.push(part);
            }
            continue;
        };
        on_seats.extend(seats_at[part].iter().flat_map(|patch| seats[patch].keys()).flatten());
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
            if !seats_at[other].is_empty() {
                on_seats.insert(other);
            }
            if constraints[other].hold() {
                fixed.push(other);
            }
        }
    }

    // The others can still hold each other where they share nodes.
    let is_loose = |part: &usize| !constraints[*part].hold();
    let mut couplings: BTreeMap<(usize, usize), Vec<[f64; 12]>> = BTreeMap::new();
    let mut groups = Groups::new(parts.len());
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
    for [a, b] in seats.values().flat_map(|seat| seat.keys()) {
        if is_loose(a) && is_loose(b) {
            groups.join(*a, *b);
        }
    }
    let (group_of, count) = groups.numbered();
    // A seat can reach parts that do not hold each other, because a fixed one lies between them.
    let mut seats_of = vec![Vec::new(); count];
    for seat in seats.values() {
        let loose: BTreeSet<_> =
            seat.keys().flatten().filter(|&part| is_loose(part)).map(|&part| group_of[part]).collect();
        loose.into_iter().for_each(|group| seats_of[group].push(seat));
    }
    let mut members = vec![Vec::new(); count];
    (0..parts.len()).filter(is_loose).for_each(|part| members[group_of[part]].push(part));
    let mut couplings_of = vec![Vec::new(); count];
    for coupling in &all {
        couplings_of[group_of[coupling.parts[0]]].push(coupling);
    }

    for ((members, couplings), seats) in members.iter().zip(&couplings_of).zip(&seats_of) {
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
        let free = Mat::from_fn(n, free.len(), |i, j| vectors[(i, free[j])]);
        let place = |part: usize| members.binary_search(&part).is_ok().then(|| start(part));
        let judged = judge(seats.iter().copied(), &free, place);
        let [definite, doubtful] = not_held(&judged, free.ncols())?.map(|left| &free * left);

        let of_part = |motions: &Mat<f64>, part: usize| -> Vec<[f64; 6]> {
            let component = |j: usize| std::array::from_fn(|i| motions[(start(part) + i, j)]);
            (0..motions.ncols()).map(component).collect()
        };
        // What the motions in doubt add for a part to those that it has in any case.
        let added = |part: usize| -> Result<(Vec<[f64; 6]>, f64), ElasticError> {
            let (values, axes) = eigen(&products(&of_part(&definite, part)))?;
            let mut motions = of_part(&doubtful, part);
            for motion in &mut motions {
                for j in (0..6).filter(|&j| values[j] > NEGLIGIBLE) {
                    let along: f64 = (0..6).map(|i| motion[i] * axes[(i, j)]).sum();
                    (0..6).for_each(|i| motion[i] -= along * axes[(i, j)]);
                }
            }
            let size = eigen(&products(&motions))?.0.into_iter().fold(0.0, f64::max);
            Ok((motions, size))
        };
        // Motions in doubt follow the facets, so that parts that are held seem to move a little too.
        let added = members.iter().map(|&part| added(part)).collect::<Result<Vec<_>, _>>()?;
        let least = (SMALL_SHARE * added.iter().map(|(_, size)| *size).fold(0.0, f64::max)).max(NEGLIGIBLE);
        for (&part, (added, size)) in members.iter().zip(added) {
            let mut motions = of_part(&definite, part);
            let is_doubtful = size > least;
            if is_doubtful {
                motions.extend(added);
            }
            let motions =
                rigid_motions(&motions, &parts[part], if is_doubtful { least } else { NEGLIGIBLE })?;
            if !motions.is_empty() {
                let name = |&region: &usize| mesh.regions()[region].name().to_owned();
                let Part { regions, centre, .. } = &parts[part];
                let (regions, centre) = (regions.iter().map(name).collect(), *centre);
                if !is_doubtful {
                    return Err(ElasticError::Free { regions, centre, motions });
                }
                let names = |is_here: &dyn Fn(&[usize; 2]) -> bool| -> BTreeSet<String> {
                    let here = seats.iter().copied().flatten().filter(|(pair, _)| is_here(pair));
                    here.flat_map(|(_, meeting)| &meeting.joints).cloned().collect()
                };
                let mut joints = names(&|pair| pair.contains(&part));
                if joints.is_empty() {
                    joints = names(&|_| true);
                }
                let joints = joints.into_iter().collect();
                return Err(ElasticError::CurvedSeat { joints, regions, centre, motions });
            }
        }
    }
    Ok(())
}

/// Smallest ratio between the eigenvalues of a weighted sum at which the smallest still has at least three digits.
const LEAST_RATIO: f64 = 1e-12;

/// Of `m` motions, those that no seat touches and those that no seat is known to hold. Both are given as orthonormal combinations.
///
/// This relies on one assumption, which experiments support and nothing proves: the doubt of a seat is at least its hold for every motion that it leaves free.
/// Then so is the sum over all seats for a motion that all of them leave free, with any positive factor for each.
/// Motions are held if there are factors with which the sum of the holds is larger for all of them. This looks for such factors: it raises those of
/// the seats that hold a motion in question, because others without a bearing on it may cause the doubt.
fn not_held(seats: &[Judgement], m: usize) -> Result<[Mat<f64>; 2], ElasticError> {
    let mut sum = Mat::<f64>::zeros(m, m);
    seats.iter().for_each(|Judgement { holds, doubts }| sum += holds + doubts);
    let (values, vectors) = eigen(&sum)?;
    let (definite, others): (Vec<_>, Vec<_>) = (0..m).partition(|&j| values[j] <= NEGLIGIBLE);
    let columns = |which: &[usize]| Mat::from_fn(m, which.len(), |i, j| vectors[(i, which[j])]);
    let (definite, others) = (columns(&definite), columns(&others));
    // The seats reach all the others, so that the sums below are positive definite.
    let m = others.ncols();
    let reached = |matrix: &Mat<f64>| others.transpose() * matrix * &others;
    let seats: Vec<_> = seats
        .iter()
        .map(|seat| Judgement { holds: reached(&seat.holds), doubts: reached(&seat.doubts) })
        .collect();

    let mut factors = vec![1.0; seats.len()];
    let mut best: Option<Vec<Vec<f64>>> = None;
    // There is nothing to weigh with a single seat.
    for _ in 0..if seats.len() > 1 { MOST_ROUNDS } else { 1 } {
        let (mut holds, mut sum) = (Mat::<f64>::zeros(m, m), Mat::<f64>::zeros(m, m));
        for (seat, &factor) in seats.iter().zip(&factors) {
            holds += faer::Scale(factor) * &seat.holds;
            sum += faer::Scale(factor) * (&seat.holds + &seat.doubts);
        }
        // In this basis, the sum of both is the identity, so that an eigenvalue is the share of the holds in it.
        let (values, vectors) = eigen(&sum)?;
        // Large factors can hide a motion that the seats hardly touch in the rounding errors of the others.
        let is_rounding = m > 0 && values[0] <= LEAST_RATIO * values[m - 1];
        if best.is_some() && is_rounding {
            break;
        }
        let basis = Mat::from_fn(m, m, |i, j| vectors[(i, j)] / values[j].max(NEGLIGIBLE).sqrt());
        let (shares, combinations) = eigen(&(basis.transpose() * &holds * &basis))?;
        let motions = &basis * &combinations;
        let in_doubt = (0..m).filter(|&j| shares[j] <= 0.5).map(|j| {
            let size = (0..m).map(|i| motions[(i, j)].powi(2)).sum::<f64>().sqrt();
            (0..m).map(|i| motions[(i, j)] / size).collect()
        });
        let in_doubt: Vec<Vec<f64>> = in_doubt.collect();
        let holding = |motion: &Vec<f64>| -> Vec<usize> {
            let square = |matrix: &Mat<f64>| -> f64 {
                let of_row = |i: usize| (0..m).map(|j| matrix[(i, j)] * motion[j]).sum::<f64>();
                (0..m).map(|i| motion[i] * of_row(i)).sum()
            };
            let all = seats.iter().enumerate();
            all.filter(|(_, seat)| square(&seat.holds) > square(&seat.doubts)).map(|(k, _)| k).collect()
        };
        let raised = (seats.len() > 1)
            .then(|| in_doubt.iter().map(holding).find(|holding| !holding.is_empty()))
            .flatten();
        if best.as_ref().is_none_or(|best| in_doubt.len() < best.len()) {
            best = Some(in_doubt);
        }
        let Some(raised) = raised else { break };
        raised.into_iter().for_each(|seat| factors[seat] *= 2.0);
    }
    let best = best.unwrap_or_default();
    let (_, axes) = eigen(&Mat::from_fn(m, m, |i, j| best.iter().map(|v| v[i] * v[j]).sum()))?;
    // Eigenvalues come in rising order, and the motions in doubt are independent.
    let doubtful = Mat::from_fn(m, best.len(), |i, j| axes[(i, m - best.len() + j)]);
    Ok([definite, others * doubtful])
}

/// Parts joined by faces, the part of every element, and the parts of every node that is held or `tied` or belongs to several.
fn connected_parts(
    mesh: &Mesh,
    owners: &[usize],
    held: &BTreeMap<usize, HeldNode>,
    tied: &BTreeSet<usize>,
) -> (Vec<Part>, Vec<usize>, BTreeMap<usize, Vec<usize>>) {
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
    let mut groups = Groups::new(elements.len());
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
    (parts, part_of, parts_of)
}

/// Sum of `m mᵀ`.
fn products(motions: &[[f64; 6]]) -> Mat<f64> {
    Mat::from_fn(6, 6, |i, j| motions.iter().map(|m| m[i] * m[j]).sum())
}

/// Independent motions that span those with the given components `v` and `w`, along the global axes where possible. Those with squares up to `least` do not count.
fn rigid_motions(motions: &[[f64; 6]], part: &Part, least: f64) -> Result<Vec<RigidMotion>, ElasticError> {
    // Orthonormal basis of the motions of this part. Others in its group may move without it.
    let (values, vectors) = eigen(&products(motions))?;
    let basis: Vec<([f64; 3], [f64; 3])> = (0..6)
        .filter(|&j| values[j] > least)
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

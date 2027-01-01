//! Order of elimination by nested dissection (book chapter "Linear solvers").

use rayon::prelude::*;

use super::Structure;
use crate::assembly::SymmetricMatrix;

/// Parts of at most this many entities are not divided further.
const SMALL: usize = 12;
/// Smallest share of the entities of a part on each side of a cut, before the separator is taken out of one of them. So neither side has more than the rest, 70 %.
const SHARE: f64 = 0.3;
/// Cost of unequal sides: a cut that gives one of them the excess s over half of the entities is as good as one in the middle whose separator is larger by the factor `1 + UNEQUAL s²`.
const UNEQUAL: f64 = 4.0;
/// Position of entities that do not belong to the part.
const OUTSIDE: usize = usize::MAX;

/// Unknowns in the order of their elimination.
///
/// The entities are divided in two at a plane across one of the axes. Those of one side with a neighbour on the other are the separator: without them, nothing connects
/// the rest of both sides. A few exchanges with their neighbours make it smaller. Both sides are ordered first, each in the same way, and the separator last, so that eliminating one side does not fill rows of the other.
///
/// The coordinates only matter for the size of the factor. The order is valid for any.
pub(super) fn order(matrix: &SymmetricMatrix, structure: &Structure<'_>) -> Vec<usize> {
    let graph = Graph::new(matrix, structure);
    let mut entities: Vec<usize> = (0..graph.unknowns.len()).collect();
    let mut position = vec![OUTSIDE; entities.len()];
    divide(&graph, &mut entities, &mut position);
    entities.iter().flat_map(|&entity| &graph.unknowns[entity]).copied().collect()
}

/// Entities that have unknowns, and which of them the matrix connects.
struct Graph {
    places: Vec<[f64; 3]>,
    unknowns: Vec<Vec<usize>>,
    neighbours: Vec<Vec<usize>>,
}

impl Graph {
    fn new(matrix: &SymmetricMatrix, structure: &Structure<'_>) -> Self {
        let mut index = vec![OUTSIDE; structure.coordinates.len()];
        let (mut places, mut unknowns) = (Vec::new(), Vec::<Vec<usize>>::new());
        for (i, unknown) in structure.unknowns.iter().enumerate() {
            let entity = &mut index[unknown.entity];
            if *entity == OUTSIDE {
                *entity = places.len();
                places.push(structure.coordinates[unknown.entity]);
                unknowns.push(Vec::new());
            }
            unknowns[*entity].push(i);
        }
        let connected = |(entity, rows): (usize, &Vec<usize>)| {
            let columns = rows.iter().flat_map(|&row| matrix.row(row).map(|(column, _)| column));
            let others = columns.map(|column| index[structure.unknowns[column].entity]);
            let mut others: Vec<usize> = others.filter(|&other| other != entity).collect();
            others.sort_unstable();
            others.dedup();
            others
        };
        let neighbours = unknowns.par_iter().enumerate().map(connected).collect();
        Self { places, unknowns, neighbours }
    }
}

/// Orders the entities of a part. `position` is a work array, [`OUTSIDE`] everywhere before and after.
fn divide(graph: &Graph, part: &mut [usize], position: &mut [usize]) {
    if part.len() <= SMALL {
        return;
    }
    let along = |axis| Division::new(graph, part, axis, position);
    let [x, y, z] = [0, 1, 2].map(along);
    let mut best = x;
    for other in [y, z] {
        if other.cost() < best.cost() {
            best = other;
        }
    }
    let [below, above, separator] =
        [Place::Below, Place::Above, Place::Separator].map(|place| best.all(place));
    let sorted = below.iter().chain(&above).chain(&separator);
    part.iter_mut().zip(sorted).for_each(|(entity, &new)| *entity = new);
    divide(graph, &mut part[..below.len()], position);
    divide(graph, &mut part[below.len()..][..above.len()], position);
}

#[derive(Clone, Copy, PartialEq)]
enum Place {
    Below,
    Above,
    Separator,
}

/// Entities of a part with their places after a cut.
struct Division {
    entities: Vec<usize>,
    places: Vec<Place>,
}

impl Division {
    /// Cuts a part across an axis. `position` is as for [`divide`].
    fn new(graph: &Graph, part: &[usize], axis: usize, position: &mut [usize]) -> Self {
        let mut entities = part.to_vec();
        let place = |entity: usize| graph.places[entity][axis];
        // Entities at the same place are in the order of their numbers, whatever the method of sorting.
        entities.sort_unstable_by(|&a, &b| place(a).total_cmp(&place(b)).then(a.cmp(&b)));
        entities.iter().enumerate().for_each(|(i, &entity)| position[entity] = i);
        // First and last position of each entity and its neighbours.
        let reach = |(i, &entity): (usize, &usize)| {
            let neighbours = graph.neighbours[entity].iter().map(|&other| position[other]);
            let inside = neighbours.filter(|&other| other != OUTSIDE);
            inside.fold([i, i], |[first, last], other| [first.min(other), last.max(other)])
        };
        let reach: Vec<[usize; 2]> = entities.iter().enumerate().map(reach).collect();
        let (cut, is_below) = best_cut(&reach);
        let place = |(i, &[first, last]): (usize, &[usize; 2])| match i < cut {
            true if is_below && last >= cut => Place::Separator,
            true => Place::Below,
            false if !is_below && first < cut => Place::Separator,
            false => Place::Above,
        };
        let places = reach.iter().enumerate().map(place).collect();
        let mut division = Self { entities, places };
        division.refine(graph, position);
        division.entities.iter().for_each(|&entity| position[entity] = OUTSIDE);
        division
    }

    /// Moves entities out of the separator. Irregular meshes have no plane without elements across it, so that the separator is ragged and thicker than necessary.
    ///
    /// An entity can move to one side if its neighbours on the other replace it. That is done if none or one has to, and with one only if the sides become more equal. So every
    /// move makes the separator smaller or the sides more equal, and the search ends.
    fn refine(&mut self, graph: &Graph, position: &[usize]) {
        let mut separator: Vec<usize> =
            (0..self.places.len()).filter(|&i| self.places[i] == Place::Separator).collect();
        let [mut below, mut above] =
            [Place::Below, Place::Above].map(|place| self.places.iter().filter(|p| **p == place).count());
        // As after the cut. Otherwise a few entities could be split off a large part again and again.
        let largest = self.places.len() - smallest_side(self.places.len());
        // Entities that come into the separator are looked at after the others.
        let mut next = 0;
        while let Some(&i) = separator.get(next) {
            next += 1;
            if self.places[i] != Place::Separator {
                continue;
            }
            let (to, other) =
                if below <= above { (Place::Below, Place::Above) } else { (Place::Above, Place::Below) };
            let neighbours = |place| {
                let all = graph.neighbours[self.entities[i]].iter().map(|&entity| position[entity]);
                all.filter(|&n| n != OUTSIDE && self.places[n] == place).take(2).collect::<Vec<_>>()
            };
            let replacing = neighbours(other);
            // The smaller side grows by one and the larger one shrinks by one.
            if let [replacement] = replacing[..] {
                if below.abs_diff(above) > 1 {
                    self.places[i] = to;
                    self.places[replacement] = Place::Separator;
                    separator.push(replacement);
                    if to == Place::Below {
                        (below, above) = (below + 1, above - 1)
                    } else {
                        (below, above) = (below - 1, above + 1)
                    };
                }
            } else if replacing.is_empty() {
                self.places[i] = to;
                if to == Place::Below {
                    below += 1
                } else {
                    above += 1
                };
            } else if below.max(above) < largest && neighbours(to).is_empty() {
                self.places[i] = other;
                if other == Place::Below {
                    below += 1
                } else {
                    above += 1
                };
            }
        }
    }

    fn all(&self, wanted: Place) -> Vec<usize> {
        self.entities
            .iter()
            .zip(&self.places)
            .filter(|(_, place)| **place == wanted)
            .map(|(&entity, _)| entity)
            .collect()
    }

    fn cost(&self) -> f64 {
        let [below, above, separator] = [Place::Below, Place::Above, Place::Separator]
            .map(|wanted| self.places.iter().filter(|place| **place == wanted).count() as f64);
        cost(separator, (below - above) / (2.0 * self.places.len() as f64))
    }
}

/// Smallest number of entities of a part on one side of a cut.
fn smallest_side(count: usize) -> usize {
    ((count as f64 * SHARE) as usize).max(1)
}

/// Cost of a separator if one side has the given share more than half of all entities.
fn cost(separator: f64, excess: f64) -> f64 {
    separator * (1.0 + UNEQUAL * excess * excess)
}

/// Cut with the smallest separator, from the first and last position that each position is connected to. Returns the number of positions below the cut, and whether the separator
/// lies below it.
fn best_cut(reach: &[[usize; 2]]) -> (usize, bool) {
    let count = reach.len();
    // Position i belongs to the separator below the cuts i + 1 to `last`, and to the one above the cuts `first + 1` to i. These are the changes of both sizes from one cut to the next.
    let mut changes = vec![[0_isize; 2]; count + 1];
    for (i, &[first, last]) in reach.iter().enumerate() {
        changes[i + 1][0] += 1;
        changes[last + 1][0] -= 1;
        changes[first + 1][1] += 1;
        changes[i + 1][1] -= 1;
    }
    let lowest = smallest_side(count);
    let mut sizes = [0_isize; 2];
    let mut best = (f64::INFINITY, lowest, true);
    for (cut, change) in changes.iter().enumerate().take(count - lowest + 1) {
        for side in 0..2 {
            sizes[side] += change[side];
            let cost = cost(sizes[side] as f64, cut as f64 / count as f64 - 0.5);
            if cut >= lowest && cost < best.0 {
                best = (cost, cut, side == 0);
            }
        }
    }
    (best.1, best.2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linsolve::Unknown;

    /// Any connections must give an order with every unknown once, also those that no mesh has.
    #[test]
    fn every_graph_has_an_order() {
        const COUNT: usize = 1000;
        let random = |i: usize| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 20;
        let everything: Vec<usize> = (0..COUNT).collect();
        let hub: Vec<[usize; 2]> = (1..COUNT).map(|i| [0, i]).collect();
        let pairs: Vec<[usize; 2]> =
            (0..3 * COUNT).map(|i| [random(2 * i) % COUNT, random(2 * i + 1) % COUNT]).collect();
        let halves = [&everything[..COUNT / 2], &everything[COUNT / 2..]];
        for (name, groups) in [
            ("all connected", vec![&everything[..]]),
            ("two halves", halves.to_vec()),
            ("one hub", hub.iter().map(|pair| &pair[..]).collect()),
            ("random", pairs.iter().map(|pair| &pair[..]).collect()),
            ("nothing connected", vec![]),
        ] {
            let matrix = SymmetricMatrix::with_pattern(COUNT, groups);
            let unknowns: Vec<_> = (0..COUNT).map(|i| Unknown { entity: i / 2, component: i % 2 }).collect();
            let coordinates: Vec<_> = (0..COUNT / 2).map(|i| [i as f64, (i % 7) as f64, 0.0]).collect();
            let mut order = order(&matrix, &Structure::new(&unknowns, &coordinates));
            order.sort_unstable();
            assert_eq!(order, everything, "{name}");
        }
    }

    /// Coordinates that have nothing to do with the connections must not make one side much larger than the other, because the time would then grow with the square of the size.
    #[test]
    fn no_side_gets_most_of_a_part() {
        const N: usize = 16;
        let all = 0..N * N * N;
        let cells: Vec<Vec<usize>> = all
            .clone()
            .map(|n| {
                let steps = [(n % N, 1), (n / N % N, N), (n / (N * N), N * N)];
                let ahead = steps.into_iter().filter(|&(i, _)| i + 1 < N).map(|(_, step)| n + step);
                std::iter::once(n).chain(ahead).collect()
            })
            .collect();
        let matrix = SymmetricMatrix::with_pattern(N * N * N, cells.iter().map(|cell| &cell[..]));
        let unknowns: Vec<_> = all.clone().map(|entity| Unknown { entity, component: 0 }).collect();
        let arbitrary = |n: usize| (n.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f64;
        // A corner of the grid comes first, so that a few nodes lie below the cut without a neighbour above it.
        let is_corner = |n: usize| [n % N, n / N % N, n / (N * N)].iter().all(|&i| i < 4);
        let mixed = |n: usize| [if is_corner(n) { -1.0 } else { arbitrary(n) }; 3];
        for place in [&mixed as &dyn Fn(usize) -> [f64; 3], &|n| [arbitrary(n); 3], &|_| [0.0; 3]] {
            let coordinates: Vec<_> = all.clone().map(place).collect();
            let graph = Graph::new(&matrix, &Structure::new(&unknowns, &coordinates));
            let part: Vec<usize> = all.clone().collect();
            let division = Division::new(&graph, &part, 0, &mut vec![OUTSIDE; part.len()]);
            for side in [Place::Below, Place::Above] {
                let count = division.all(side).len();
                assert!(count <= part.len() * 7 / 10 + 1, "{count} of {}", part.len());
            }
        }
    }

    /// A plane of nodes separates two parts of a grid. A few nodes near it are shifted, so that they lie on the wrong side of every plane.
    #[test]
    fn ragged_separators_become_smooth() {
        const N: usize = 11;
        let node = |i: usize, j: usize, k: usize| i + 2 * N * (j + N * k);
        let all = || (0..N * N * 2 * N).map(|n| [n % (2 * N), n / (2 * N) % N, n / (2 * N * N)]);
        let mut cells = Vec::new();
        for [i, j, k] in all().filter(|&[i, j, k]| i + 1 < 2 * N && j + 1 < N && k + 1 < N) {
            cells.push([node(i, j, k), node(i + 1, j, k), node(i, j + 1, k), node(i, j, k + 1)]);
        }
        let matrix = SymmetricMatrix::with_pattern(2 * N * N * N, cells.iter().map(|cell| &cell[..]));
        let unknowns: Vec<_> = (0..matrix.size()).map(|entity| Unknown { entity, component: 0 }).collect();
        let shifted = |[i, j, k]: [usize; 3]| {
            let shift = if (j + 3 * k) % 5 == 0 { 1.3 } else { 0.0 };
            [i as f64 + shift, j as f64, k as f64]
        };
        let coordinates: Vec<_> = all().map(shifted).collect();
        let graph = Graph::new(&matrix, &Structure::new(&unknowns, &coordinates));
        let part: Vec<usize> = (0..matrix.size()).collect();
        let mut position = vec![OUTSIDE; part.len()];
        let division = Division::new(&graph, &part, 0, &mut position);
        let separator = division.all(Place::Separator);
        // The cut alone has up to one further node for each of the shifted ones, a fifth of all.
        assert!(separator.len() <= N * N, "{} nodes instead of {}", separator.len(), N * N);
        for (&entity, place) in division.entities.iter().zip(&division.places) {
            let is_opposite = |&other: &usize| {
                let other =
                    division.places[division.entities.iter().position(|e| *e == other).expect("inside")];
                other != *place && other != Place::Separator
            };
            assert!(*place == Place::Separator || !graph.neighbours[entity].iter().any(is_opposite));
        }
        assert!(position.iter().all(|p| *p == OUTSIDE));
    }

    #[test]
    fn the_best_cut_has_the_smallest_separator() {
        // Positions 0 to 9 in a chain.
        let mut reach: Vec<[usize; 2]> =
            (0..10_usize).map(|i| [i.saturating_sub(1), (i + 1).min(9)]).collect();
        // Every cut needs one position, and the middle is best.
        assert_eq!(best_cut(&reach).0, 5);
        // With a connection of 2 and 8, all cuts from 4 to 7 need two. Below the cut 3, position 2 alone is enough.
        reach[2][1] = 8;
        reach[8][0] = 2;
        assert_eq!(best_cut(&reach), (3, true));
    }
}

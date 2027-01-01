//! Conjugate gradients with a multigrid cycle as the preconditioner, see the book chapter "Linear solvers".

mod aggregation;
mod smoother;
mod sparse;

use std::sync::{Arc, OnceLock};

use aggregation::{aggregate, rigid_aggregates, smoothed};
use smoother::{Smoother, residual};
use sparse::{Rows, Sparse};

use super::cholesky::{CholeskyAnalysis, CholeskyFactorization};
use super::conjugate_gradients::{add_scaled, iterate};
use super::{
    Analysis, Entity, Factorization, LinearSolver, Solution, SolveError, Structure, Unknown, check_finite,
    check_size, check_structure, solve_checked, solve_scaled,
};
use crate::assembly::{Pattern, SymmetricMatrix};

/// Number of rigid motions: three translations and three rotations.
const MOTIONS: usize = 6;

/// Values of the rigid motions at one unknown.
type Motion = [f64; MOTIONS];

/// Connections from this part of the largest possible strength on count as strong when the first level of aggregates is built. Half of it for the next one, and so on: on coarse levels, every node
/// has many weak connections, and with the same limit, aggregates would hardly grow while the matrix becomes dense.
const STRONG: f64 = 0.08;

/// Largest number of unknowns for the direct solver on the last level.
const DIRECT: usize = 3000;

/// A level with more than this part of the unknowns of the one before is not worth it. The direct solver then takes the one before.
const SHRINKING: f64 = 0.7;

/// If a level does not shrink, weaker connections count as strong, down to this limit. Below it, nodes are nearly independent.
const WEAKEST: f64 = 1e-4;

/// Factors for the estimates of the largest eigenvalues in further attempts, if the first one shows that an estimate is too low.
const MARGINS: [f64; 2] = [1.5, 3.0];

/// Conjugate gradients with a multigrid preconditioner, for large elastic problems.
///
/// Coarser levels describe slow changes of the displacement: first linear elements on the same mesh, then groups of nodes that move like rigid bodies. The number of iterations hardly grows with the size of
/// the model, and memory and time only in proportion to it. Thin adhesive layers and large differences in stiffness are no problem. It takes many iterations if thin parts
/// of flat elements can bend freely, and for [nearly incompressible](crate::elastic::Formulation::NearlyIncompressible) regions. Use [`SparseCholesky`](super::SparseCholesky) there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Multigrid {
    /// Largest number of iterations for one load. The default is 10 000: most models need less than 100, but plates of cells 30 times wider than high took 2400. It also applies to the arbitrary load with which the first solution checks that the matrix holds every part, and which can need more iterations than the given one.
    pub max_iterations: usize,
}

impl Default for Multigrid {
    fn default() -> Self {
        Self { max_iterations: 10_000 }
    }
}

struct MultigridAnalysis {
    solver: Multigrid,
    pattern: Arc<Pattern>,
    nodes: Vec<usize>,
    coordinates: Vec<[f64; 3]>,
    motions: Vec<Motion>,
    /// From the unknowns of linear elements to those of quadratic ones.
    corners: Option<Corners>,
    /// Unknowns that depend on each other strongly, in ascending order, and the analysis of their part of the matrix.
    coupled: Option<(Vec<usize>, CholeskyAnalysis)>,
}

/// Coarse level of the nodes at the corners of elements.
struct Corners {
    nodes: Vec<usize>,
    coordinates: Vec<[f64; 3]>,
    motions: Vec<Motion>,
    prolongation: Sparse,
}

struct Level {
    matrix: SymmetricMatrix,
    smoother: Smoother,
    /// From the next level to this one.
    prolongation: Sparse,
    restriction: Sparse,
}

struct Hierarchy {
    solver: Multigrid,
    levels: Vec<Level>,
    last: CholeskyFactorization,
    /// Result of [`check_held`], once it is needed.
    held: OnceLock<Result<(), SolveError>>,
}

impl LinearSolver for Multigrid {
    fn analyse(
        &self,
        matrix: &SymmetricMatrix,
        structure: &Structure<'_>,
    ) -> Result<Box<dyn Analysis>, SolveError> {
        Ok(Box::new(MultigridAnalysis::new(*self, matrix, structure)?))
    }
}

impl MultigridAnalysis {
    fn new(
        solver: Multigrid,
        matrix: &SymmetricMatrix,
        structure: &Structure<'_>,
    ) -> Result<Self, SolveError> {
        check_structure(matrix, structure)?;
        let unknowns = structure.unknowns;
        // Consecutive unknowns of the same entity belong together.
        let groups = unknowns.chunk_by(|a, b| a.entity == b.entity);
        let mut nodes = vec![0];
        groups.clone().for_each(|group| nodes.push(nodes[nodes.len() - 1] + group.len()));
        let coordinates = groups.map(|group| structure.coordinates[group[0].entity]).collect();
        let motions = motions(structure);
        let corners = corners(structure, &nodes, &motions);
        let pattern = Arc::clone(matrix.pattern());
        let coupled: Vec<_> =
            (0..unknowns.len()).filter(|&i| structure.coupled.contains(&unknowns[i].entity)).collect();
        let coupled = if coupled.is_empty() {
            None
        } else {
            let unknowns: Vec<_> = coupled.iter().map(|&i| unknowns[i]).collect();
            let structure = Structure::new(&unknowns, structure.coordinates);
            let analysis = CholeskyAnalysis::new(&matrix.submatrix(&coupled), &structure)?;
            Some((coupled, analysis))
        };
        Ok(Self { solver, pattern, nodes, coordinates, motions, corners, coupled })
    }
}

/// Rigid motions about the centre of the model, at every unknown. Rotations are divided by the size of the model, so that all have the same order of magnitude. If entities have one component, such as a temperature, the only motion is a uniform change.
fn motions(structure: &Structure<'_>) -> Vec<Motion> {
    let Structure { unknowns, coordinates, .. } = structure;
    let places = || unknowns.iter().map(|unknown| coordinates[unknown.entity]);
    let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for place in places() {
        low = std::array::from_fn(|i| low[i].min(place[i]));
        high = std::array::from_fn(|i| high[i].max(place[i]));
    }
    let size = (0..3).map(|i| high[i] - low[i]).fold(f64::MIN_POSITIVE, f64::max);
    let is_scalar = structure.is_scalar();
    let motion = |unknown: &Unknown| {
        if structure.entity(unknown.entity) == Entity::Bubble {
            return [0.0; MOTIONS];
        }
        if is_scalar {
            return [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        }
        let place = coordinates[unknown.entity];
        let [x, y, z] = std::array::from_fn(|i| (place[i] - 0.5 * (low[i] + high[i])) / size);
        let [a, b, c] = structure.axis(*unknown);
        // The displacement along the axis by rotations about x, y and z: a · (e × r).
        [a, b, c, c * y - b * z, a * z - c * x, b * x - a * y]
    };
    unknowns.iter().map(motion).collect()
}

/// The level of linear elements, if there are nodes in the middle of edges.
fn corners(structure: &Structure<'_>, nodes: &[usize], motions: &[Motion]) -> Option<Corners> {
    let unknowns = structure.unknowns;
    let is_coarse = |entity: usize| structure.entity(entity) == Entity::Node;
    if unknowns.iter().all(|unknown| is_coarse(unknown.entity)) {
        return None;
    }
    // The unknowns of an entity can be in several places.
    let mut coarse: Vec<Vec<usize>> = vec![vec![]; structure.coordinates.len()];
    let mut corners = Corners {
        nodes: vec![0],
        coordinates: vec![],
        motions: vec![],
        prolongation: Sparse::new(0, vec![]),
    };
    for node in nodes.windows(2).map(|node| node[0]..node[1]) {
        let entity = unknowns[node.start].entity;
        if is_coarse(entity) {
            let start = corners.motions.len();
            coarse[entity].extend(start..start + node.len());
            corners.nodes.push(start + node.len());
            corners.coordinates.push(structure.coordinates[entity]);
            corners.motions.extend_from_slice(&motions[node]);
        }
    }
    let of_coarse: Vec<&Unknown> = unknowns.iter().filter(|unknown| is_coarse(unknown.entity)).collect();
    let mut rows = Rows::default();
    let mut next = 0;
    for unknown in unknowns {
        let mut entries: Vec<(usize, f64)> = match structure.entity(unknown.entity) {
            Entity::Node => {
                next += 1;
                vec![(next - 1, 1.0)]
            }
            Entity::Middle(ends) => {
                let axis = structure.axis(*unknown);
                let both = ends.map(|end| (end, 0.5));
                let nodes = structure.means.get(&unknown.entity).map_or(&both[..], |nodes| nodes);
                let along = |&(node, weight): &(usize, f64)| {
                    let coarse = coarse.get(node).into_iter().flatten();
                    coarse.map(move |&other| (other, weight)).collect::<Vec<_>>()
                };
                let times_cosine = |(other, weight): (usize, f64)| {
                    let other_axis = structure.axis(*of_coarse[other]);
                    let cosine = other_axis.iter().zip(axis).map(|(a, b)| a * b);
                    (other, weight * cosine.sum::<f64>())
                };
                nodes.iter().flat_map(along).map(times_cosine).collect()
            }
            Entity::Bubble => vec![],
        };
        entries.retain(|entry| entry.1 != 0.0);
        entries.sort_by_key(|entry| entry.0);
        // Several means can contain the same node.
        entries.dedup_by(|next, entry| {
            let is_same = next.0 == entry.0;
            entry.1 += if is_same { next.1 } else { 0.0 };
            is_same
        });
        rows.lengths.push(entries.len());
        rows.indices.extend(entries.iter().map(|entry| entry.0 as u32));
        rows.values.extend(entries.iter().map(|entry| entry.1));
    }
    corners.prolongation = Sparse::new(corners.motions.len(), vec![rows]);
    Some(corners)
}

impl Analysis for MultigridAnalysis {
    fn name(&self) -> &'static str {
        "conjugate gradients with multigrid"
    }

    fn factor_bytes(&self) -> usize {
        // An estimate from cubes, plates and layered blocks. With a level of linear elements, coarse matrices, prolongations and inverse blocks took a quarter of the memory of the matrix, and without one up
        // to four times as much, because aggregates are small compared with the number of neighbours.
        let matrix = self.pattern.entries() * size_of::<(usize, f64)>();
        let coarse = if self.corners.is_some() { matrix / 4 } else { 4 * matrix };
        coarse + 10 * self.pattern.size() * size_of::<f64>()
    }

    fn factorize(&self, matrix: SymmetricMatrix) -> Result<Box<dyn Factorization>, SolveError> {
        Ok(Box::new(self.hierarchy(matrix)?))
    }
}

impl MultigridAnalysis {
    fn hierarchy(&self, matrix: SymmetricMatrix) -> Result<Hierarchy, SolveError> {
        check_size("the matrix", self.pattern.size(), matrix.size())?;
        if self.pattern != *matrix.pattern() {
            return Err(SolveError::Pattern);
        }
        check_finite("the matrix", matrix.values())?;
        let mut levels = Vec::new();
        let mut matrix = matrix;
        let (mut nodes, mut coordinates, mut motions) =
            (self.nodes.clone(), self.coordinates.clone(), self.motions.clone());
        // For the finest level, whatever its elements are.
        let coupled = self.coupled.as_ref().filter(|_| matrix.size() > DIRECT).map(|(unknowns, analysis)| {
            let factors = analysis.factors(matrix.submatrix(unknowns));
            let factors = factors.map_err(|error| match error {
                SolveError::NotPositiveDefinite { unknown } => {
                    SolveError::NotPositiveDefinite { unknown: unknowns[unknown] }
                }
                other => other,
            });
            Ok((unknowns.clone(), factors?))
        });
        let mut coupled = coupled.transpose()?;
        if let Some(corners) = self.corners.as_ref().filter(|_| matrix.size() > DIRECT) {
            let smoother =
                Smoother::new(&matrix, &nodes, coupled.take()).map_err(|error| in_matrix(&levels, error))?;
            let coarse = Level::push(matrix, smoother, corners.prolongation.clone(), &mut levels);
            matrix = coarse;
            (nodes, coordinates, motions) =
                (corners.nodes.clone(), corners.coordinates.clone(), corners.motions.clone());
        }
        let mut threshold = STRONG;
        while matrix.size() > DIRECT {
            let (aggregates, count) = aggregate(&matrix, &nodes, threshold);
            let coarse = rigid_aggregates(&nodes, &motions, (&aggregates, count));
            if coarse.motions.len() as f64 > SHRINKING * matrix.size() as f64 {
                if threshold < WEAKEST {
                    break;
                }
                threshold *= 0.5;
                continue;
            }
            let smoother = Smoother::new(&matrix, &nodes, None).map_err(|error| in_matrix(&levels, error))?;
            // The factor that reduces the largest eigenvalues most. See the book chapter "Linear solvers".
            let factor = 4.0 / 3.0 / smoother.largest;
            let prolongation = smoothed(&matrix, &smoother.blocks, factor, &coarse.prolongation);
            // Small blocks are enough to smooth the steps between aggregates, but not the error.
            let smoother = match coupled.take() {
                Some(coupled) => Smoother::new(&matrix, &nodes, Some(coupled))
                    .map_err(|error| in_matrix(&levels, error))?,
                None => smoother,
            };
            matrix = Level::push(matrix, smoother, prolongation, &mut levels);
            coordinates = centres(&coordinates, &aggregates, count);
            (nodes, motions) = (coarse.nodes, coarse.motions);
            threshold *= 0.5;
        }
        let of_node = |(entity, node): (usize, &[usize])| {
            (0..node[1] - node[0]).map(move |component| Unknown { entity, component })
        };
        let unknowns: Vec<Unknown> = nodes.windows(2).enumerate().flat_map(of_node).collect();
        let last = CholeskyAnalysis::new(&matrix, &Structure::new(&unknowns, &coordinates))?;
        let last = last.factors(matrix).map_err(|error| in_matrix(&levels, error))?;
        Ok(Hierarchy { solver: self.solver, levels, last, held: OnceLock::new() })
    }
}

/// Replaces the unknown of the level below `levels` that an error names by the one of the matrix given that moves most with it.
fn in_matrix(levels: &[Level], error: SolveError) -> SolveError {
    let SolveError::NotPositiveDefinite { unknown } = error else { return error };
    let finer = |unknown: usize, level: &Level| {
        let largest = level.restriction.row(unknown).max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()));
        largest.map_or(0, |entry| entry.0)
    };
    SolveError::NotPositiveDefinite { unknown: levels.iter().rev().fold(unknown, finer) }
}

/// Mean position of the nodes of each aggregate.
fn centres(coordinates: &[[f64; 3]], aggregates: &[usize], count: usize) -> Vec<[f64; 3]> {
    let mut sums = vec![([0.0; 3], 0.0); count];
    for (place, &aggregate) in coordinates.iter().zip(aggregates) {
        let (sum, number) = &mut sums[aggregate];
        *sum = std::array::from_fn(|i| sum[i] + place[i]);
        *number += 1.0;
    }
    sums.into_iter().map(|(sum, number)| sum.map(|sum| sum / number)).collect()
}

impl Level {
    /// Appends a level to `levels`, and returns the matrix of the next one.
    fn push(
        matrix: SymmetricMatrix,
        smoother: Smoother,
        prolongation: Sparse,
        levels: &mut Vec<Self>,
    ) -> SymmetricMatrix {
        let restriction = prolongation.transposed();
        let coarse = prolongation.coarse_matrix(&restriction, &matrix);
        levels.push(Self { matrix, smoother, prolongation, restriction });
        coarse
    }
}

impl Hierarchy {
    /// One cycle from `level` down to the last one and back: an approximate solution for `load`. Estimates of the largest eigenvalues are multiplied by `margin`.
    fn cycle(&self, level: usize, load: &[f64], margin: f64) -> Result<Vec<f64>, SolveError> {
        let Some(Level { matrix, smoother, prolongation, restriction }) = self.levels.get(level) else {
            return self.last.substitute(load);
        };
        let mut x = smoother.smooth(matrix, load, None, margin)?;
        let coarse = self.cycle(level + 1, &restriction.multiply(&residual(matrix, load, &x)), margin)?;
        add_scaled(&mut x, 1.0, &prolongation.multiply(&coarse));
        smoother.smooth(matrix, load, Some(x), margin)
    }
}

impl Factorization for Hierarchy {
    fn matrix(&self) -> &SymmetricMatrix {
        self.levels.first().map_or(self.last.matrix(), |level| &level.matrix)
    }

    fn solve(&self, load: &[f64]) -> Result<Solution, SolveError> {
        // The direct solver on the last level notices a motion that is hardly held only if coarse levels contain it, such as that of a whole part. A hinge can be between two aggregates.
        solve_checked(self, &self.held, load)
    }

    fn solve_correction(&self, load: &[f64]) -> Result<Solution, SolveError> {
        solve_scaled(self.matrix(), load, |load| self.iterate(load))
    }
}

impl Hierarchy {
    fn iterate(&self, load: &[f64]) -> Result<(Vec<f64>, usize), SolveError> {
        let (matrix, limit) = (self.matrix(), self.solver.max_iterations);
        let iterate =
            |load: &[f64], margin| iterate(matrix, load, limit, 0.0, |load| self.cycle(0, load, margin));
        let spoiled = |result: &Result<_, _>| matches!(result, Err(SolveError::Inaccurate { .. }));
        let mut result = iterate(load, 1.0);
        // A cycle is not positive definite if the largest eigenvalue is more than about 1.2 times its estimate, which is a lower bound.
        for margin in MARGINS {
            if !spoiled(&result) {
                break;
            }
            result = iterate(load, margin);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chain of `springs` between neighbouring nodes with one unknown each, held weakly everywhere by `held`.
    fn chain(springs: &[f64], held: f64) -> SymmetricMatrix {
        let pairs: Vec<[usize; 2]> = (0..springs.len()).map(|i| [i, i + 1]).collect();
        let size = springs.len() + 1;
        let mut matrix = SymmetricMatrix::with_pattern(size, pairs.iter().map(|pair| &pair[..]));
        let spring = |i: usize| Ok::<_, SolveError>([[springs[i], -springs[i]], [-springs[i], springs[i]]]);
        matrix.add(&pairs, spring).expect("valid");
        let all: Vec<[usize; 1]> = (0..size).map(|i| [i]).collect();
        matrix.add(&all, |_| Ok::<_, SolveError>([[held]])).expect("valid");
        matrix
    }

    #[test]
    fn soft_layers_separate_aggregates() {
        // Six stiff springs, a soft one and six stiff ones. No aggregate has nodes on both sides of the soft one.
        let mut springs = [1.0; 13];
        springs[6] = 1e-4;
        let matrix = chain(&springs, 1e-3);
        let nodes: Vec<usize> = (0..=14).collect();
        let (aggregates, count) = aggregate(&matrix, &nodes, STRONG);
        assert!(count < 14, "{aggregates:?}");
        assert!((0..7).all(|a| (7..14).all(|b| aggregates[a] != aggregates[b])), "{aggregates:?}");
        // Every number occurs.
        assert!((0..count).all(|a| aggregates.contains(&a)), "{aggregates:?}");
    }

    /// The coarse level contains all rigid motions of the fine one, also where an aggregate is a single node or lies on a line.
    #[test]
    fn aggregates_reproduce_rigid_motions() {
        let coordinates: Vec<[f64; 3]> = vec![
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.3],
            [5.0, 2.0, 1.0],
            [0.4, 0.0, 1.0],
            [3.0, 3.0, 3.0],
        ];
        // A line, a single node and a triangle.
        let (aggregates, count) = ([0, 0, 0, 2, 1, 2, 2], 3);
        let unknowns: Vec<Unknown> =
            (0..7).flat_map(|entity| (0..3).map(move |component| Unknown { entity, component })).collect();
        let motions = motions(&Structure::new(&unknowns, &coordinates));
        let nodes: Vec<usize> = (0..=7).map(|node| 3 * node).collect();
        let coarse = rigid_aggregates(&nodes, &motions, (&aggregates, count));
        // A line has no rotation about itself, and a point none at all.
        assert_eq!(coarse.nodes, [0, 5, 8, 14]);
        for motion in 0..MOTIONS {
            let fine =
                coarse.prolongation.multiply(&coarse.motions.iter().map(|m| m[motion]).collect::<Vec<_>>());
            for (value, expected) in fine.iter().zip(&motions) {
                assert!((value - expected[motion]).abs() <= 1e-14, "motion {motion}: {value}");
            }
        }
    }

    /// Conjugate gradients need a symmetric positive definite preconditioner.
    #[test]
    fn the_smoother_is_symmetric_and_reduces_large_eigenvalues() {
        const SIZE: usize = 40;
        let matrix = chain(&[1.0; SIZE - 1], 1e-3);
        let nodes: Vec<usize> = (0..=SIZE).collect();
        let smoother = Smoother::new(&matrix, &nodes, None).expect("positive definite");
        // Scaled by the diagonal, the chain has eigenvalues up to nearly 2.
        assert!((1.9..=2.0).contains(&smoother.largest), "{}", smoother.largest);
        let unit = |i: usize| (0..SIZE).map(|j| f64::from(u8::from(i == j))).collect::<Vec<_>>();
        let smooth = |i: usize| smoother.smooth(&matrix, &unit(i), None, 1.0).expect("finite");
        let columns: Vec<_> = (0..SIZE).map(smooth).collect();
        for i in 0..SIZE {
            assert!(columns[i][i] > 0.0);
            assert!((0..SIZE).all(|j| (columns[i][j] - columns[j][i]).abs() <= 1e-14), "row {i}");
        }
        // The polynomial of degree 3 on [0.1, 1.1] leaves at most 1 / T₃(1.2) = 1 / 3.312 of an error of short waves.
        let wave: Vec<f64> = (0..SIZE).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let left = smoother.smooth(&matrix, &[0.0; SIZE], Some(wave), 1.0).expect("finite");
        let largest = left[5..SIZE - 5].iter().fold(0.0_f64, |max, value| max.max(value.abs()));
        assert!(largest <= 1.0 / 3.312 + 1e-3, "{largest}");
    }

    /// Blocks of `size` nodes, stiff in themselves and joined by soft springs.
    fn soft_chain(size: usize, blocks: usize, soft: f64) -> SymmetricMatrix {
        let springs: Vec<f64> = (1..size * blocks)
            .map(|i| if i % size == 0 { soft } else { 1.0 + 0.3 * (i % 7) as f64 })
            .collect();
        chain(&springs, 0.01 * soft)
    }

    #[test]
    fn coarse_matrices_are_symmetric() {
        let matrix = soft_chain(3, 2000, 1e-9);
        let nodes: Vec<usize> = (0..=matrix.size()).collect();
        let motions = vec![[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]; matrix.size()];
        let (aggregates, count) = aggregate(&matrix, &nodes, STRONG);
        let rigid = rigid_aggregates(&nodes, &motions, (&aggregates, count)).prolongation;
        let smoother = Smoother::new(&matrix, &nodes, None).expect("positive definite");
        let prolongation = smoothed(&matrix, &smoother.blocks, 0.6, &rigid);
        let coarse = prolongation.coarse_matrix(&prolongation.transposed(), &matrix);
        for row in 0..coarse.size() {
            for (column, value) in coarse.row(row) {
                let other = coarse.row(column).find(|entry| entry.0 == row);
                assert_eq!(other, Some((row, value)), "row {row}, column {column}");
            }
        }
    }

    /// Conjugate gradients need a symmetric positive definite preconditioner.
    #[test]
    fn the_cycle_is_symmetric() {
        let matrix = soft_chain(5, 1600, 1e-3);
        let size = matrix.size();
        let unknowns: Vec<Unknown> = (0..size).map(|entity| Unknown { entity, component: 0 }).collect();
        let coordinates: Vec<[f64; 3]> = (0..size).map(|i| [i as f64, 0.0, 0.0]).collect();
        let analysis =
            MultigridAnalysis::new(Multigrid::default(), &matrix, &Structure::new(&unknowns, &coordinates));
        let hierarchy = analysis.expect("valid").hierarchy(matrix).expect("positive definite");
        assert!(!hierarchy.levels.is_empty());
        let wave = |k: usize| (0..size).map(|i| ((i * k) as f64).sin()).collect::<Vec<_>>();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let cycle = |load: &[f64]| hierarchy.cycle(0, load, 1.0).expect("finite");
        for (a, b) in [(1, 2), (3, 1), (2, 5)] {
            let (a, b) = (wave(a), wave(b));
            let (of_a, of_b) = (cycle(&a), cycle(&b));
            let energies = [dot(&a, &of_a), dot(&b, &of_b)];
            assert!(energies.iter().all(|energy| *energy > 0.0), "{energies:?}");
            let scale = (energies[0] * energies[1]).sqrt();
            assert!((dot(&a, &of_b) - dot(&b, &of_a)).abs() <= 1e-12 * scale);
        }
    }

    /// An error names the unknown of the matrix given, not one of a coarse level.
    #[test]
    fn errors_name_an_unknown_of_the_matrix() {
        // The last block is held by nothing.
        const SIZE: usize = 9000;
        let pairs: Vec<[usize; 2]> = (1..SIZE).filter(|i| *i != SIZE - 50).map(|i| [i - 1, i]).collect();
        let mut matrix = SymmetricMatrix::with_pattern(SIZE, pairs.iter().map(|pair| &pair[..]));
        matrix.add(&pairs, |_| Ok::<_, SolveError>([[1.0, -1.0], [-1.0, 1.0]])).expect("valid");
        let held: Vec<[usize; 1]> = (0..SIZE - 50).map(|i| [i]).collect();
        matrix.add(&held, |_| Ok::<_, SolveError>([[0.1]])).expect("valid");
        let unknowns: Vec<Unknown> = (0..SIZE).map(|entity| Unknown { entity, component: 0 }).collect();
        let coordinates: Vec<[f64; 3]> = (0..SIZE).map(|i| [i as f64, 0.0, 0.0]).collect();
        let analysis =
            MultigridAnalysis::new(Multigrid::default(), &matrix, &Structure::new(&unknowns, &coordinates));
        match analysis.expect("valid").hierarchy(matrix).map(|_| ()) {
            Err(SolveError::NotPositiveDefinite { unknown }) => {
                assert!((SIZE - 50..SIZE).contains(&unknown), "{unknown}")
            }
            other => panic!("{other:?}"),
        }
    }

    /// Weak connections alone must not leave a matrix of any size to the direct solver.
    #[test]
    fn weakly_connected_nodes_are_grouped_too() {
        // Every connection is 0.05 times the diagonal entry.
        let matrix = chain(&[1.0; 5999], 18.0);
        let size = matrix.size();
        let unknowns: Vec<Unknown> = (0..size).map(|entity| Unknown { entity, component: 0 }).collect();
        let coordinates: Vec<[f64; 3]> = (0..size).map(|i| [i as f64, 0.0, 0.0]).collect();
        let analysis =
            MultigridAnalysis::new(Multigrid::default(), &matrix, &Structure::new(&unknowns, &coordinates));
        let hierarchy = analysis.expect("valid").hierarchy(matrix).expect("positive definite");
        assert!(hierarchy.last.matrix().size() <= DIRECT, "{}", hierarchy.last.matrix().size());
    }

    /// A system with the unknowns of a chain of nodes, each of which has one component.
    fn hierarchy(matrix: SymmetricMatrix) -> Hierarchy {
        let unknowns: Vec<Unknown> =
            (0..matrix.size()).map(|entity| Unknown { entity, component: 0 }).collect();
        let coordinates: Vec<[f64; 3]> = (0..matrix.size()).map(|i| [i as f64, 0.0, 0.0]).collect();
        let structure = Structure::new(&unknowns, &coordinates);
        let analysis = MultigridAnalysis::new(Multigrid::default(), &matrix, &structure).expect("valid");
        analysis.hierarchy(matrix).expect("positive definite")
    }

    /// Estimates are lower bounds. One that is too low spoils the cycle, and further attempts use higher ones.
    #[test]
    fn estimates_that_are_too_low_are_raised() {
        let mut hierarchy = hierarchy(chain(&[1.0; 7999], 1e-3));
        let load: Vec<f64> = (0..8000).map(|i| (i as f64).sin()).collect();
        let expected = hierarchy.solve(&load).expect("accurate").values;
        for factor in [0.6, 0.4] {
            let estimates: Vec<f64> = hierarchy.levels.iter().map(|level| level.smoother.largest).collect();
            hierarchy.levels.iter_mut().for_each(|level| level.smoother.largest *= factor);
            let once = iterate(hierarchy.matrix(), &load, 1000, 0.0, |load| hierarchy.cycle(0, load, 1.0));
            assert!(
                matches!(once, Err(SolveError::Inaccurate { .. })),
                "{factor}: the estimate is not too low"
            );
            let found = hierarchy.solve(&load).unwrap_or_else(|error| panic!("{factor}: {error}")).values;
            let error = found.iter().zip(&expected).fold(0.0_f64, |max, (a, b)| max.max((a - b).abs()));
            assert!(error <= 1e-9, "{factor}: {error:e}");
            hierarchy.levels.iter_mut().zip(estimates).for_each(|(level, e)| level.smoother.largest = e);
        }
    }

    /// A node in the middle moves by the mean of the two ends, in whatever order the unknowns are.
    #[test]
    fn unknowns_can_be_in_any_order() {
        let coordinates = [[0.0; 3], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let entities = [Entity::Node, Entity::Middle([0, 2]), Entity::Node];
        let by_node = (0..9).map(|i| Unknown { entity: i / 3, component: i % 3 });
        let by_component = (0..9).map(|i| Unknown { entity: i % 3, component: i / 3 });
        for unknowns in [by_node.collect::<Vec<_>>(), by_component.collect()] {
            let mut structure = Structure::new(&unknowns, &coordinates);
            structure.entities = &entities;
            let groups = unknowns.chunk_by(|a, b| a.entity == b.entity);
            let nodes: Vec<usize> = std::iter::once(0)
                .chain(groups.scan(0, |end, group| {
                    *end += group.len();
                    Some(*end)
                }))
                .collect();
            let corners = corners(&structure, &nodes, &motions(&structure)).expect("quadratic");
            let coarse: Vec<&Unknown> = unknowns.iter().filter(|unknown| unknown.entity != 1).collect();
            for (row, unknown) in unknowns.iter().enumerate() {
                let mut ends: Vec<_> = corners
                    .prolongation
                    .row(row)
                    .map(|(c, factor)| (coarse[c].entity, coarse[c].component, factor))
                    .collect();
                ends.sort_by_key(|end| end.0);
                let component = unknown.component;
                let expected = match unknown.entity {
                    1 => vec![(0, component, 0.5), (2, component, 0.5)],
                    entity => vec![(entity, component, 1.0)],
                };
                assert_eq!(ends, expected, "{unknown:?}");
            }
        }
    }
}

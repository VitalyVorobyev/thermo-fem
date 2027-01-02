//! Solvers for symmetric positive definite systems.
//!
//! The work is split into three steps, so that it can be reused: [`LinearSolver::analyse`] depends only on the
//! pattern of the matrix, [`Analysis::factorize`] on its values, [`Factorization::solve`] on the right-hand side.
//!
//! Solutions may differ in the last digits for different numbers of threads, unlike the assembled matrix.

mod automatic;
mod cholesky;
mod conjugate_gradients;
mod dissection;
pub(crate) mod gmres;
mod multigrid;

pub use automatic::Automatic;
pub use cholesky::SparseCholesky;
pub use conjugate_gradients::ConjugateGradients;
pub use multigrid::Multigrid;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::assembly::SymmetricMatrix;

/// Threads for the factorization of matrices: all that there are, but one in a browser.
pub(crate) fn threads() -> faer::Par {
    #[cfg(not(target_family = "wasm"))]
    return faer::Par::rayon(0);
    #[cfg(target_family = "wasm")]
    return faer::Par::Seq;
}

/// Origin of an unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unknown {
    /// Index of the node or face in [`Structure::coordinates`].
    pub entity: usize,
    /// Component of the field at this entity: 0 for temperature, 0 to 2 for displacement.
    pub component: usize,
}

/// What a solver may use besides the matrix, to find a good order of elimination or a coarse problem.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Structure<'a> {
    /// Origin of every unknown of the matrix. Multigrid needs fewer iterations if those of the same entity are next to each other.
    pub unknowns: &'a [Unknown],
    /// Position of every entity in m.
    pub coordinates: &'a [[f64; 3]],
    /// How each entity moves, for [`Multigrid`]. If empty, all are [nodes](Entity::Node).
    pub entities: &'a [Entity],
    /// Entities of the kind [`Middle`](Entity::Middle) that do not move by the mean of their two ends, but by these multiples of the motions of nodes. This is so next to a [tie](crate::mesh::Tie),
    /// which eliminates unknowns of the ends.
    pub means: BTreeMap<usize, Vec<(usize, f64)>>,
    /// Entities that depend on each other so strongly that [`Multigrid`] has to solve for them together, such as the nodes opposite the dependent side of a tie, which this side connects. They should lie on surfaces, so that this takes little time and memory.
    pub coupled: BTreeSet<usize>,
    /// Axes of the entities whose components are not those along the global axes, as perpendicular unit vectors: component `i` is the one along `axes[i]`.
    pub axes: BTreeMap<usize, [[f64; 3]; 3]>,
}

/// How a node or face moves if its surroundings move like a rigid body or are stretched uniformly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Entity {
    /// Like its position, for example a corner of elements.
    Node,
    /// By the mean of two other entities, which are of the kind [`Node`](Self::Node), as the node in the middle of an edge.
    Middle([usize; 2]),
    /// Not at all: its unknowns only add to the motion that the other entities give.
    Bubble,
}

impl<'a> Structure<'a> {
    /// Structure of a system whose `unknowns` belong to entities at `coordinates`.
    pub fn new(unknowns: &'a [Unknown], coordinates: &'a [[f64; 3]]) -> Self {
        let (means, coupled, axes) = (BTreeMap::new(), BTreeSet::new(), BTreeMap::new());
        Self { unknowns, coordinates, entities: &[], means, coupled, axes }
    }
}

impl Structure<'_> {
    /// Whether every entity has one value, such as a temperature, and not components of a vector.
    fn is_scalar(&self) -> bool {
        self.axes.is_empty() && self.unknowns.iter().all(|unknown| unknown.component == 0)
    }

    fn entity(&self, entity: usize) -> Entity {
        self.entities.get(entity).copied().unwrap_or(Entity::Node)
    }

    /// Direction of the component of an unknown in global coordinates.
    fn axis(&self, unknown: Unknown) -> [f64; 3] {
        let global = |i: usize| f64::from(u8::from(i == unknown.component));
        match self.axes.get(&unknown.entity) {
            Some(axes) => axes.get(unknown.component).copied().unwrap_or_default(),
            None => std::array::from_fn(global),
        }
    }
}

/// Linear solver for symmetric positive definite matrices.
pub trait LinearSolver: Send + Sync {
    /// Prepares for all matrices with the pattern of `matrix`.
    ///
    /// # Errors
    /// If the structure does not fit the matrix, or there is not enough memory.
    fn analyse(
        &self,
        matrix: &SymmetricMatrix,
        structure: &Structure<'_>,
    ) -> Result<Box<dyn Analysis>, SolveError>;
}

/// Result of analysing a pattern.
pub trait Analysis: Send + Sync {
    /// Name of the method, for reports.
    fn name(&self) -> &'static str;

    /// Memory that a factorization will hold, in bytes, without the matrix itself.
    fn factor_bytes(&self) -> usize;

    /// Factorizes a matrix with the analysed pattern.
    ///
    /// # Errors
    /// If the matrix has another pattern, a value is not finite, or the matrix is not positive definite. An iterative solver can notice the last one only when it solves.
    fn factorize(&self, matrix: SymmetricMatrix) -> Result<Box<dyn Factorization>, SolveError>;
}

/// Matrix ready to solve any number of right-hand sides.
pub trait Factorization: Send + Sync {
    /// The matrix that was factorized.
    fn matrix(&self) -> &SymmetricMatrix;

    /// Solves for one right-hand side. The residual is computed with the matrix itself, and a solution whose
    /// backward error exceeds [`MAX_BACKWARD_ERROR`] is an error.
    ///
    /// # Errors
    /// If the load does not fit the matrix or is not finite, if the solution is not accurate, or if the matrix is [ill-conditioned](SolveError::IllConditioned). Iterative solvers also fail if they do not
    /// converge.
    fn solve(&self, load: &[f64]) -> Result<Solution, SolveError>;

    /// Like [`solve`](Self::solve), for the correction of an approximate solution in Newton's method. The next step corrects errors of this one, so a solver need not reject a matrix for being
    /// [ill-conditioned](SolveError::IllConditioned). In return, the caller must not take a small correction alone as a sign of convergence.
    ///
    /// # Errors
    /// Those of `solve`, except for ill-conditioned matrices.
    fn solve_correction(&self, load: &[f64]) -> Result<Solution, SolveError> {
        self.solve(load)
    }
}

/// Largest accepted [`Solution::backward_error`]. Direct solvers normally reach 1e-15.
///
/// This detects a broken factorization. It says little about the error of the solution, which can be larger by
/// about twice the condition number. The relative residual cannot serve as the criterion: with weak convection,
/// errors in the last digit of absolute temperatures alone can leave one above 1e-8 (book chapter "Linear solvers").
pub const MAX_BACKWARD_ERROR: f64 = 1e-14;

/// Solution of a linear system.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// Value of every unknown.
    pub values: Vec<f64>,
    /// `‖f - K x‖ / (‖K‖ ‖x‖ + ‖f‖)` in the maximum norm: the relative change of matrix and load for which `values`
    /// is the exact solution. Zero if the load is zero.
    pub backward_error: f64,
    /// Number of iterations, zero for direct solvers.
    pub iterations: usize,
}

/// A linear system could not be solved.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SolveError {
    /// The matrix or structure does not fit the analysed pattern, or the load does not fit the matrix.
    #[error("{what} has size {found}, expected {expected}")]
    Size {
        /// What does not fit.
        what: &'static str,
        /// Size expected.
        expected: usize,
        /// Size found.
        found: usize,
    },
    /// The matrix has the size of the analysed one, but entries at other positions.
    #[error("the matrix has another pattern than the analysed one")]
    Pattern,
    /// The matrix or the load contains an infinite value or NaN.
    #[error("{0} contains a value that is not finite")]
    NotFinite(&'static str),
    /// The matrix is not positive definite, or so close to a singular one that rounding decides the solution. The
    /// usual cause is a body whose temperature or position nothing fixes. Rounding can hide such a case, so it
    /// must also be excluded before solving.
    #[error(
        "the matrix is not positive definite: a temperature or position is not held, or so weakly that rounding \
         decides the solution, or a joint is far stiffer than the parts"
    )]
    NotPositiveDefinite {
        /// Unknown whose elimination failed. The cause may lie elsewhere in the same connected part.
        unknown: usize,
    },
    /// Not enough memory for the factorization.
    #[error("not enough memory for a factorization of {bytes} bytes")]
    OutOfMemory {
        /// Memory needed.
        bytes: usize,
    },
    /// The matrix is so close to a singular one that the solution could be wrong, although it fulfils the equations.
    #[error(
        "the temperature or position is held so weakly that rounding could change the solution; conjugate gradients refuse this earlier than a direct solver"
    )]
    IllConditioned,
    /// The iteration did not reach the accuracy in the allowed number of steps.
    #[error(
        "no convergence in {iterations} iterations: backward error {backward_error:e}, needed {MAX_BACKWARD_ERROR:e}; \
         a direct solver needs more memory but no iterations"
    )]
    NotConverged {
        /// Number of iterations.
        iterations: usize,
        /// See [`Solution::backward_error`].
        backward_error: f64,
    },
    /// The solution does not satisfy the equations.
    #[error(
        "the solution is not accurate: backward error {backward_error:e}, allowed {MAX_BACKWARD_ERROR:e}"
    )]
    Inaccurate {
        /// See [`Solution::backward_error`].
        backward_error: f64,
    },
}

fn check_size(what: &'static str, expected: usize, found: usize) -> Result<(), SolveError> {
    if found == expected { Ok(()) } else { Err(SolveError::Size { what, expected, found }) }
}

fn check_structure(matrix: &SymmetricMatrix, structure: &Structure<'_>) -> Result<(), SolveError> {
    check_size("the list of unknowns", matrix.size(), structure.unknowns.len())?;
    let entities = structure.unknowns.iter().map(|unknown| unknown.entity + 1).max().unwrap_or(0);
    if entities > structure.coordinates.len() {
        let found = structure.coordinates.len();
        return Err(SolveError::Size { what: "the list of coordinates", expected: entities, found });
    }
    let (expected, found) = (structure.coordinates.len(), structure.entities.len());
    if found != 0 {
        check_size("the list of entities", expected, found)?;
    }
    let ends = structure.entities.iter().filter_map(|entity| match entity {
        Entity::Middle(ends) => Some(ends[0].max(ends[1]) + 1),
        _ => None,
    });
    let nodes = structure.means.values().flatten().map(|(node, _)| node + 1);
    match ends.chain(nodes).max() {
        Some(needed) if needed > expected => {
            Err(SolveError::Size { what: "the list of entities", expected: needed, found })
        }
        _ => Ok(()),
    }?;
    Ok(())
}

fn check_finite(what: &'static str, values: &[f64]) -> Result<(), SolveError> {
    if values.iter().all(|v| v.is_finite()) { Ok(()) } else { Err(SolveError::NotFinite(what)) }
}

/// Largest absolute value.
fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |max: f64, value| max.max(value.abs()))
}

/// Checks a load, and solves with `solve` for a multiple of it whose largest entry is about one. Without that, products of large numbers could overflow. Numbers below 1e-308 have fewer digits,
/// which would make correct solutions of tiny loads look inaccurate. Loads get there when a field fades away over many time steps.
fn solve_scaled(
    matrix: &SymmetricMatrix,
    load: &[f64],
    solve: impl FnOnce(&[f64]) -> Result<(Vec<f64>, usize), SolveError>,
) -> Result<Solution, SolveError> {
    check_size("the load", matrix.size(), load.len())?;
    check_finite("the load", load)?;
    // Powers of two scale without rounding.
    let exponent = largest(load).max(f64::MIN_POSITIVE).log2().round().clamp(-1000.0, 1000.0);
    let scale = 2_f64.powf(-exponent);
    let load: Vec<f64> = load.iter().map(|value| value * scale).collect();
    let (values, iterations) = solve(&load)?;
    let mut solution = accept(matrix, &load, values)?;
    solution.iterations = iterations;
    solution.values.iter_mut().for_each(|value| *value /= scale);
    match check_finite("the solution", &solution.values) {
        Ok(()) => Ok(solution),
        Err(_) => Err(SolveError::Inaccurate { backward_error: f64::INFINITY }),
    }
}

/// Largest accepted estimate of the relative change of a solution by rounding.
const MAX_CHANGE: f64 = 1e-2;

/// Solves for `load`, and checks with the first load of a factorization whether its matrix holds everything. `held` keeps the result for further loads.
fn solve_checked(
    factorization: &dyn Factorization,
    held: &OnceLock<Result<(), SolveError>>,
    load: &[f64],
) -> Result<Solution, SolveError> {
    let solution = factorization.solve_correction(load)?;
    // Without a load, nothing moves, however weakly it is held.
    if solution.values.iter().all(|value| *value == 0.0) {
        return Ok(solution);
    }
    // Not with `get_or_init`, which must not be called again before it returns. That happens if loads are solved in parallel: while it waits for a part of the check, a thread can take another load. At worst, a few threads do the same check.
    let result = held.get().cloned().unwrap_or_else(|| check_held(factorization));
    let _ = held.set(result.clone());
    result.map(|()| solution)
}

/// Checks that the matrix resists every motion, or change of the temperature, enough for a result that does not depend on rounding. Otherwise, a solution can have no correct digit although its backward error is small.
///
/// The load is an arbitrary one that moves everything. A real one can hide a part that nothing holds, if others carry most of the load or if its forces are balanced.
///
/// Errors `δK` of the matrix and a residual `r` change a solution `x` along itself by about `(xᵀ δK x + xᵀ r) / xᵀ K x`. With independent errors, the terms of the sums add up like random numbers. Matrix entries are themselves sums, with
/// relative errors of about `2 ε`. In hinges, slender beams, nearly incompressible blocks and thin conducting films, this estimate was between 0.2 and 40 times the error of the direct solver, not counting the rounding of the matrix itself. With that, errors were up to 4 % where the estimate was 0.3 to 0.5 %.
///
/// In regular meshes, errors can also have the same sign everywhere. So a matrix is rejected, too, if an error of `ε` in every entry could be all that holds the solution.
fn check_held(factorization: &dyn Factorization) -> Result<(), SolveError> {
    let matrix = factorization.matrix();
    let load = arbitrary_load(matrix);
    let values = factorization.solve_correction(&load)?.values;
    // Products of the values can lie outside the range of the numbers.
    let scale = largest(&values).max(f64::MIN_POSITIVE);
    let x: Vec<f64> = values.iter().map(|value| value / scale).collect();
    let of_row = |row: usize| {
        let (mut force, mut sizes, mut squares) = (0.0, 0.0, 0.0);
        for (column, entry) in matrix.row(row) {
            let part = entry * x[column];
            force += part;
            sizes += part.abs();
            squares += part * part;
        }
        let left = x[row] * (load[row] / scale - force);
        [x[row] * force, x[row].abs() * sizes, x[row] * x[row] * squares, left * left]
    };
    // Summed in a fixed order, so that the decision does not depend on the number of threads.
    let rows: Vec<[f64; 4]> = (0..x.len()).into_par_iter().with_min_len(1000).map(of_row).collect();
    let sums = rows.iter().fold([0.0; 4], |sums, row| std::array::from_fn(|i| sums[i] + row[i]));
    let [energy, sizes, squares, left] = sums;
    let change = 2.0 * f64::EPSILON * f64::sqrt(squares) + f64::sqrt(left);
    if change > MAX_CHANGE * energy || f64::EPSILON * sizes > energy {
        Err(SolveError::IllConditioned)
    } else {
        Ok(())
    }
}

/// Arbitrary forces in proportion to the root of the stiffness, so that in the matrix scaled to a unit diagonal all unknowns have the same weight. Otherwise, a small stiff part or a soft one would hardly count.
fn arbitrary_load(matrix: &SymmetricMatrix) -> Vec<f64> {
    // Numbers between -1 and 1 (SplitMix64).
    let arbitrary = |i: usize| {
        let mut bits = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((bits ^ (bits >> 31)) >> 33) as f64 / 2_f64.powi(30) - 1.0
    };
    (0..matrix.size()).map(|i| matrix.diagonal(i).sqrt() * arbitrary(i)).collect()
}

/// Computes how well `values` solve the system, and rejects them if that is not good enough.
fn accept(matrix: &SymmetricMatrix, load: &[f64], values: Vec<f64>) -> Result<Solution, SolveError> {
    let load_size = largest(load);
    if load_size == 0.0 && largest(&values) == 0.0 {
        return Ok(Solution { values, backward_error: 0.0, iterations: 0 });
    }
    let residual: Vec<_> = load.iter().zip(matrix.multiply(&values)).map(|(f, kx)| f - kx).collect();
    // `f64::max` would drop NaN.
    let is_finite = values.iter().chain(&residual).all(|value| value.is_finite());
    let backward_error = largest(&residual) / (matrix.norm() * largest(&values) + load_size);
    if is_finite && backward_error <= MAX_BACKWARD_ERROR {
        Ok(Solution { values, backward_error, iterations: 0 })
    } else {
        let backward_error = if is_finite { backward_error } else { f64::INFINITY };
        Err(SolveError::Inaccurate { backward_error })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn inaccurate_solutions_are_rejected() {
        let mut matrix = SymmetricMatrix::with_pattern(2, [&[0, 1][..]]);
        matrix.add(&[[0, 1]], |_| Ok::<_, SolveError>([[2.0, -1.0], [-1.0, 2.0]])).expect("valid");
        let result = |x: f64| accept(&matrix, &[1.0, 1.0], vec![x, 1.0]);

        // The exact solution is (1, 1). An error e in x[0] gives the residual (-2 e, e) and, with the matrix norm 3
        // and the load norm 1, the backward error 2 e / 4 for small e.
        let e = 2_f64.powi(-47);
        let solution = result(1.0 + e).expect("3.6e-15 is accepted");
        assert!((solution.backward_error / (e / 2.0) - 1.0).abs() < 1e-9);
        let e = 2_f64.powi(-45);
        match result(1.0 + e) {
            Err(SolveError::Inaccurate { backward_error }) => {
                assert!((backward_error / (e / 2.0) - 1.0).abs() < 1e-9);
            }
            other => panic!("1.4e-14 must be rejected: {other:?}"),
        }
        for scale in [1e-170, 1e155] {
            let load = [scale, scale];
            let solution =
                accept(&matrix, &load, vec![scale * (1.0 + 2_f64.powi(-47)), scale]).expect("accurate");
            // The scale is no power of two, so a few errors of 2⁻⁵³ add to the one of 2⁻⁴⁷.
            assert!((solution.backward_error * 2_f64.powi(48) - 1.0).abs() < 0.05, "{scale:e}");
        }
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
            assert!(matches!(result(x), Err(SolveError::Inaccurate { .. })), "{x}");
        }
    }

    /// Loads can be solved in parallel. A thread that waits for a part of the check then takes another load, and so gets to the same check again.
    #[test]
    fn a_check_can_start_within_another_one() {
        struct Nested {
            matrix: SymmetricMatrix,
            held: OnceLock<Result<(), SolveError>>,
            solutions: AtomicUsize,
        }
        impl Factorization for Nested {
            fn matrix(&self) -> &SymmetricMatrix {
                &self.matrix
            }
            fn solve(&self, load: &[f64]) -> Result<Solution, SolveError> {
                solve_checked(self, &self.held, load)
            }
            fn solve_correction(&self, load: &[f64]) -> Result<Solution, SolveError> {
                // The second solution is the one of the check.
                if self.solutions.fetch_add(1, Ordering::Relaxed) == 1 {
                    self.solve(&[3.0])?;
                }
                solve_scaled(&self.matrix, load, |load| Ok((vec![load[0] / 2.0], 0)))
            }
        }
        let mut matrix = SymmetricMatrix::with_pattern(1, [&[0][..]]);
        matrix.add(&[[0]], |_| Ok::<_, SolveError>([[2.0]])).expect("valid");
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let nested = Nested { matrix, held: OnceLock::new(), solutions: AtomicUsize::new(0) };
            send.send(nested.solve(&[4.0]).map(|solution| solution.values))
        });
        let found = receive.recv_timeout(std::time::Duration::from_secs(10)).expect("no deadlock");
        assert_eq!(found, Ok(vec![2.0]));
    }
}

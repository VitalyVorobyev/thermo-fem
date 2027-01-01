//! Linear solvers against solutions known in closed form.
//!
//! Errors are relative, in the Euclidean norm. Rounding leaves a relative residual of a few ε = 1.1e-16, which the
//! condition number κ amplifies at most to an error of κ times as much. κ is below 200 in all tests that compare
//! solutions, so [`TOLERANCE`] leaves a factor of 50 above κ ε = 2e-14 for the accumulation of rounding errors.

use std::f64::consts::PI;

use thermo_fem::assembly::SymmetricMatrix;
use thermo_fem::constraint::Elimination;
use thermo_fem::linsolve::{
    Analysis, Automatic, ConjugateGradients, Factorization, LinearSolver, MAX_BACKWARD_ERROR, SolveError,
    SparseCholesky, Structure, Unknown,
};

const TOLERANCE: f64 = 1e-12;

/// Everything that does not concern the factor itself holds for both.
const SOLVERS: [&dyn LinearSolver; 2] = [&SparseCholesky, &ConjugateGradients { max_iterations: 100_000 }];

/// Reproducible pseudo-random bits from a key (SplitMix64).
fn bits(key: usize) -> u64 {
    let mut z = (key as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Integers from -100 to 100, different for each seed.
fn integers(seed: usize, count: usize) -> Vec<f64> {
    (0..count).map(|k| (bits(1_000_000 * seed + k) % 201) as f64 - 100.0).collect()
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn assert_close(found: &[f64], expected: &[f64], name: &str) {
    assert_eq!(found.len(), expected.len(), "{name}");
    let difference: Vec<_> = found.iter().zip(expected).map(|(a, b)| a - b).collect();
    let error = norm(&difference) / norm(expected);
    assert!(error <= TOLERANCE, "{name}: error {error:e}");
}

/// Matrix with a stored entry for each `(row, column, value)` and its mirror image, and for the whole diagonal.
fn matrix(size: usize, entries: &[(usize, usize, f64)]) -> SymmetricMatrix {
    let pairs: Vec<[usize; 2]> = entries.iter().map(|&(i, j, _)| [i, j]).collect();
    let mut matrix = SymmetricMatrix::with_pattern(size, pairs.iter().map(|pair| pair.as_slice()));
    let local = |k: usize| {
        let (i, j, value) = entries[k];
        Ok::<_, ()>(if i == j { [[value, 0.0], [0.0, 0.0]] } else { [[0.0, value], [value, 0.0]] })
    };
    matrix.add(&pairs, local).expect("no local matrix fails");
    matrix
}

/// Analysis with every unknown at its own point of a line.
fn analyse_with(solver: &dyn LinearSolver, matrix: &SymmetricMatrix) -> Box<dyn Analysis> {
    let unknowns: Vec<_> = (0..matrix.size()).map(|entity| Unknown { entity, component: 0 }).collect();
    let coordinates: Vec<_> = (0..matrix.size()).map(|i| [i as f64, 0.0, 0.0]).collect();
    let structure = Structure::new(&unknowns, &coordinates);
    solver.analyse(matrix, &structure).expect("structure fits")
}

fn analyse(matrix: &SymmetricMatrix) -> Box<dyn Analysis> {
    analyse_with(&SparseCholesky, matrix)
}

fn factorize_with(solver: &dyn LinearSolver, matrix: SymmetricMatrix) -> Box<dyn Factorization> {
    analyse_with(solver, &matrix).factorize(matrix).expect("positive definite")
}

fn factorize(matrix: SymmetricMatrix) -> Result<Box<dyn Factorization>, SolveError> {
    analyse(&matrix).factorize(matrix)
}

/// Regular grid of points. Its unknowns are numbered at random, so that eliminating them in the given order would
/// fill most of the factor, and so that an unknown and its point have different indices.
struct Grid {
    shape: [usize; 3],
    /// Point of each unknown.
    points: Vec<usize>,
}

impl Grid {
    fn new(shape: [usize; 3]) -> Self {
        let mut points: Vec<_> = (0..shape.iter().product()).collect();
        points.sort_by_key(|&point| bits(point));
        Self { shape, points }
    }

    fn size(&self) -> usize {
        self.points.len()
    }

    fn position(&self, point: usize) -> [usize; 3] {
        let [nx, ny, _] = self.shape;
        [point % nx, point / nx % ny, point / (nx * ny)]
    }

    /// Pairs of neighbouring points, each once.
    fn neighbours(&self) -> impl Iterator<Item = (usize, usize)> {
        let strides = [1, self.shape[0], self.shape[0] * self.shape[1]];
        (0..self.size()).flat_map(move |point| {
            let position = self.position(point);
            (0..3).filter(move |&d| position[d] + 1 < self.shape[d]).map(move |d| (point, point + strides[d]))
        })
    }

    /// Seven-point Laplacian times `scale`, plus `diagonal` for each point. Outside of the grid the solution is zero.
    fn matrix(&self, scale: f64, diagonal: impl Fn(usize) -> f64) -> SymmetricMatrix {
        let mut unknown = vec![0; self.size()];
        self.points.iter().enumerate().for_each(|(k, &point)| unknown[point] = k);
        let off = self.neighbours().map(|(p, q)| (unknown[p], unknown[q], -scale));
        let on = (0..self.size()).map(|p| (unknown[p], unknown[p], 6.0 * scale + diagonal(p)));
        matrix(self.size(), &off.chain(on).collect::<Vec<_>>())
    }

    /// Product of [`matrix`](Self::matrix) with values at the points, from the stencil.
    fn multiply(&self, scale: f64, diagonal: impl Fn(usize) -> f64, x: &[f64]) -> Vec<f64> {
        let mut y: Vec<_> = x.iter().enumerate().map(|(p, x)| (6.0 * scale + diagonal(p)) * x).collect();
        for (p, q) in self.neighbours() {
            y[p] -= scale * x[q];
            y[q] -= scale * x[p];
        }
        y
    }

    /// Values at the points in the order of the unknowns.
    fn numbered(&self, x: &[f64]) -> Vec<f64> {
        self.points.iter().map(|&point| x[point]).collect()
    }

    fn analyse(&self, solver: &dyn LinearSolver, matrix: &SymmetricMatrix) -> Box<dyn Analysis> {
        let unknowns: Vec<_> = self.points.iter().map(|&entity| Unknown { entity, component: 0 }).collect();
        let coordinates = self.coordinates();
        let structure = Structure::new(&unknowns, &coordinates);
        solver.analyse(matrix, &structure).expect("structure fits")
    }

    /// Points 1 mm apart.
    fn coordinates(&self) -> Vec<[f64; 3]> {
        (0..self.size()).map(|point| self.position(point).map(|i| i as f64 * 1e-3)).collect()
    }
}

/// `v = Π sin(π m (i + 1) / (n + 1))` over the three directions vanishes one step outside of the grid, and
/// `2 sin a - sin(a - b) - sin(a + b) = 4 sin²(b / 2) sin a` makes it an eigenvector of the Laplacian with the
/// eigenvalue `λ = Σ 4 sin²(π m / (2 (n + 1)))`. The extreme eigenvalues give κ = 116.
///
/// The other loads are the exact products with integer solutions, which contain all eigenvectors.
#[test]
fn laplacian_with_known_solutions() {
    SOLVERS.into_iter().for_each(check_laplacian_with_known_solutions);
}

fn check_laplacian_with_known_solutions(solver: &dyn LinearSolver) {
    let grid = Grid::new([15, 16, 17]);
    let matrix = grid.matrix(1.0, |_| 0.0);
    let analysis = grid.analyse(solver, &matrix);

    let size = grid.size();
    let factorization = analysis.factorize(matrix.clone()).expect("positive definite");
    assert!(*factorization.matrix() == matrix);
    // Whatever the factorization needs, it must own.
    drop((matrix, analysis));
    let solve = |load: &[f64]| {
        let solution = factorization.solve(load).expect("accurate");
        // Both solvers go down to the level of rounding: a row has up to 7 entries, and each product, sum and entry of the solution is rounded.
        assert!(solution.backward_error <= 16.0 * f64::EPSILON, "{:e}", solution.backward_error);
        solution.values
    };

    for modes in [[1, 1, 1], [1, 2, 3], [15, 16, 17], [4, 16, 1]] {
        let angle = |d: usize| PI * modes[d] as f64 / (grid.shape[d] + 1) as f64;
        let eigenvalue: f64 = (0..3).map(|d| 4.0 * (angle(d) / 2.0).sin().powi(2)).sum();
        let vector: Vec<f64> = (0..size)
            .map(|p| (0..3).map(|d| (angle(d) * (grid.position(p)[d] + 1) as f64).sin()).product())
            .collect();
        let expected: Vec<_> = vector.iter().map(|v| v / eigenvalue).collect();
        assert_close(&solve(&grid.numbered(&vector)), &grid.numbered(&expected), &format!("{modes:?}"));
    }

    let [first, second] = [1, 2].map(|seed| {
        let expected = integers(seed, size);
        let load = grid.numbered(&grid.multiply(1.0, |_| 0.0, &expected));
        let values = solve(&load);
        assert_close(&values, &grid.numbered(&expected), "integer solution");
        (load, values)
    });
    let combine =
        |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| 2.0 * a - 5.0 * b).collect() };
    assert_close(&solve(&combine(&first.0, &second.0)), &combine(&first.1, &second.1), "superposition");
    // Solving must not change the factorization.
    assert_close(&solve(&first.0), &first.1, "first load again");
}

#[test]
fn the_factor_is_smaller_than_that_of_a_band() {
    let grid = Grid::new([15, 16, 17]);
    let matrix = grid.matrix(1.0, |_| 0.0);
    let analysis = grid.analyse(&SparseCholesky, &matrix);
    // The factor holds at least the lower triangle of the matrix. Elimination in the order of the grid, without any
    // search for a good one, would fill a band of 15 * 16 entries below the diagonal.
    let size = grid.size();
    let lower_triangle = (matrix.values().len() + size) / 2;
    let bytes = analysis.factor_bytes();
    assert!(bytes >= 8 * lower_triangle, "{bytes} bytes for {lower_triangle} entries");
    assert!(bytes < 8 * size * (15 * 16 + 1), "{bytes} bytes are more than a band matrix needs");
}

/// Matrices as in time stepping, conduction plus heat capacity over step size, for several step sizes. The
/// capacities are 1 to 5, so κ stays below that of the Laplacian alone, 57.
#[test]
fn one_analysis_serves_matrices_and_threads() {
    SOLVERS.into_iter().for_each(check_one_analysis_serves_matrices_and_threads);
}

fn check_one_analysis_serves_matrices_and_threads(solver: &dyn LinearSolver) {
    let grid = Grid::new([10, 11, 12]);
    let size = grid.size();
    let capacity = |point: usize| (bits(point) % 5 + 1) as f64;
    let steps = [(1.0, 0.0), (1.0, 1.0), (1.0, 100.0), (400.0, 1.0), (0.0, 1.0), (3.0, 7.0)];
    let system = |(conductance, rate): (f64, f64)| {
        let expected = integers(rate as usize, size);
        let load = grid.multiply(conductance, |p| rate * capacity(p), &expected);
        let matrix = grid.matrix(conductance, |p| rate * capacity(p));
        (matrix, grid.numbered(&load), grid.numbered(&expected))
    };

    // Only the pattern matters: the values are still zero.
    let pairs: Vec<_> = {
        let filled = grid.matrix(1.0, |_| 0.0);
        let rows = filled.row_starts().windows(2).enumerate();
        rows.flat_map(|(i, row)| filled.columns()[row[0]..row[1]].iter().map(move |&j| [i, j])).collect()
    };
    let empty = SymmetricMatrix::with_pattern(size, pairs.iter().map(|pair| pair.as_slice()));
    let analysis = grid.analyse(solver, &empty);
    drop(empty);

    // All factorizations exist at the same time.
    let factorizations: Vec<_> = steps
        .iter()
        .map(|&step| analysis.factorize(system(step).0).unwrap_or_else(|e| panic!("{step:?}: {e}")))
        .collect();
    for (factorization, &step) in factorizations.iter().zip(&steps) {
        let (_, load, expected) = system(step);
        let solution = factorization.solve(&load).expect("accurate");
        assert_close(&solution.values, &expected, &format!("{step:?}"));
    }

    // Every thread factorizes its own matrix and solves with all of the shared factorizations.
    std::thread::scope(|scope| {
        for thread in 0..8 {
            let (analysis, factorizations, system) = (&analysis, &factorizations, &system);
            scope.spawn(move || {
                let (matrix, load, expected) = system(steps[thread % steps.len()]);
                let own = analysis.factorize(matrix).expect("positive definite");
                assert_close(&own.solve(&load).expect("accurate").values, &expected, "own");
                for k in 0..steps.len() {
                    let k = (k + thread) % steps.len();
                    let (_, load, expected) = system(steps[k]);
                    let solution = factorizations[k].solve(&load).expect("accurate");
                    assert_close(&solution.values, &expected, "shared");
                }
            });
        }
    });
}

/// Three components per point, coupled by the block B = [4 1 0; 1 3 1; 0 1 2] with the eigenvalues 3 and 3 ± √3:
/// the matrix is the Laplacian with every entry multiplied by B. κ = 31.4 * 3.73 = 117. One component is missing at some
/// points, as with a roller support: its rows and columns are left out, which cannot increase κ.
#[test]
fn several_components_per_point() {
    SOLVERS.into_iter().for_each(check_several_components_per_point);
}

fn check_several_components_per_point(solver: &dyn LinearSolver) {
    const BLOCK: [[f64; 3]; 3] = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]];
    let grid = Grid::new([8, 7, 9]);
    let unknowns: Vec<_> = (0..3 * grid.size())
        .map(|k| Unknown { entity: grid.points[k / 3], component: k % 3 })
        .filter(|unknown| unknown.component != unknown.entity % 11)
        .collect();
    let mut index = vec![[None; 3]; grid.size()];
    unknowns.iter().enumerate().for_each(|(k, u)| index[u.entity][u.component] = Some(k));

    let mut entries = Vec::new();
    let blocks = (0..grid.size()).map(|p| (p, p, 6.0)).chain(grid.neighbours().map(|(p, q)| (p, q, -1.0)));
    for (p, q, factor) in blocks {
        for (a, row) in BLOCK.iter().enumerate() {
            for (b, value) in row.iter().enumerate().filter(|&(b, _)| p != q || a <= b) {
                if let (Some(i), Some(j)) = (index[p][a], index[q][b]) {
                    entries.push((i, j, factor * value));
                }
            }
        }
    }
    let expected = integers(3, unknowns.len());
    let mut load = vec![0.0; unknowns.len()];
    for &(i, j, value) in &entries {
        load[i] += value * expected[j];
        if i != j {
            load[j] += value * expected[i];
        }
    }

    let coordinates = grid.coordinates();
    let structure = Structure::new(&unknowns, &coordinates);
    let matrix = matrix(unknowns.len(), &entries);
    let analysis = solver.analyse(&matrix, &structure).expect("structure fits");
    let solution = analysis.factorize(matrix).expect("positive definite").solve(&load).expect("accurate");
    assert_close(&solution.values, &expected, "coupled components");
}

/// Conductors of 1 W/K along the edges of a grid, with the temperature of its surface prescribed. In the interior,
/// second differences of `u = x² - y² + 3 x z - 2 y` add up to zero and those of `u = 300 + x²` to 2, so these are the
/// solutions for no heat and for -2 W at each interior point. Reactions are the exact products with `u`.
#[test]
fn prescribed_surface_with_two_load_cases() {
    SOLVERS.into_iter().for_each(check_prescribed_surface_with_two_load_cases);
}

fn check_prescribed_surface_with_two_load_cases(solver: &dyn LinearSolver) {
    let grid = Grid::new([12, 9, 10]);
    let size = grid.size();
    let edges: Vec<_> = grid.neighbours().collect();
    // Unknowns of the full system are numbered like the points.
    let mut entries: Vec<_> = edges.iter().map(|&(p, q)| (p, q, -1.0)).collect();
    entries.extend(edges.iter().flat_map(|&(p, q)| [(p, p, 1.0), (q, q, 1.0)]));
    let full = matrix(size, &entries);

    let on_surface = |p: usize| (0..3).any(|d| [0, grid.shape[d] - 1].contains(&grid.position(p)[d]));
    let surface: Vec<_> = (0..size).filter(|&p| on_surface(p)).collect();
    let elimination = Elimination::new(size, &surface);
    let reduced = elimination.reduce_matrix(&full);
    let unknowns: Vec<_> =
        elimination.free().iter().map(|&entity| Unknown { entity, component: 0 }).collect();
    let coordinates = grid.coordinates();
    let structure = Structure::new(&unknowns, &coordinates);
    let analysis = solver.analyse(&reduced, &structure).expect("structure fits");
    let factorization = analysis.factorize(reduced).expect("positive definite");

    let harmonic = |[x, y, z]: [f64; 3]| x * x - y * y + 3.0 * x * z - 2.0 * y;
    let heated = |[x, _, _]: [f64; 3]| 300.0 + x * x;
    type Field = dyn Fn([f64; 3]) -> f64;
    let cases: [(&Field, f64); 2] = [(&harmonic, 0.0), (&heated, -2.0)];
    for (field, heat) in cases {
        let exact: Vec<_> = (0..size).map(|p| field(grid.position(p).map(|i| i as f64))).collect();
        let load: Vec<_> = (0..size).map(|p| if on_surface(p) { 0.0 } else { heat }).collect();
        let values: Vec<_> = (0..size).map(|p| if on_surface(p) { exact[p] } else { f64::NAN }).collect();
        let solution =
            factorization.solve(&elimination.reduce_load(&full, &load, &values)).expect("accurate");
        let solution = elimination.expand(&solution.values, &values);
        assert_close(&solution, &exact, "temperature");

        let mut flows = vec![0.0; size];
        for &(p, q) in &edges {
            flows[p] += exact[p] - exact[q];
            flows[q] += exact[q] - exact[p];
        }
        let reactions = elimination.reactions(&full, &load, &solution);
        // A change of the solution by δ changes the reactions by at most ‖K‖ δ, and ‖K‖ is below 12 W/K.
        let allowed = 12.0 * TOLERANCE * norm(&exact);
        for p in 0..size {
            let expected = if on_surface(p) { flows[p] } else { 0.0 };
            assert!((reactions[p] - expected).abs() <= allowed, "reaction {} at {p}", reactions[p]);
        }
    }
}

/// With powers of four on the diagonal, every operation of a Cholesky factorization is exact, for any κ.
#[test]
fn trivial_matrices_are_solved_exactly() {
    SOLVERS.into_iter().for_each(check_trivial_matrices_are_solved_exactly);
}

fn check_trivial_matrices_are_solved_exactly(solver: &dyn LinearSolver) {
    let empty = factorize_with(solver, matrix(0, &[]));
    let solution = empty.solve(&[]).expect("nothing to solve");
    assert!(solution.values.is_empty());
    assert_eq!(solution.relative_residual, 0.0);

    let single = factorize_with(solver, matrix(1, &[(0, 0, 4.0)]));
    assert_eq!(single.solve(&[6.0]).expect("accurate").values, [1.5]);

    let powers: Vec<_> = (0..41).map(|i| 4_f64.powi((17 * i) % 41 - 20)).collect();
    let entries: Vec<_> = powers.iter().enumerate().map(|(i, &value)| (i, i, value)).collect();
    let expected = integers(4, powers.len());
    let load: Vec<_> = powers.iter().zip(&expected).map(|(value, x)| value * x).collect();
    let matrix = matrix(41, &entries);
    // Without fill, a count of entries instead of bytes is noticed.
    assert!(analyse_with(solver, &matrix).factor_bytes() >= 8 * 41);
    let solution = factorize_with(solver, matrix).solve(&load).expect("accurate");
    assert_eq!(solution.values, expected);
    assert_eq!(solution.relative_residual, 0.0);
}

/// Points in a row joined by springs of stiffness 1. The spring that ties the middle one to the ground has the
/// stiffness `anchor` and is stretched by a force of 1.5; the other forces are ±0.3 and cancel in groups of four.
/// Displacements are then `x = 1.5 / anchor`, up to 0.6.
///
/// `anchor` is a power of two, so all `x` lie between two powers of two and are multiples of the same u = ε(x), the
/// spacing of doubles there. So is `-x[i - 1] + 2 x[i] - x[i + 1]`, which is computed without rounding from left to
/// right. It misses 0.3 by at least 0.2 u, because 0.3 times a power of two has a fractional part of 0.2, 0.4, 0.6 or 0.8. The residual is
/// thus known almost exactly, and has a lower bound for all vectors of doubles.
struct Chain {
    matrix: SymmetricMatrix,
    load: Vec<f64>,
    /// Smallest relative residual possible.
    lower_bound: f64,
}

impl Chain {
    const SIZE: usize = 4000;

    fn new(anchor: f64) -> Self {
        let mut entries = vec![(Self::SIZE / 2, Self::SIZE / 2, anchor)];
        for i in 1..Self::SIZE {
            entries.extend([(i - 1, i, -1.0), (i - 1, i - 1, 1.0), (i, i, 1.0)]);
        }
        let mut load: Vec<_> = (0..Self::SIZE).map(|i| [0.3, -0.3, -0.3, 0.3][i % 4]).collect();
        load[Self::SIZE / 2] += 1.5;
        // The spacing between 1 / anchor and 2 / anchor. 0.19 instead of 0.2 allows for the rounding of 0.3 itself.
        let spacing = f64::EPSILON / anchor;
        let lower_bound = 0.19 * spacing * ((Self::SIZE - 3) as f64).sqrt() / norm(&load);
        Self { matrix: matrix(Self::SIZE, &entries), load, lower_bound }
    }
}

/// The residual of a well-conditioned system is mostly the rounding of its own evaluation, and says nothing. Here it
/// is known to 1 %: only the row of the anchor rounds, by about u, while the norm over all rows is at least 12 u.
#[test]
fn relative_residual_is_the_true_one() {
    SOLVERS.into_iter().for_each(check_relative_residual_is_the_true_one);
}

fn check_relative_residual_is_the_true_one(solver: &dyn LinearSolver) {
    let chain = Chain::new(2_f64.powi(-10));
    let factorization = factorize_with(solver, chain.matrix.clone());
    let solution = factorization.solve(&chain.load).expect("accurate");
    let product = chain.matrix.multiply(&solution.values);
    let residual: Vec<_> = chain.load.iter().zip(&product).map(|(f, y)| f - y).collect();
    let expected = norm(&residual) / norm(&chain.load);
    assert!(expected >= chain.lower_bound, "{expected:e} contradicts the derivation");
    let found = solution.relative_residual;
    assert!((found - expected).abs() <= 0.01 * expected, "{found:e}, expected {expected:e}");

    let zero = factorization.solve(&vec![0.0; Chain::SIZE]).expect("zero is exact");
    assert!(zero.values.iter().all(|&x| x == 0.0));
    assert_eq!((zero.relative_residual, zero.backward_error), (0.0, 0.0));
}

/// Large, nearly uniform solutions leave a residual that is large compared with the load, only because they are
/// rounded to doubles. They are as accurate as the system allows and must be accepted.
#[test]
fn rounding_of_a_large_solution_is_no_error() {
    SOLVERS.into_iter().for_each(check_rounding_of_a_large_solution_is_no_error);
}

fn check_rounding_of_a_large_solution_is_no_error(solver: &dyn LinearSolver) {
    let chain = Chain::new(2_f64.powi(-20));
    assert!(chain.lower_bound > 1e-10, "{:e}", chain.lower_bound);
    let solution = factorize_with(solver, chain.matrix).solve(&chain.load).expect("accurate");
    // The condition number is at most 4 * 4000 * 2^20 = 1.7e10. Times 4 ε, that is 1.5e-5.
    let mean = 1.5 * 2_f64.powi(20);
    assert!(solution.values.iter().all(|x| (x / mean - 1.0).abs() <= 2e-5));

    // A copper bar in cells of 1 mm, cooled at one end only by h = 10 W/(m² K): uniform at 293.15 K. The condition
    // number 4 * 4e5 / (10 / 2560) = 4.1e8 times 4 ε gives 1.1e-4 K.
    let cells = 2560;
    let mut entries = vec![(0, 0, 10.0)];
    for i in 1..cells {
        entries.extend([(i - 1, i, -4e5), (i - 1, i - 1, 4e5), (i, i, 4e5)]);
    }
    let mut load = vec![0.0; cells];
    load[0] = 10.0 * 293.15;
    let solution = factorize_with(solver, matrix(cells, &entries)).solve(&load).expect("accurate");
    assert!(solution.values.iter().all(|x| (x - 293.15).abs() <= 1.1e-4));
}

#[test]
fn overflow_is_an_error() {
    SOLVERS.into_iter().for_each(check_overflow_is_an_error);
}

fn check_overflow_is_an_error(solver: &dyn LinearSolver) {
    // The solution 1e400 is not a double. A residual of NaN must not pass as a small one.
    let factorization = factorize_with(solver, matrix(1, &[(0, 0, 1e-200)]));
    let result = factorization.solve(&[1e200]);
    assert!(matches!(result, Err(SolveError::Inaccurate { .. })), "{result:?}");
}

#[test]
fn matrices_that_are_not_positive_definite() {
    let unknown = |size: usize, entries: &[(usize, usize, f64)]| match factorize(matrix(size, entries)).err()
    {
        Some(SolveError::NotPositiveDefinite { unknown }) => unknown,
        other => panic!("{entries:?}: {other:?}"),
    };
    assert_eq!(unknown(1, &[(0, 0, 0.0)]), 0);
    assert_eq!(unknown(1, &[(0, 0, -1.0)]), 0);
    // Eigenvalues -1 and 3.
    assert!(unknown(2, &[(0, 0, 1.0), (0, 1, 2.0), (1, 1, 1.0)]) < 2);
    // A bar without support. In both orders of elimination, the second pivot is exactly 4 - 4 * 4 / 4 = 0.
    assert!(unknown(2, &[(0, 0, 4.0), (0, 1, -4.0), (1, 1, 4.0)]) < 2);
}

/// The same for a dense matrix, large enough to be factorized in blocks. Without the bad entry, its eigenvalues are 1
/// and 201, so only the elimination of that entry can fail.
#[test]
fn the_failing_unknown_of_a_dense_block_has_its_original_number() {
    let size = 200;
    for bad in (0..size).step_by(13) {
        let mut entries: Vec<_> = (0..size).flat_map(|i| (i..size).map(move |j| (i, j, 1.0))).collect();
        entries.extend((0..size).map(|i| (i, i, 1.0)));
        entries.push((bad, bad, -1000.0));
        let result = factorize(matrix(size, &entries)).err();
        assert_eq!(result, Some(SolveError::NotPositiveDefinite { unknown: bad }));
    }
}

/// Bodies whose temperature nothing fixes. Their matrices are singular, but rounding often leaves a tiny positive
/// last pivot instead of zero. The huge solution that follows would have a small backward error.
#[test]
fn floating_bodies_are_not_positive_definite() {
    let conductors = |links: &[(usize, usize, f64)]| -> Vec<_> {
        links.iter().flat_map(|&(i, j, c)| [(i, i, c), (j, j, c), (i, j, -c)]).collect()
    };
    let check = |size: usize, links: &[(usize, usize, f64)], name: &str| {
        let mut entries = conductors(links);
        let result = factorize(matrix(size, &entries)).err();
        assert!(matches!(result, Some(SolveError::NotPositiveDefinite { .. })), "{name}: {result:?}");
        // A weak link to the surroundings makes the same body solvable.
        entries.push((0, 0, 1e-4));
        assert!(factorize(matrix(size, &entries)).is_ok(), "{name}, anchored");
    };
    for (a, b, c) in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)] {
        check(3, &[(a, b, 0.1), (b, c, 0.3)], "three points");
    }
    // Conductances from 0.1 to 100, in grids small and large enough for every way of factorizing.
    for n in [3, 5, 8, 14] {
        for seed in 0..5 {
            let mut links = Vec::new();
            for point in 0..n * n * n {
                for (axis, stride) in [1, n, n * n].into_iter().enumerate() {
                    if point / stride % n + 1 < n {
                        let random =
                            (bits((seed * 10_000 + point) * 3 + axis) >> 11) as f64 / (1_u64 << 53) as f64;
                        links.push((point, point + stride, 10_f64.powf(3.0 * random - 1.0)));
                    }
                }
            }
            check(n * n * n, &links, &format!("grid {n}, seed {seed}"));
        }
    }
}

/// Sixty separate chains of four unknowns with `d` on the diagonal and -1 beside it have the eigenvalues
/// `d - 2 cos(π k / 5)`: positive for d = 2, and -0.62 to 2.62 for d = 1. No rounding hides such a negative eigenvalue.
/// Each chain is the bad one in turn. Unknowns are numbered at random, so an index of the reordered matrix points to
/// another chain for most of them.
#[test]
fn the_failing_unknown_has_its_original_number() {
    let parts = 60;
    let size = 4 * parts;
    // Position of each unknown, four in a row for each chain, and the other way round.
    let mut positions: Vec<_> = (0..size).collect();
    positions.sort_by_key(|&position| bits(position));
    let mut unknowns = vec![0; size];
    positions.iter().enumerate().for_each(|(unknown, &position)| unknowns[position] = unknown);

    let system = |bad: Option<usize>| {
        let mut entries = Vec::new();
        for (part, chain) in unknowns.chunks(4).enumerate() {
            let diagonal = if bad == Some(part) { 1.0 } else { 2.0 };
            entries.extend(chain.iter().map(|&i| (i, i, diagonal)));
            entries.extend(chain.windows(2).map(|pair| (pair[0], pair[1], -1.0)));
        }
        matrix(size, &entries)
    };
    let analysis = analyse(&system(None));
    for bad in 0..parts {
        match analysis.factorize(system(Some(bad))).err() {
            Some(SolveError::NotPositiveDefinite { unknown }) => {
                assert_eq!(positions.get(unknown).map(|p| p / 4), Some(bad), "unknown {unknown}");
            }
            other => panic!("bad part {bad}: {other:?}"),
        }
    }
    // A failure leaves the analysis usable.
    let expected = integers(5, size);
    let good = system(None);
    let load = good.multiply(&expected);
    let solution = analysis.factorize(good).expect("positive definite").solve(&load).expect("accurate");
    assert_close(&solution.values, &expected, "after failures");
}

/// Chain of six unknowns, 4 on the diagonal and -1 beside it, with changes added.
fn small(changes: &[(usize, usize, f64)]) -> SymmetricMatrix {
    let on = (0..6).map(|i| (i, i, 4.0));
    let entries: Vec<_> = on.chain((1..6).map(|i| (i - 1, i, -1.0))).chain(changes.iter().copied()).collect();
    matrix(6, &entries)
}

#[test]
fn data_that_do_not_fit_are_errors() {
    SOLVERS.into_iter().for_each(check_data_that_do_not_fit_are_errors);
}

fn check_data_that_do_not_fit_are_errors(solver: &dyn LinearSolver) {
    let analysis = analyse_with(solver, &small(&[]));
    for size in [0, 5, 7] {
        let other = matrix(size, &(0..size).map(|i| (i, i, 1.0)).collect::<Vec<_>>());
        let error = analysis.factorize(other).err();
        assert!(
            matches!(error, Some(SolveError::Size { expected: 6, found, .. }) if found == size),
            "matrix of size {size}: {error:?}"
        );
    }

    let diagonal = matrix(6, &(0..6).map(|i| (i, i, 4.0)).collect::<Vec<_>>());
    // As many entries in total as the analysed matrix, and in the second case also in each row.
    let moved = |pairs: [(usize, usize); 5]| {
        let on = (0..6).map(|i| (i, i, 4.0));
        matrix(6, &on.chain(pairs.map(|(i, j)| (i, j, -1.0))).collect::<Vec<_>>())
    };
    let others = [
        ("missing entries", diagonal),
        ("additional entry", small(&[(0, 5, -1.0)])),
        ("moved entry", moved([(0, 1), (1, 2), (2, 3), (3, 4), (3, 5)])),
        ("same row lengths", moved([(0, 2), (2, 1), (1, 3), (3, 4), (4, 5)])),
    ];
    for (name, other) in others {
        assert_eq!(analysis.factorize(other).err(), Some(SolveError::Pattern), "{name}");
    }

    let factorization = analysis.factorize(small(&[])).expect("positive definite");
    for length in [0, 5, 7] {
        let result = factorization.solve(&vec![1.0; length]);
        assert!(
            matches!(result, Err(SolveError::Size { expected: 6, found, .. }) if found == length),
            "load of length {length}: {result:?}"
        );
    }

    let analyse = |unknowns: usize, points: usize| {
        let unknowns: Vec<_> = (0..unknowns).map(|k| Unknown { entity: k / 3, component: k % 3 }).collect();
        let coordinates = vec![[0.0; 3]; points];
        let structure = Structure::new(&unknowns, &coordinates);
        solver.analyse(&small(&[]), &structure).err()
    };
    assert_eq!(analyse(6, 2), None);
    assert_eq!(analyse(6, 5), None, "points without unknowns");
    for (unknowns, points) in [(5, 2), (7, 3), (0, 0), (6, 1), (6, 0)] {
        let error = analyse(unknowns, points);
        assert!(matches!(error, Some(SolveError::Size { .. })), "{unknowns}, {points}: {error:?}");
    }
}

#[test]
fn values_that_are_not_finite_are_errors() {
    SOLVERS.into_iter().for_each(check_values_that_are_not_finite_are_errors);
}

fn check_values_that_are_not_finite_are_errors(solver: &dyn LinearSolver) {
    let analysis = analyse_with(solver, &small(&[]));
    let factorization = analysis.factorize(small(&[])).expect("positive definite");
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (i, j) in [(0, 0), (5, 5), (2, 3)] {
            let error = analysis.factorize(small(&[(i, j, value)])).err();
            assert!(matches!(error, Some(SolveError::NotFinite(_))), "{value} at ({i}, {j}): {error:?}");
        }
        for i in [0, 5] {
            let mut load = vec![1.0; 6];
            load[i] = value;
            let result = factorization.solve(&load);
            assert!(matches!(result, Err(SolveError::NotFinite(_))), "{value} at {i}: {result:?}");
        }
    }
}

/// The solution for `2^n f` is `2^n x`, digit for digit, down to the smallest numbers, which have fewer digits. Loads that
/// fade away over time reach them.
#[test]
fn tiny_loads_are_solved_like_others() {
    SOLVERS.into_iter().for_each(check_tiny_loads_are_solved_like_others);
}

fn check_tiny_loads_are_solved_like_others(solver: &dyn LinearSolver) {
    let diagonal = (0..50).map(|i| (i, i, 2.1e3));
    let entries: Vec<_> = diagonal.chain((1..50).map(|i| (i - 1, i, -1e3))).collect();
    let factorization = factorize_with(solver, matrix(50, &entries));
    let load = integers(3, 50);
    let solution = factorization.solve(&load).expect("solvable");
    for exponent in [-300, -600, -1000, -1030, -1050, -1070, -1080] {
        // Two factors, because the smallest powers of two are not all numbers of full precision.
        let scaled = |x: &[f64]| -> Vec<f64> {
            x.iter().map(|x| x * 2_f64.powi(exponent / 2) * 2_f64.powi(exponent - exponent / 2)).collect()
        };
        let tiny = scaled(&load);
        let found = factorization.solve(&tiny).unwrap_or_else(|error| panic!("2^{exponent}: {error}"));
        assert!(found.backward_error <= MAX_BACKWARD_ERROR, "2^{exponent}: {:e}", found.backward_error);
        if exponent >= -1000 {
            assert_eq!(found.values, scaled(&solution.values), "2^{exponent}");
        }
    }
}

// Order of elimination.

/// Grid of entities with three unknowns each, all connected with those of the neighbours, as in elasticity. Some unknowns are missing, as if supports held them. `place` gives the coordinates
/// that the solver sees. They may only change the size of the factor, never the solution.
fn assert_solved(name: &str, place: impl Fn([usize; 3]) -> [f64; 3]) {
    const N: [usize; 3] = [9, 7, 5];
    let entity = |[i, j, k]: [usize; 3]| i + N[0] * (j + N[1] * k);
    let cells: Vec<[usize; 3]> =
        (0..N[0] * N[1] * N[2]).map(|e| [e % N[0], e / N[0] % N[1], e / N[0] / N[1]]).collect();
    let unknowns: Vec<Unknown> = (0..3 * cells.len())
        .filter(|i| bits(*i) % 7 > 0 && i / 3 != 50)
        .map(|i| Unknown { entity: i / 3, component: i % 3 })
        .collect();
    let index = |entity, component| unknowns.iter().position(|u| *u == Unknown { entity, component });
    let mut entries: Vec<(usize, usize, f64)> = Vec::new();
    for &cell in &cells {
        let ahead = (0..3)
            .filter(|&d| cell[d] + 1 < N[d])
            .map(|d| std::array::from_fn(|i| cell[i] + usize::from(i == d)));
        for other in ahead {
            let (a, b): (usize, usize) = (entity(cell), entity(other));
            for (p, q) in (0..9).map(|c| (c / 3, c % 3)) {
                if let (Some(i), Some(j)) = (index(a, p), index(b, q)) {
                    entries.push((i, j, if p == q { -1.0 } else { 0.25 }));
                }
            }
        }
    }
    // At most six neighbours with 1.5 each.
    entries.extend((0..unknowns.len()).map(|i| (i, i, 10.0)));
    let matrix = matrix(unknowns.len(), &entries);
    let coordinates: Vec<_> = cells.iter().map(|&cell| place(cell)).collect();
    let expected = integers(3, unknowns.len());
    let load = matrix.multiply(&expected);
    let analysis =
        SparseCholesky.analyse(&matrix, &Structure::new(&unknowns, &coordinates)).expect("valid structure");
    let solution = analysis.factorize(matrix).expect("positive definite").solve(&load).expect("accurate");
    assert_close(&solution.values, &expected, name);
}

#[test]
fn coordinates_do_not_change_the_solution() {
    assert_solved("grid", |cell| cell.map(|i| i as f64));
    assert_solved("thin", |[i, j, k]| [i as f64, j as f64, 1e-6 * k as f64]);
    assert_solved("one point", |_| [1.0; 3]);
    assert_solved("arbitrary", |[i, j, k]| {
        [0, 1, 2].map(|d| (bits(100 * i + 10 * j + k + 1000 * d) % 1000) as f64)
    });
    assert_solved("huge", |cell| cell.map(|i| i as f64 * 1e307));
    assert_solved("not a number", |[i, j, k]| {
        [if i == 3 { f64::NAN } else { i as f64 }, f64::INFINITY, (j + k) as f64]
    });
}

// Conjugate gradients.

/// A direction in which the energy is negative shows up during the iteration. Entries of the diagonal that are not positive are found before.
#[test]
fn conjugate_gradients_reject_matrices_that_are_not_positive_definite() {
    let solver = ConjugateGradients::default();
    for (entry, unknown) in [(0.0, 1), (-1.0, 1)] {
        let matrix = matrix(2, &[(0, 0, 1.0), (1, 1, entry)]);
        let error = analyse_with(&solver, &matrix).factorize(matrix).err();
        assert_eq!(error, Some(SolveError::NotPositiveDefinite { unknown }));
    }
    // Eigenvalues -1 for (1, -1) and 3 for (1, 1).
    let indefinite = factorize_with(&solver, matrix(2, &[(0, 0, 1.0), (0, 1, 2.0), (1, 1, 1.0)]));
    let error = indefinite.solve(&[1.0, -1.0]).err();
    assert!(matches!(error, Some(SolveError::NotPositiveDefinite { .. })), "{error:?}");
}

/// Solids in a ring joined by springs of 1 N/m, each held by a spring of stiffness `hold`. All diagonal entries are `2 + hold`, and the smallest eigenvalue `hold` belongs to equal displacements.
fn ring(hold: f64) -> SymmetricMatrix {
    let springs =
        (0..100).flat_map(|i| [(i.min((i + 1) % 100), i.max((i + 1) % 100), -1.0), (i, i, 2.0 + hold)]);
    matrix(100, &springs.collect::<Vec<_>>())
}

/// A solution that rounding could change noticeably is an error, although its backward error is small. The limit for conjugate gradients is an eigenvalue of 1e-11 of the matrix scaled to a unit diagonal, here `hold / (2 + hold)`.
/// A force on one solid contains the eigenvector. The direct solver checks its last pivot, which is larger by about the number of solids, so it accepts somewhat smaller eigenvalues.
#[test]
fn nearly_singular_matrices_are_rejected() {
    let mut load = vec![0.0; 100];
    load[3] = 1.0;
    let solve = |hold: f64| factorize_with(&ConjugateGradients::default(), ring(hold)).solve(&load);
    for hold in [1e-6, 1e-9, 1e-10, 2.2e-11] {
        let found = solve(hold).unwrap_or_else(|error| panic!("{hold:e}: {error}")).values;
        // The solids carry the force together and move by `1 / (100 hold)` on average. Entries of the matrix are rounded by up to 2.2e-16, which changes `hold`. Another ten of these for the solver.
        let mean = found.iter().sum::<f64>() / 100.0;
        assert!((mean * 100.0 * hold - 1.0).abs() < 2.5e-15 / hold, "{hold:e}: {mean}");
    }
    for hold in [1.8e-11, 1e-12, 1e-14] {
        assert_eq!(solve(hold).err(), Some(SolveError::IllConditioned), "{hold:e}");
    }
    // Rounding decides whether the force for the last displacement is positive.
    let found = solve(0.0).err();
    assert!(
        matches!(found, Some(SolveError::IllConditioned | SolveError::NotPositiveDefinite { .. })),
        "{found:?}"
    );
    let direct = |hold: f64| analyse(&ring(hold)).factorize(ring(hold)).err();
    assert_eq!(direct(1e-10), None);
    for hold in [1e-14, 0.0] {
        assert!(matches!(direct(hold), Some(SolveError::NotPositiveDefinite { .. })), "{hold:e}");
    }
}

/// Two separate rings with the eigenvalues 0.8e-11 and 2e-11 under equal forces. The one above the limit must not hide the one below it.
#[test]
fn one_part_that_is_hardly_held_is_enough() {
    let springs = (0..200).flat_map(|i| {
        let (ring, hold) = if i < 100 { (0, 1.6e-11) } else { (100, 4e-11) };
        let next = ring + (i + 1) % 100;
        [(i.min(next), i.max(next), -1.0), (i, i, 2.0 + hold)]
    });
    let mut load = vec![0.0; 200];
    (load[3], load[103]) = (1.0, 1.0);
    let matrix = matrix(200, &springs.collect::<Vec<_>>());
    let found = factorize_with(&ConjugateGradients::default(), matrix).solve(&load);
    assert_eq!(found.err(), Some(SolveError::IllConditioned));
}

/// Newton's method corrects such errors itself, so there only a solution is needed that reduces the error.
#[test]
fn corrections_may_be_ill_conditioned() {
    let mut load = vec![0.0; 100];
    load[3] = 1.0;
    for solver in SOLVERS {
        let factorization = factorize_with(solver, ring(1e-12));
        let found = factorization.solve_correction(&load).expect("solvable").values;
        let mean = found.iter().sum::<f64>() / 100.0;
        assert!((mean * 1e-10 - 1.0).abs() < 1e-2, "{mean}");
    }
}

/// In a chain of 10 000 solids joined by springs of 1e-4 to 1e8 N/m, rounding moves the residual that the iteration updates away from the true one, to more than half the allowed backward error. The iteration must notice that and go on
/// from where it is.
#[test]
fn rounding_in_long_iterations_is_corrected() {
    const SIZE: usize = 10_000;
    let springs = (1..SIZE).flat_map(|i| {
        let stiffness = match (i % 7, i % 5) {
            (3, _) => 1e8,
            (_, 1) => 1e-4,
            _ => 1.0,
        };
        [(i - 1, i, -stiffness), (i - 1, i - 1, stiffness), (i, i, stiffness)]
    });
    let matrix = matrix(SIZE, &springs.chain([(0, 0, 0.01)]).collect::<Vec<_>>());
    let mut load = vec![0.0; SIZE];
    load[SIZE / 2] = 1.0;
    // The chain hardly holds its end, which only a correction allows.
    let factorization = factorize_with(&ConjugateGradients::default(), matrix);
    let solution = factorization.solve_correction(&load).expect("accurate");
    assert!(solution.backward_error <= 0.5 * MAX_BACKWARD_ERROR, "{:e}", solution.backward_error);
}

/// In exact arithmetic, the iteration ends after as many steps as the scaled matrix has different eigenvalues that the load contains. Here these are all 50: the eigenvalues of a chain are different,
/// and a force at its end contains all eigenvectors. Before that, the force has not even reached the other end.
#[test]
fn too_few_iterations_are_an_error() {
    let entries: Vec<_> = (0..50).map(|i| (i, i, 2.0)).chain((1..50).map(|i| (i - 1, i, -1.0))).collect();
    let mut load = vec![0.0; 50];
    load[0] = 1.0;
    let solve = |max_iterations| {
        factorize_with(&ConjugateGradients { max_iterations }, matrix(50, &entries)).solve(&load)
    };
    for allowed in [0, 1, 49] {
        match solve(allowed) {
            Err(SolveError::NotConverged { iterations, backward_error }) => {
                assert_eq!(iterations, allowed);
                assert!(backward_error > MAX_BACKWARD_ERROR, "{backward_error:e}");
            }
            other => panic!("{allowed} iterations: {other:?}"),
        }
    }
    // Displacements decrease linearly from the loaded end to the fixed points beyond the ends.
    let expected: Vec<_> = (0..50).map(|i| (50 - i) as f64 / 51.0).collect();
    assert_close(&solve(60).expect("accurate").values, &expected, "chain");
}

/// Equal digits for any number of threads, which direct solvers do not promise.
#[test]
fn conjugate_gradients_do_not_depend_on_the_thread_count() {
    let grid = Grid::new([30, 31, 32]);
    let load = integers(5, grid.size());
    let solve = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("threads");
        pool.install(|| {
            let matrix = grid.matrix(1.0, |_| 0.0);
            let analysis = grid.analyse(&ConjugateGradients::default(), &matrix);
            analysis.factorize(matrix).expect("positive definite").solve(&load).expect("accurate").values
        })
    };
    let expected = solve(1);
    assert!([2, 3, 8].into_iter().all(|threads| solve(threads) == expected));
}

/// The limit decides between both solvers, which are recognized by the memory they need.
#[test]
fn the_automatic_choice_follows_the_size_of_the_factor() {
    let grid = Grid::new([15, 16, 17]);
    let matrix = grid.matrix(1.0, |_| 0.0);
    let bytes = |solver: &dyn LinearSolver| grid.analyse(solver, &matrix).factor_bytes();
    let (direct, iterative) = (bytes(&SparseCholesky), bytes(&ConjugateGradients::default()));
    assert!(iterative < direct / 10, "{iterative} and {direct} bytes");
    assert_eq!(bytes(&Automatic::default()), direct);
    assert_eq!(bytes(&Automatic { max_factor_bytes: direct }), direct);
    assert_eq!(bytes(&Automatic { max_factor_bytes: direct - 1 }), iterative);
}

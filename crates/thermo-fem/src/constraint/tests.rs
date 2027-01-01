//! Elimination of prescribed values against hand and dense calculations. All data are small integers, so every sum
//! and product is exact and compared without a tolerance.

use std::panic::{AssertUnwindSafe, catch_unwind};

use super::{Elimination, residual};
use crate::assembly::SymmetricMatrix;

/// Reproducible pseudo-random bits from a key (SplitMix64).
fn bits(key: usize) -> u64 {
    let mut z = (key as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// What holds the prescribed values of a solution.
fn reactions(
    elimination: &Elimination,
    matrix: &SymmetricMatrix,
    load: &[f64],
    solution: &[f64],
) -> Vec<f64> {
    elimination.reactions(&residual(matrix, load, solution)).prescribed
}

/// Integer from `-limit` to `limit`.
fn integer(key: usize, limit: u64) -> f64 {
    (bits(key) % (2 * limit + 1)) as f64 - limit as f64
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

/// Heat conductors in W/K between five nodes: 0-1: 2, 1-2: 3, 2-3: 4, 3-4: 5, 1-4: 1. The diagonal is the sum of the
/// conductors at each node.
fn network() -> SymmetricMatrix {
    let (off, diagonal) = (
        [(0, 1, -2.0), (1, 2, -3.0), (2, 3, -4.0), (3, 4, -5.0), (1, 4, -1.0)],
        [(0, 0, 2.0), (1, 1, 6.0), (2, 2, 7.0), (3, 3, 9.0), (4, 4, 6.0)],
    );
    matrix(5, &[off, diagonal].concat())
}

/// Heat put into each node of the network in W, also into those with a prescribed temperature.
const HEAT: [f64; 5] = [7.0, -15.0, -4.0, -3.0, 2.0];

fn panics<T>(run: impl FnOnce() -> T) -> bool {
    catch_unwind(AssertUnwindSafe(|| drop(run()))).is_err()
}

/// The network with nodes 3 and 0 held at 20 K and 10 K. Rows 1, 2 and 4 of `K u = f` are
///
/// ```text
///  6 u1 - 3 u2 -   u4 = -15 + 2 * 10          =   5
/// -3 u1 + 7 u2        =  -4          + 4 * 20 =  76
///   -u1        + 6 u4 =   2          + 5 * 20 = 102
/// ```
///
/// with the solution u1 = 12, u2 = 16, u4 = 19. The heat supplied at a held node is what flows out through its
/// conductors less what is put in anyway: 2 (10 - 12) - 7 = -11 at node 0 and 4 (20 - 16) + 5 (20 - 19) + 3 = 24 at
/// node 3. Their sum, 13, balances the sum of `HEAT`, -13.
#[test]
fn network_solved_by_hand() {
    let matrix = network();
    // The entries for free unknowns must have no influence, not even as 0 * NaN.
    let values = [10.0, f64::NAN, f64::INFINITY, 20.0, f64::NAN];
    for prescribed in [&[3, 0][..], &[0, 3], &[3, 0, 3, 3, 0]] {
        let elimination = Elimination::new(5, prescribed, Vec::new());
        assert_eq!(elimination.free(), [1, 2, 4], "{prescribed:?}");

        let reduced = elimination.reduce_matrix(&matrix);
        assert_eq!(reduced.row_starts(), [0, 3, 5, 7]);
        assert_eq!(reduced.columns(), [0, 1, 2, 0, 1, 0, 2]);
        assert_eq!(reduced.values(), [6.0, -3.0, -1.0, -3.0, 7.0, -1.0, 6.0]);
        assert_eq!(elimination.reduce_load(&matrix, &HEAT, &values), [5.0, 76.0, 102.0]);

        let solution = elimination.expand(&[12.0, 16.0, 19.0], &values);
        assert_eq!(solution, [10.0, 12.0, 16.0, 20.0, 19.0]);
        assert_eq!(reactions(&elimination, &matrix, &HEAT, &solution), [-11.0, 0.0, 0.0, 24.0, 0.0]);

        // A solver leaves a small residual at the free nodes, which is not a reaction. One more kelvin at node 1
        // takes 2 W from the heat needed at node 0, and nothing from node 3.
        let inexact = [10.0, 13.0, 16.0, 20.0, 19.0];
        assert_eq!(reactions(&elimination, &matrix, &HEAT, &inexact), [-13.0, 0.0, 0.0, 24.0, 0.0]);
    }
}

/// Load cases differ in loads and prescribed values, and share the elimination.
#[test]
fn load_cases_share_an_elimination() {
    let (matrix, elimination) = (network(), Elimination::new(5, &[3, 0], Vec::new()));
    // Without heat, equal temperatures everywhere are the solution, and need none.
    let uniform = [300.0; 5];
    assert_eq!(elimination.reduce_load(&matrix, &[0.0; 5], &uniform), [600.0, 1200.0, 1500.0]);
    assert_eq!(reactions(&elimination, &matrix, &[0.0; 5], &uniform), [0.0; 5]);
    // Zero prescribed values leave the load of the free unknowns.
    assert_eq!(elimination.reduce_load(&matrix, &HEAT, &[0.0; 5]), [-15.0, -4.0, 2.0]);
}

/// Every result against sums over a dense matrix, for several shares of prescribed unknowns. Many stored entries are
/// zero: they must stay in the reduced pattern, which would otherwise depend on the values and not fit an analysis
/// made for another matrix of the same mesh.
#[test]
fn random_systems_match_dense_elimination() {
    let size = 60;
    for seed in 0..12 {
        let key = |k: usize| 10_000 * seed + k;
        let index = |k: usize| (bits(key(k)) % size as u64) as usize;
        let entries: Vec<_> =
            (0..250).map(|k| (index(3 * k), index(3 * k + 1), integer(key(3 * k + 2), 2))).collect();
        let full = matrix(size, &entries);
        assert!(full.values().iter().filter(|v| **v == 0.0).count() > 50, "too few stored zeros");
        let mut dense = vec![vec![0.0; size]; size];
        for &(i, j, value) in &entries {
            dense[i][j] += value;
            if i != j {
                dense[j][i] += value;
            }
        }

        // Unordered, with repetitions; from a few unknowns to most of them.
        let prescribed: Vec<_> = (0..5 + 10 * seed).map(|k| index(1000 + k)).collect();
        let free: Vec<_> = (0..size).filter(|i| !prescribed.contains(i)).collect();
        let vector = |start: usize| -> Vec<f64> { (0..size).map(|i| integer(key(start + i), 50)).collect() };
        let (load, solution) = (vector(2000), vector(3000));
        let mut values = solution.clone();
        free.iter().for_each(|&i| values[i] = f64::NAN);

        let elimination = Elimination::new(size, &prescribed, Vec::new());
        assert_eq!(elimination.free(), free);

        let position = |i: usize| free.iter().position(|&f| f == i);
        let kept: Vec<_> =
            entries.iter().filter_map(|&(i, j, value)| Some((position(i)?, position(j)?, value))).collect();
        assert!(elimination.reduce_matrix(&full) == matrix(free.len(), &kept), "matrix, seed {seed}");

        let reduced_load: Vec<_> = free
            .iter()
            .map(|&i| load[i] - prescribed_only(&prescribed, |j| dense[i][j] * solution[j]))
            .collect();
        assert_eq!(elimination.reduce_load(&full, &load, &values), reduced_load, "seed {seed}");

        let reduced_solution: Vec<_> = free.iter().map(|&i| solution[i]).collect();
        assert_eq!(elimination.expand(&reduced_solution, &values), solution, "seed {seed}");

        let expected: Vec<_> = (0..size)
            .map(|i| {
                let flow: f64 = (0..size).map(|j| dense[i][j] * solution[j]).sum();
                if prescribed.contains(&i) { flow - load[i] } else { 0.0 }
            })
            .collect();
        assert_eq!(reactions(&elimination, &full, &load, &solution), expected, "seed {seed}");
    }
}

/// Sum over the different indices in `prescribed`.
fn prescribed_only(prescribed: &[usize], term: impl Fn(usize) -> f64) -> f64 {
    let mut indices = prescribed.to_vec();
    indices.sort_unstable();
    indices.dedup();
    indices.into_iter().map(term).sum()
}

#[test]
fn nothing_prescribed() {
    let (matrix, elimination) = (network(), Elimination::new(5, &[], Vec::new()));
    assert_eq!(elimination.free(), [0, 1, 2, 3, 4]);
    assert_eq!(elimination.reduce_matrix(&matrix), matrix);
    assert_eq!(elimination.reduce_load(&matrix, &HEAT, &[f64::NAN; 5]), HEAT);
    let solution = [1.0, 2.0, 3.0, 4.0, 5.0];
    assert_eq!(elimination.expand(&solution, &[f64::NAN; 5]), solution);
    assert_eq!(reactions(&elimination, &matrix, &HEAT, &solution), [0.0; 5]);
}

#[test]
fn everything_prescribed() {
    let (matrix, elimination) = (network(), Elimination::new(5, &[4, 2, 0, 1, 3], Vec::new()));
    let values = [10.0, 12.0, 16.0, 20.0, 19.0];
    assert!(elimination.free().is_empty());
    assert_eq!(elimination.reduce_matrix(&matrix), SymmetricMatrix::with_pattern(0, []));
    assert!(elimination.reduce_load(&matrix, &HEAT, &values).is_empty());
    assert_eq!(elimination.expand(&[], &values), values);
    assert_eq!(reactions(&elimination, &matrix, &HEAT, &values), [-11.0, 0.0, 0.0, 24.0, 0.0]);
    // One more kelvin at node 0 sends 2 W to node 1: K (1, 0, 0, 0, 0) = (2, -2, 0, 0, 0).
    let warmer = [11.0, 12.0, 16.0, 20.0, 19.0];
    assert_eq!(reactions(&elimination, &matrix, &HEAT, &warmer), [-9.0, -2.0, 0.0, 24.0, 0.0]);

    let empty = Elimination::new(0, &[], Vec::new());
    assert!(empty.free().is_empty() && empty.expand(&[], &[]).is_empty());
}

#[test]
fn misuse_panics() {
    assert!(!panics(|| Elimination::new(5, &[4], Vec::new())));
    assert!(panics(|| Elimination::new(5, &[0, 5], Vec::new())), "index equal to the size");
    assert!(panics(|| Elimination::new(0, &[0], Vec::new())));

    // Every index in use also exists in a matrix that is too large, so only an explicit check notices it.
    let elimination = Elimination::new(5, &[3, 0], Vec::new());
    for (size, valid) in [(4, false), (5, true), (6, false)] {
        let matrix = SymmetricMatrix::with_pattern(size, []);
        let vector = [1.0; 5];
        assert_eq!(panics(|| elimination.reduce_matrix(&matrix)), !valid, "matrix, size {size}");
        assert_eq!(
            panics(|| elimination.reduce_load(&matrix, &vector, &vector)),
            !valid,
            "load, size {size}"
        );
        assert_eq!(
            panics(|| reactions(&elimination, &matrix, &vector, &vector)),
            !valid,
            "reactions, size {size}"
        );
    }
}

/// Patterns of vector problems share the structure of a block of rows, which the reduced matrix must not rely on.
#[test]
fn single_components_of_a_block_can_be_prescribed() {
    let groups = [[0, 1, 2], [1, 2, 4], [2, 3, 4]];
    let mut full = SymmetricMatrix::with_block_pattern(5, 3, groups.iter().map(|group| group.as_slice()));
    let unknowns = groups.map(|group| std::array::from_fn::<_, 9, _>(|i| 3 * group[i / 3] + i % 3));
    let value = |i: usize, j: usize| integer(100 * i.min(j) + i.max(j), 9);
    full.add(&unknowns, |k| Ok::<_, ()>(unknowns[k].map(|i| unknowns[k].map(|j| value(i, j)))))
        .expect("no local matrix fails");

    // One, two and three components of a node.
    let elimination = Elimination::new(15, &[1, 3, 5, 6, 7, 8], Vec::new());
    let reduced = elimination.reduce_matrix(&full);
    let free = elimination.free();
    assert_eq!(free, [0, 2, 4, 9, 10, 11, 12, 13, 14]);
    let mut kept = Vec::new();
    for (row, &i) in free.iter().enumerate() {
        for (column, &j) in free.iter().enumerate().skip(row) {
            let shared = groups.iter().filter(|g| g.contains(&(i / 3)) && g.contains(&(j / 3))).count();
            if shared > 0 {
                kept.push((row, column, shared as f64 * value(i, j)));
            }
        }
    }
    assert!(reduced == matrix(free.len(), &kept));
}

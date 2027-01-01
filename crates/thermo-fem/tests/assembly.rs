//! Sparse assembly against dense sums. Integer data make every sum and product exact, so they are compared
//! without a tolerance; only the determinism test uses data that round.

use std::collections::{BTreeSet, HashMap};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Duration;

use thermo_fem::assembly::SymmetricMatrix;
use thermo_fem::constraint::Elimination;

/// Reproducible pseudo-random bits from a key (SplitMix64).
fn bits(key: usize) -> u64 {
    let mut z = (key as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Groups of different indices in no particular order. Squaring the random number crowds them towards low
/// indices, so some rows are long and others belong to no group.
fn irregular<const N: usize>(size: usize, count: usize) -> Vec<[usize; N]> {
    let mut key = 0;
    let mut index = || {
        key += 1;
        let u = (bits(key) >> 11) as f64 / (1_u64 << 53) as f64;
        (u * u * size as f64) as usize
    };
    let mut group = || {
        let mut group = [usize::MAX; N];
        for k in 0..N {
            group[k] = std::iter::repeat_with(&mut index).find(|i| !group.contains(i)).expect("endless");
        }
        group
    };
    (0..count).map(|_| group()).collect()
}

/// Symmetric local matrix whose entries are `value(random bits)`, different for each `seed` and position.
fn symmetric<const N: usize>(seed: usize, position: usize, value: impl Fn(u64) -> f64) -> [[f64; N]; N] {
    std::array::from_fn(|a| {
        std::array::from_fn(|b| value(bits(((seed * 100_000 + position) * N + a.min(b)) * N + a.max(b))))
    })
}

/// Integer from -1000 to 1000.
fn integer(bits: u64) -> f64 {
    (bits % 2001) as f64 - 1000.0
}

/// Magnitudes over eight decades, so that sums depend on the order of addition.
fn rounding(bits: u64) -> f64 {
    integer(bits) / 7.0 * 10_f64.powi((bits >> 32) as i32 % 9 - 4)
}

/// Adds the local matrices one after another to a dense matrix stored by rows.
fn add_dense<'a, const N: usize>(
    dense: &mut [f64],
    size: usize,
    groups: impl Iterator<Item = (usize, &'a [usize; N])>,
    local: impl Fn(usize) -> [[f64; N]; N],
) {
    for (position, group) in groups {
        let matrix = local(position);
        for (a, &i) in group.iter().enumerate() {
            for (b, &j) in group.iter().enumerate() {
                dense[i * size + j] += matrix[a][b];
            }
        }
    }
}

fn to_dense(matrix: &SymmetricMatrix) -> Vec<f64> {
    let size = matrix.size();
    let mut dense = vec![0.0; size * size];
    for (i, row) in matrix.row_starts().windows(2).enumerate() {
        for k in row[0]..row[1] {
            dense[i * size + matrix.columns()[k]] = matrix.values()[k];
        }
    }
    dense
}

fn slices<const N: usize>(groups: &[[usize; N]]) -> impl Iterator<Item = &[usize]> {
    groups.iter().map(|group| group.as_slice())
}

/// `add` with local matrices that cannot fail.
fn add<const N: usize>(
    matrix: &mut SymmetricMatrix,
    groups: &[[usize; N]],
    local: impl Fn(usize) -> [[f64; N]; N] + Sync,
) {
    matrix.add(groups, |position| Ok::<_, ()>(local(position))).expect("no local matrix fails");
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("thread pool")
}

fn panics(run: impl FnOnce()) -> bool {
    catch_unwind(AssertUnwindSafe(run)).is_err()
}

#[test]
fn pattern_of_a_few_groups() {
    // Unsorted, overlapping and repeated groups of different lengths; 2 and 4 are in none.
    let groups: [&[usize]; 4] = [&[3, 0], &[1, 3, 0], &[3, 0], &[0, 3]];
    let matrix = SymmetricMatrix::with_pattern(5, groups);
    assert_eq!(matrix.size(), 5);
    assert_eq!(matrix.row_starts(), [0, 3, 6, 7, 10, 11]);
    assert_eq!(matrix.columns(), [0, 1, 3, 0, 1, 3, 2, 0, 1, 3, 4]);
    assert_eq!(matrix.values(), [0.0; 11]);
}

#[test]
fn pattern_of_irregular_groups() {
    let size = 300;
    let (volume, other) = (irregular::<10>(size, 60), irregular::<4>(size, 90));
    let mut pairs: BTreeSet<_> = (0..size).map(|i| (i, i)).collect();
    for group in slices(&volume).chain(slices(&other)) {
        pairs.extend(group.iter().flat_map(|&i| group.iter().map(move |&j| (i, j))));
    }
    // The set is ordered by row, then column.
    let columns: Vec<_> = pairs.iter().map(|&(_, j)| j).collect();
    let row_starts: Vec<_> = (0..=size).map(|row| pairs.range(..(row, 0)).count()).collect();
    assert!(row_starts.windows(2).any(|row| row[1] - row[0] == 1), "an index in no group");

    let matrix = SymmetricMatrix::with_pattern(size, slices(&volume).chain(slices(&other)));
    assert_eq!(matrix.row_starts(), row_starts);
    assert_eq!(matrix.columns(), columns);
}

/// Three unknowns per entity are connected like the entities themselves. Keeping only some unknowns keeps their mutual entries. Both for more rows than one thread handles at once.
#[test]
fn blocks_and_parts_of_a_large_matrix() {
    let size = 300;
    let groups = irregular::<4>(size, 200);
    let unknowns: Vec<[usize; 12]> =
        groups.iter().map(|group| std::array::from_fn(|a| 3 * group[a / 3] + a % 3)).collect();
    let mut matrix = SymmetricMatrix::with_block_pattern(size, 3, slices(&groups));
    // All three unknowns of an entity in no group are connected too.
    let mut pairs: BTreeSet<_> = (0..9 * size).map(|k| (k / 3, k / 9 * 3 + k % 3)).collect();
    for group in &unknowns {
        pairs.extend(group.iter().flat_map(|&i| group.iter().map(move |&j| (i, j))));
    }
    let size = 3 * size;
    let row_starts: Vec<_> = (0..=size).map(|row| pairs.range(..(row, 0)).count()).collect();
    assert_eq!(matrix.row_starts(), row_starts);
    assert_eq!(matrix.columns(), pairs.iter().map(|&(_, j)| j).collect::<Vec<_>>());

    let local = |position| symmetric::<12>(1, position, integer);
    add(&mut matrix, &unknowns, local);
    let mut dense = vec![0.0; size * size];
    add_dense(&mut dense, size, unknowns.iter().enumerate(), local);
    assert_eq!(to_dense(&matrix), dense);

    let prescribed: Vec<_> = (0..size).filter(|&i| bits(i) % 3 == 0).collect();
    let elimination = Elimination::new(size, &prescribed);
    let free = elimination.free();
    let expected: Vec<_> = free.iter().flat_map(|i| free.iter().map(move |j| (i, j))).collect();
    let expected: Vec<_> = expected.iter().map(|(i, j)| dense[*i * size + *j]).collect();
    let reduced = elimination.reduce_matrix(&matrix);
    assert_eq!(to_dense(&reduced), expected);
    let is_kept = |&(i, j): &(usize, usize)| bits(i) % 3 > 0 && bits(j) % 3 > 0;
    assert_eq!(reduced.columns().len(), pairs.iter().filter(|pair| is_kept(pair)).count());
}

/// Two regions with their own coefficients and a surface term on `S` of the `N` nodes of some elements, as in
/// conduction with convection. The pattern comes from the elements alone.
fn regions_and_surface<const N: usize, const S: usize>() {
    let size = 90;
    let elements = irregular::<N>(size, 70);
    let region = |second: bool| -> Vec<_> {
        elements.iter().enumerate().filter(|(e, _)| (e % 3 == 1) == second).map(|(_, group)| *group).collect()
    };
    let (first, second) = (region(false), region(true));
    let faces: Vec<[usize; S]> =
        elements.iter().step_by(4).map(|group| std::array::from_fn(|k| group[N - 1 - k])).collect();

    let mut matrix = SymmetricMatrix::with_pattern(size, slices(&elements));
    let mut dense = vec![0.0; size * size];
    for (seed, groups) in [&first, &second].into_iter().enumerate() {
        let local = |position| symmetric::<N>(seed, position, integer);
        add(&mut matrix, groups, local);
        add_dense(&mut dense, size, groups.iter().enumerate(), local);
    }
    let local = |position| symmetric::<S>(2, position, integer);
    add(&mut matrix, &faces, local);
    add_dense(&mut dense, size, faces.iter().enumerate(), local);
    add(&mut matrix, &[], local);
    assert!(to_dense(&matrix) == dense, "values differ from the dense sum for N = {N}");

    let x: Vec<_> = (0..size).map(|i| integer(bits(i))).collect();
    let product: Vec<f64> =
        dense.chunks(size).map(|row| row.iter().zip(&x).map(|(a, x)| a * x).sum()).collect();
    assert_eq!(matrix.multiply(&x), product);
}

#[test]
fn linear_elements_match_a_dense_sum() {
    regions_and_surface::<4, 3>();
}

#[test]
fn quadratic_elements_match_a_dense_sum() {
    regions_and_surface::<10, 6>();
}

/// Three points in a row joined by unit springs, the outer two also tied to the ground, and a free index:
/// K = [2 -1 0; -1 2 -1; 0 -1 2], and K (1, 2, 4) = (0, -1, 6).
#[test]
fn product_of_a_spring_chain() {
    let springs = [[0, 1], [2, 1]];
    let mut matrix = SymmetricMatrix::with_pattern(4, slices(&springs));
    add(&mut matrix, &springs, |_| [[1.0, -1.0], [-1.0, 1.0]]);
    add(&mut matrix, &[[0], [2]], |_| [[1.0]]);
    assert_eq!(matrix.multiply(&[1.0, 2.0, 4.0, 8.0]), [0.0, -1.0, 6.0, 0.0]);
}

#[test]
fn values_do_not_depend_on_the_thread_count() {
    let size = 400;
    let groups = irregular::<10>(size, 3000);
    let faces: Vec<[usize; 6]> =
        groups.iter().step_by(3).map(|group| std::array::from_fn(|k| group[k])).collect();
    let local = |position| symmetric::<10>(0, position, rounding);
    let bitwise = |values: &[f64]| -> Vec<u64> { values.iter().map(|v| v.to_bits()).collect() };

    // The documented order: one group after another.
    let mut expected = vec![0.0; size * size];
    add_dense(&mut expected, size, groups.iter().enumerate(), local);

    // The data must expose another order, and partial sums made by each thread for its share of the groups.
    let assert_differs = |other: &[f64], name: &str| {
        let count = expected.iter().zip(other).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert!(count > 1000, "{name}: only {count} entries differ");
    };
    let mut reversed = vec![0.0; size * size];
    add_dense(&mut reversed, size, groups.iter().enumerate().rev(), local);
    assert_differs(&reversed, "reversed order");
    for threads in [2, 3, 8, 12] {
        let mut sum = vec![0.0; size * size];
        let share = groups.len().div_ceil(threads);
        for start in (0..groups.len()).step_by(share) {
            let mut partial = vec![0.0; size * size];
            add_dense(&mut partial, size, groups.iter().enumerate().skip(start).take(share), local);
            sum.iter_mut().zip(&partial).for_each(|(sum, partial)| *sum += partial);
        }
        assert_differs(&sum, "partial sums");
    }

    let empty = SymmetricMatrix::with_pattern(size, slices(&groups));
    let mut with_faces: Option<Vec<u64>> = None;
    for threads in [1, 2, 3, 8, 12] {
        let pool = pool(threads);
        // Repeated, because a race need not show the first time.
        for _ in 0..4 {
            let mut matrix = empty.clone();
            pool.install(|| {
                add(&mut matrix, &groups, |position| {
                    assert_eq!(rayon::current_num_threads(), threads, "work left the installed pool");
                    // Uneven work changes which thread gets which group.
                    if position % 700 == 0 {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    local(position)
                });
            });
            assert!(bitwise(&to_dense(&matrix)) == bitwise(&expected), "{threads} threads");

            pool.install(|| add(&mut matrix, &faces, |position| symmetric(1, position, rounding)));
            let values = bitwise(matrix.values());
            assert!(*with_faces.get_or_insert_with(|| values.clone()) == values, "{threads} threads, faces");
        }
    }
}

/// Work is split by groups and by rows once there are many of them; the other tests are too small for that.
#[test]
fn large_matrices_match_a_serial_sum() {
    let size = 70_000;
    let groups = irregular::<10>(size, 10_000);
    let local = |position| symmetric::<10>(0, position, rounding);
    let sum = |positions: &mut dyn Iterator<Item = usize>| {
        let mut sum: HashMap<(usize, usize), f64> = (0..size).map(|i| ((i, i), 0.0)).collect();
        for position in positions {
            for (&i, row) in groups[position].iter().zip(local(position)) {
                for (&j, value) in groups[position].iter().zip(row) {
                    *sum.entry((i, j)).or_default() += value;
                }
            }
        }
        sum
    };
    let expected = sum(&mut (0..groups.len()));
    let reversed = sum(&mut (0..groups.len()).rev());
    let differing = expected.iter().filter(|(key, value)| reversed[key].to_bits() != value.to_bits()).count();
    assert!(differing > 1000, "only {differing} entries depend on the order");

    let empty = SymmetricMatrix::with_pattern(size, slices(&groups));
    for threads in [1, 8] {
        let mut matrix = empty.clone();
        pool(threads).install(|| add(&mut matrix, &groups, local));
        assert_eq!(matrix.values().len(), expected.len());
        for (i, row) in matrix.row_starts().windows(2).enumerate() {
            for k in row[0]..row[1] {
                let (j, value) = (matrix.columns()[k], matrix.values()[k]);
                assert_eq!(value.to_bits(), expected[&(i, j)].to_bits(), "({i}, {j}), {threads} threads");
            }
        }
    }
}

#[test]
fn the_first_failing_group_is_reported() {
    /// Deliberately not `Clone`.
    #[derive(Debug, PartialEq)]
    struct Failed(usize);

    let groups = irregular::<4>(200, 10_000);
    let mut matrix = SymmetricMatrix::with_pattern(200, slices(&groups));
    for threads in [1, 2, 3, 8, 12] {
        let pool = pool(threads);
        for failing in [&[0][..], &[9999], &[611, 612, 1200, 1999], &[5, 9000], &[5000, 5001]] {
            let result = pool.install(|| {
                matrix.add(&groups, |position| {
                    if !failing.contains(&position) {
                        return Ok([[0.0; 4]; 4]);
                    }
                    // The first group fails last in time.
                    if position == failing[0] {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(Failed(position))
                })
            });
            assert_eq!(result, Err(Failed(failing[0])), "{threads} threads");
        }
    }
}

/// A direct solver may read one triangle and a residual both, so they must agree even if the local matrix is
/// symmetric only up to round-off.
#[test]
fn the_upper_triangle_of_local_matrices_counts() {
    let mut matrix = SymmetricMatrix::with_pattern(2, [&[0, 1][..]]);
    add(&mut matrix, &[[1, 0]], |_| [[1.0, 5.0], [f64::NAN, 2.0]]);
    assert_eq!(to_dense(&matrix), [2.0, 5.0, 5.0, 1.0]);
}

#[test]
fn misuse_panics() {
    let pattern = |last: usize| SymmetricMatrix::with_pattern(5, [&[0, 1, 2][..], &[2, last]]);
    assert!(!panics(|| drop(pattern(3))));
    assert!(panics(|| drop(pattern(5))), "index equal to the size");

    // Part of a group is part of the pattern; 0 and 3 are each in a group, but never together.
    let add_pair = |pair: [usize; 2]| {
        let mut matrix = pattern(3);
        panics(|| add(&mut matrix, &[pair], |_| [[1.0; 2]; 2]))
    };
    assert!(!add_pair([2, 0]));
    for pair in [[0, 3], [3, 0], [4, 0], [2, 5]] {
        assert!(add_pair(pair), "{pair:?} is not in the pattern");
    }
    let mut matrix = pattern(3);
    assert!(panics(|| add(&mut matrix, &[[5]], |_| [[1.0]])), "a single index equal to the size");

    for (length, valid) in [(4, false), (5, true), (6, false)] {
        let matrix = pattern(3);
        assert_eq!(panics(|| drop(matrix.multiply(&vec![1.0; length]))), !valid, "length {length}");
    }
}

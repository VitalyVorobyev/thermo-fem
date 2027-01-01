//! Conductivity and expansion tensors against values computed in exact rational arithmetic.

use thermo_fem::material::{Conductivity, Expansion, MaterialError, Orientation};

type Matrix = [[f64; 3]; 3];

/// Conductivities along the material axes, W/(m K). All different, so that a permutation of the axes shows.
const VALUES: [f64; 3] = [10.0, 2.0, 5.0];

/// Round-off of a few products, relative to the largest conductivity: nothing is solved.
const TOLERANCE: f64 = 1e-12 * VALUES[0];

/// Rotation by 150.07 degrees about (2, 3, 1), from the quaternion (1; 2, 3, 1) of squared norm 15. The entries
/// are integers divided by 15. No column is a global axis, and the matrix is not symmetric.
fn rotation() -> Matrix {
    [[-5.0, 10.0, 10.0], [14.0, 5.0, 2.0], [-2.0, 10.0, -11.0]].map(|row| row.map(|v| v / 15.0))
}

/// `R diag(VALUES) Rᵀ`, an integer matrix divided by 225. The trace is 3825 / 225 = 17 = 10 + 2 + 5.
/// `Rᵀ diag(VALUES) R` would start with 662, -460, -334 instead.
fn rotated() -> Matrix {
    [[950.0, -500.0, -250.0], [-500.0, 2030.0, -290.0], [-250.0, -290.0, 845.0]]
        .map(|row| row.map(|v| v / 225.0))
}

fn assert_close(actual: Matrix, expected: Matrix) {
    for (i, j) in (0..9).map(|k| (k / 3, k % 3)) {
        let error = (actual[i][j] - expected[i][j]).abs();
        assert!(error <= TOLERANCE, "entry {i}, {j}: {} instead of {}", actual[i][j], expected[i][j]);
    }
}

fn diagonal([a, b, c]: [f64; 3]) -> Matrix {
    [[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]]
}

#[test]
fn conductivity_in_the_global_axes() {
    let isotropic = Conductivity::isotropic(167.0).expect("valid");
    assert_eq!(isotropic.tensor(300.0).expect("constant"), diagonal([167.0; 3]));
    let orthotropic = Conductivity::orthotropic(VALUES, &Orientation::GLOBAL).expect("valid");
    assert_close(orthotropic.tensor(300.0).expect("constant"), diagonal(VALUES));
}

#[test]
fn conductivity_in_rotated_axes() {
    let r = rotation();
    let orientation = Orientation::from_matrix(r).expect("a rotation");
    assert_close(orientation.matrix(), r);
    let k = Conductivity::orthotropic(VALUES, &orientation).expect("valid").tensor(300.0).expect("constant");
    assert_close(k, rotated());
    let transposed: Matrix = std::array::from_fn(|i| std::array::from_fn(|j| k[j][i]));
    assert_eq!(k, transposed, "symmetric without round-off");

    // A gradient along a material axis gives a flux along that axis only: k r = value r.
    for (axis, value) in VALUES.into_iter().enumerate() {
        for i in 0..3 {
            let flux: f64 = (0..3).map(|j| k[i][j] * r[j][axis]).sum();
            assert!((flux - value * r[i][axis]).abs() <= TOLERANCE, "axis {axis}, component {i}");
        }
    }

    // Equal conductivities make the orientation irrelevant.
    let equal = Conductivity::orthotropic([7.0; 3], &orientation).expect("valid");
    assert_close(equal.tensor(300.0).expect("constant"), diagonal([7.0; 3]));
}

#[test]
fn unusable_conductivities_are_rejected() {
    let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
    let rejects = |result: Result<Conductivity, MaterialError>, bad: f64| match result {
        Err(MaterialError::NotPositive { value, .. }) => assert!(same(value, bad), "{value} for {bad}"),
        other => panic!("{other:?} for {bad}"),
    };
    let orientation = Orientation::from_matrix(rotation()).expect("a rotation");
    assert!(Conductivity::isotropic(VALUES[0]).is_ok());
    assert!(Conductivity::orthotropic(VALUES, &orientation).is_ok());

    for bad in [0.0, -0.0, -3.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        rejects(Conductivity::isotropic(bad), bad);
        for position in 0..3 {
            let mut values = VALUES;
            values[position] = bad;
            rejects(Conductivity::orthotropic(values, &orientation), bad);
        }
    }
}

/// Coefficients of 10, -2 and 0 in 1e-6/K along the material axes: fibre composites can shrink along an axis when heated, and some glasses hardly expand. In
/// global axes, 225 times the tensor is an integer matrix with the trace 1800 = 225 (10 - 2 + 0).
#[test]
fn expansion_may_be_zero_or_negative() {
    const VALUES: [f64; 3] = [10e-6, -2e-6, 0.0];
    let assert_expansion = |found: Expansion, expected: Matrix| {
        for (i, j) in (0..9).map(|k| (k / 3, k % 3)) {
            let (found, expected) = (found.tensor()[i][j], expected[i][j]);
            assert!(
                (found - expected).abs() <= 1e-12 * 10e-6,
                "entry {i}, {j}: {found} instead of {expected}"
            );
        }
    };
    for value in [23e-6, 0.0, -1.5e-6] {
        let isotropic = Expansion::isotropic(value).expect("finite");
        assert_eq!(isotropic.tensor(), diagonal([value; 3]));
    }
    let global = Expansion::orthotropic(VALUES, &Orientation::GLOBAL).expect("finite");
    assert_expansion(global, diagonal(VALUES));
    let orientation = Orientation::from_matrix(rotation()).expect("a rotation");
    let turned = Expansion::orthotropic(VALUES, &orientation).expect("finite");
    let expected = [[50.0, -800.0, -100.0], [-800.0, 1910.0, -380.0], [-100.0, -380.0, -160.0]];
    assert_expansion(turned, expected.map(|row| row.map(|v| 1e-6 * v / 225.0)));
}

#[test]
fn expansion_must_be_finite() {
    let orientation = Orientation::from_matrix(rotation()).expect("a rotation");
    let rejects = |result: Result<Expansion, MaterialError>, bad: f64| match result {
        Err(MaterialError::NotFinite { value, .. }) => assert_eq!(value.to_bits(), bad.to_bits()),
        other => panic!("{other:?} for {bad}"),
    };
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        rejects(Expansion::isotropic(bad), bad);
        for position in 0..3 {
            let mut values = [10e-6, -2e-6, 0.0];
            values[position] = bad;
            rejects(Expansion::orthotropic(values, &orientation), bad);
        }
    }
}

#[test]
fn only_rotations_are_accepted() {
    let r = rotation();
    let rounded = |scale: f64| r.map(|row| row.map(|v| (v * scale).round() / scale));
    assert_ne!(rounded(1e12), r);
    for valid in [diagonal([1.0; 3]), r, rounded(1e12), rounded(1e6)] {
        assert!(Orientation::from_matrix(valid).is_ok(), "{valid:?}");
    }

    let changed = |change: &dyn Fn(&mut Matrix)| {
        let mut matrix = r;
        change(&mut matrix);
        matrix
    };
    // Errors of 1e-3 would change a conductivity by more than the 1e-4 to which results are verified.
    let mut invalid = vec![
        ("zero", [[0.0; 3]; 3]),
        ("scaled", r.map(|row| row.map(|v| 1.001 * v))),
        ("one long axis", changed(&|m| m.iter_mut().for_each(|row| row[1] *= 1.001))),
        ("volume preserved, axes stretched", diagonal([2.0, 0.5, 1.0])),
        ("unit axes, not perpendicular", [[1.0, 0.6, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 1.0]]),
        ("sheared", changed(&|m| m.iter_mut().for_each(|row| row[2] += 1e-3 * row[0]))),
        ("slightly sheared", changed(&|m| m.iter_mut().for_each(|row| row[2] += 3e-5 * row[0]))),
        // The third axis is the cross product of the others, so only one condition is violated.
        ("first and third axis long", diagonal([2.0, 1.0, 2.0])),
        ("second and third axis long", diagonal([1.0, 2.0, 2.0])),
        ("only the first two axes oblique", [[1.0, 0.6, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.8]]),
        ("reflected", r.map(|row| row.map(|v| -v))),
        ("axes exchanged", changed(&|m| m.iter_mut().for_each(|row| row.swap(0, 1)))),
    ];
    for (i, j) in (0..9).map(|k| (k / 3, k % 3)) {
        invalid.push(("NaN", changed(&|m| m[i][j] = f64::NAN)));
        invalid.push(("infinite", changed(&|m| m[i][j] = f64::INFINITY)));
    }
    for (name, matrix) in invalid {
        assert_eq!(Orientation::from_matrix(matrix), Err(MaterialError::NotARotation), "{name}: {matrix:?}");
    }
}

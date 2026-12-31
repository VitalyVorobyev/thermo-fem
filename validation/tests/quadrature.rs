//! The high-degree rule and the error norm that measure convergence.

use thermo_fem::mesh::Mesh;
use validation::meshes::{Degree, block};
use validation::quadrature::{l2_error, tetrahedron};

/// `∫ x^a y^b z^c dV = a! b! c! / (a + b + c + 3)!` on the reference tetrahedron.
#[test]
fn rule_integrates_monomials_up_to_its_degree() {
    let factorial = |n: usize| (1..=n).map(|i| i as f64).product::<f64>();
    let error = |degree: usize, [a, b, c]: [usize; 3]| {
        let exact = factorial(a) * factorial(b) * factorial(c) / factorial(a + b + c + 3);
        let sum: f64 = tetrahedron(degree)
            .iter()
            .map(|p| p.weight * p.xi[0].powi(a as i32) * p.xi[1].powi(b as i32) * p.xi[2].powi(c as i32))
            .sum();
        (sum / exact - 1.0).abs()
    };
    for degree in 1..=9 {
        for point in tetrahedron(degree) {
            let [x, y, z] = point.xi;
            assert!(point.weight > 0.0 && x > 0.0 && y > 0.0 && z > 0.0 && x + y + z < 1.0);
        }
        for total in 0..=degree {
            for a in 0..=total {
                for b in 0..=total - a {
                    let powers = [a, b, total - a - b];
                    let error = error(degree, powers);
                    // Points and weights come from a recurrence, which costs a few digits more than a table.
                    assert!(error <= 1e-13, "degree {degree}, powers {powers:?}: {error:e}");
                }
            }
        }
        // The rule is at best exact for one degree more, so the comparison above can fail.
        assert!(error(degree, [degree + 3, 0, 0]) > 1e-9, "degree {degree}");
    }
}

/// Nodal values of `x` against the field `x + 3 y² z` leave the error `3 y² z`, with
/// `∫ 9 y⁴ z² dV = 9 a b⁵/5 c³/3` on a block `a b c`. The integrand has the degree 6 of a squared quadratic error.
#[test]
fn error_norm_of_a_known_difference() {
    let [a, b, c] = [2.0, 1.5, 0.5];
    for degree in [Degree::Linear, Degree::Quadratic] {
        let mesh = Mesh::new(block(degree, [a, b, c], [3, 2, 2], 0.15)).expect("valid mesh");
        let values: Vec<_> = mesh.nodes().iter().map(|x| x[0]).collect();
        let error = l2_error(&mesh, &values, |[x, y, z]| x + 3.0 * y * y * z);
        let exact = (9.0 * a * b.powi(5) / 5.0 * c.powi(3) / 3.0_f64).sqrt();
        assert!((error / exact - 1.0).abs() < 1e-12, "{degree:?}: {error} instead of {exact}");
    }
}

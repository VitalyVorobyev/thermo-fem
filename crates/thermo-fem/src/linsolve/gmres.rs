//! Generalized minimal residual method for unsymmetric systems that are close to a symmetric one with a known factorization (book chapter "Linear solvers").

use super::SolveError;

/// Steps before the method gives up. All directions are kept, so that the residual can only decrease.
const MAX_STEPS: usize = 60;

/// Approximate solution, and by how much its residual is smaller than the load, both after the preconditioner.
pub(crate) struct Approximation {
    pub values: Vec<f64>,
    pub reduction: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(crate) fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Solves `M⁻¹ A x = b` until the residual is `tolerance` times `b`, where `b` is the load after the preconditioner `M⁻¹`, and `apply` multiplies by `M⁻¹ A`.
///
/// After [`MAX_STEPS`], or if more steps do not help, the result has a larger [reduction](Approximation::reduction) than wanted. The caller decides whether it is still useful.
pub(crate) fn gmres(
    apply: impl Fn(&[f64]) -> Result<Vec<f64>, SolveError>,
    b: &[f64],
    tolerance: f64,
) -> Result<Approximation, SolveError> {
    let size = norm(b);
    if size == 0.0 {
        return Ok(Approximation { values: vec![0.0; b.len()], reduction: 0.0 });
    }
    if !size.is_finite() {
        return Err(SolveError::NotFinite("the load"));
    }
    let mut basis = vec![b.iter().map(|b| b / size).collect::<Vec<f64>>()];
    // Columns of the triangular matrix that rotations make of the projected one, and the projected load after the same rotations.
    let mut columns: Vec<Vec<f64>> = Vec::new();
    let mut rotations: Vec<[f64; 2]> = Vec::new();
    let mut rest = vec![size];
    for step in 0..MAX_STEPS.min(b.len()) {
        let mut next = apply(&basis[step])?;
        let before = norm(&next);
        let mut column = vec![0.0; step + 1];
        // Twice, because one pass leaves parts along the basis if most of the vector lies in it.
        for _ in 0..2 {
            for (entry, direction) in column.iter_mut().zip(&basis) {
                let along = dot(&next, direction);
                next.iter_mut().zip(direction).for_each(|(next, direction)| *next -= along * direction);
                *entry += along;
            }
        }
        let length = norm(&next);
        if !length.is_finite() {
            return Err(SolveError::NotFinite("the solution"));
        }
        for (i, &[c, s]) in rotations.iter().enumerate() {
            let (a, b) = (column[i], column[i + 1]);
            (column[i], column[i + 1]) = (c * a + s * b, c * b - s * a);
        }
        let diagonal = column[step].hypot(length);
        if diagonal <= f64::EPSILON * before {
            break; // the matrix is singular along this direction
        }
        let [c, s] = [column[step] / diagonal, length / diagonal];
        column[step] = diagonal;
        columns.push(column);
        rotations.push([c, s]);
        let last = rest[step];
        rest[step] = c * last;
        rest.push(-s * last);
        if rest[step + 1].abs() <= tolerance * size || length <= f64::EPSILON * before {
            break;
        }
        next.iter_mut().for_each(|next| *next /= length);
        basis.push(next);
    }
    let steps = columns.len();
    let mut factors = vec![0.0; steps];
    for i in (0..steps).rev() {
        let known: f64 = (i + 1..steps).map(|j| columns[j][i] * factors[j]).sum();
        factors[i] = (rest[i] - known) / columns[i][i];
    }
    let mut values = vec![0.0; b.len()];
    for (factor, direction) in factors.iter().zip(&basis) {
        values.iter_mut().zip(direction).for_each(|(value, direction)| *value += factor * direction);
    }
    Ok(Approximation { values, reduction: rest[steps].abs() / size })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Diagonal 1 with entries beside it that are not symmetric.
    fn multiply(size: usize, x: &[f64]) -> Vec<f64> {
        let at = |i: usize| x.get(i).copied().unwrap_or(0.0);
        (0..size).map(|i| x[i] + 0.4 * at(i + 1) - 0.2 * at(i.wrapping_sub(1))).collect()
    }

    #[test]
    fn unsymmetric_system() {
        let exact: Vec<f64> = (0..200).map(|i| (f64::from(i) * 0.7).sin()).collect();
        let b = multiply(200, &exact);
        let found = gmres(|x| Ok(multiply(200, x)), &b, 1e-13).expect("solved");
        assert!(found.reduction <= 1e-13, "{}", found.reduction);
        let error = found.values.iter().zip(&exact).fold(0.0, |e: f64, (a, b)| e.max((a - b).abs()));
        assert!(error < 1e-12, "{error}");
    }

    /// A rotation by 90° needs both steps: the first does not reduce the residual at all.
    #[test]
    fn rotation() {
        let found = gmres(|x| Ok(vec![-x[1], x[0]]), &[1.0, 2.0], 1e-14).expect("solved");
        assert!((found.values[0] - 2.0).abs() < 1e-15 && (found.values[1] + 1.0).abs() < 1e-15);
    }

    #[test]
    fn singular_matrix_is_reported_by_the_reduction() {
        let found = gmres(|x| Ok(vec![x[0], 0.0]), &[1.0, 1.0], 1e-12).expect("finite");
        assert!(found.reduction > 0.5, "{}", found.reduction);
        assert!(found.values.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn zero_load() {
        assert_eq!(gmres(|x| Ok(x.to_vec()), &[0.0; 3], 1e-12).expect("solved").values, [0.0; 3]);
    }
}

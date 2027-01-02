//! Exchange of radiation between grey faces (book chapter "Radiation between surfaces").

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt;
use faer::{Mat, Par};
use rayon::prelude::*;

use super::ViewFactors;
use crate::linsolve::{SolveError, threads};

/// Share of a face that is not covered by other parts or sees others, below which it is taken as rounding.
const SMALLEST_UNCOVERED: f64 = 1e-9;

/// Balance of the radiation that leaves and reaches every face of an enclosure, ready for any temperatures.
///
/// A face emits `ε E` and reflects the part `1 - ε` of the irradiation `G`, so `J = ε E + (1 - ε) G` leaves it. With `S_ij = A_i F_ij`, it receives `A_i G_i = Σ S_ij J_j + e_i E_s`. Here `A_i` is only the area that is not covered by other parts, because the rest neither emits nor receives.
/// What the view factors `S_ij` lack, `A_i - Σ S_ij`, comes from the surroundings with `E_s` in an open enclosure. In a closed one, it is the error of the view factors and counts as radiation from the
/// face itself, and in both kinds an excess of the factors does. So the matrix stays positive definite, equal temperatures exchange no heat, and the net flows add up to zero whatever this error is.
#[derive(Debug)]
pub(crate) struct Exchange {
    factors: ViewFactors,
    emissivities: Vec<f64>,
    /// `A_i` in m².
    uncovered: Vec<f64>,
    /// `Σ_j S_ij` in m².
    seen: Vec<f64>,
    /// `e_i` in m², zero in a closed enclosure.
    openings: Vec<f64>,
    /// Faces that reflect. Those that are covered and see nothing have no equation.
    reflecting: Vec<usize>,
    /// Cholesky factor of `A - √ρ S √ρ` for these, where `ρ = 1 - ε` and `S` includes the error of a closed enclosure. The unknowns are `√ρ G`.
    factor: Mat<f64>,
}

impl Exchange {
    /// `emissivities` are those of the faces, above 0 and up to 1.
    pub(crate) fn new(
        factors: ViewFactors,
        emissivities: Vec<f64>,
        is_open: bool,
    ) -> Result<Self, SolveError> {
        let seen = factors.multiply(&vec![1.0; factors.face_count()]);
        let uncovered: Vec<_> =
            factors.areas.iter().zip(&factors.covered).map(|(area, covered)| area - covered).collect();
        let missing = |face: usize| uncovered[face] - seen[face];
        let openings =
            (0..seen.len()).map(|face| if is_open { missing(face).max(0.0) } else { 0.0 }).collect();
        let reflects = |&face: &usize| {
            let others = seen[face] - factors.exchange_area(face, face);
            emissivities[face] < 1.0
                && f64::max(uncovered[face], others) > SMALLEST_UNCOVERED * factors.areas[face]
        };
        let reflecting = (0..emissivities.len()).filter(reflects).collect();
        let factor = Mat::new();
        let mut exchange = Self { factors, emissivities, uncovered, seen, openings, reflecting, factor };
        exchange.factorize()?;
        Ok(exchange)
    }

    fn factorize(&mut self) -> Result<(), SolveError> {
        let size = self.reflecting.len();
        let entry = |row: usize, column: usize| {
            // Only the lower triangle is read.
            if row < column {
                return 0.0;
            }
            let [i, j] = [row, column].map(|index| self.reflecting[index]);
            let reflected = self.reflected(i) * self.reflected(j) * self.factors.exchange_area(i, j);
            if i == j {
                self.uncovered[i] - reflected - (1.0 - self.emissivities[i]) * self.returned(i)
            } else {
                -reflected
            }
        };
        let mut matrix = Mat::from_fn(size, size, entry);
        let par = threads();
        let mut memory =
            MemBuffer::new(llt::factor::cholesky_in_place_scratch::<f64>(size, par, Default::default()));
        let stack = MemStack::new(&mut memory);
        llt::factor::cholesky_in_place(matrix.as_mut(), Default::default(), par, stack, Default::default())
            .map_err(|_| SolveError::IllConditioned)?;
        self.factor = matrix;
        Ok(())
    }

    /// `√(1 - ε)` of a face.
    fn reflected(&self, face: usize) -> f64 {
        (1.0 - self.emissivities[face]).sqrt()
    }

    /// Net heat flows in W that leave the faces. `emitted` is `E = σ T⁴` in W/m² as the mean of every face, and `surroundings` the same for what it sees through the opening.
    ///
    /// All may be relative to the same value. The result is linear in them, so it also holds for small changes.
    pub(crate) fn net(&self, emitted: &[f64], surroundings: &[f64]) -> Vec<f64> {
        let mut leaving: Vec<f64> = emitted
            .iter()
            .zip(&self.emissivities)
            .map(|(emitted, emissivity)| emitted * emissivity)
            .collect();
        let received = self.received(&leaving, surroundings);
        let mut unknowns = Mat::from_fn(self.reflecting.len(), 1, |index, _| {
            let face = self.reflecting[index];
            self.reflected(face) * received[face]
        });
        // Splitting a single right-hand side among threads takes longer.
        let stack = &mut [];
        llt::solve::solve_in_place(self.factor.as_ref(), unknowns.as_mut(), Par::Seq, MemStack::new(stack));
        for (index, &face) in self.reflecting.iter().enumerate() {
            leaving[face] += self.reflected(face) * unknowns[(index, 0)];
        }
        // As differences between what the faces send to each other, the flows add up to zero even if `leaving` is not exact.
        let received = self.factors.multiply(&leaving);
        (0..leaving.len())
            .map(|face| {
                self.seen[face] * leaving[face] - received[face]
                    + self.openings[face] * (leaving[face] - surroundings[face])
            })
            .collect()
    }

    /// `A G` in W of every face.
    fn received(&self, leaving: &[f64], surroundings: &[f64]) -> Vec<f64> {
        let mut received = self.factors.multiply(leaving);
        for (face, received) in received.iter_mut().enumerate() {
            *received += self.returned(face) * leaving[face] + self.openings[face] * surroundings[face];
        }
        received
    }

    pub(crate) fn factors(&self) -> &ViewFactors {
        &self.factors
    }

    /// Part of the uncovered area in m² whose radiation counts as returning to the face itself.
    fn returned(&self, face: usize) -> f64 {
        self.uncovered[face] - self.seen[face] - self.openings[face]
    }

    /// Uncovered part of a face that sees no other one, as share of its whole area, because the error of the covered area follows that.
    pub(crate) fn missing(&self, face: usize) -> f64 {
        (self.uncovered[face] - self.seen[face]) / self.factors.areas[face]
    }
}

impl ViewFactors {
    /// `Σ_j A_i F_ij x_j` for every face `i`.
    fn multiply(&self, x: &[f64]) -> Vec<f64> {
        // Blocks of rows with about the same number of entries. Their sums are added in order, so the result does not depend on the threads.
        const BLOCKS: usize = 64;
        let size = self.face_count();
        let bound = |block: usize| (size as f64 * (block as f64 / BLOCKS as f64).sqrt()) as usize;
        let parts: Vec<(usize, Vec<f64>)> = (0..BLOCKS)
            .into_par_iter()
            .map(|block| {
                let end = if block + 1 == BLOCKS { size } else { bound(block + 1) };
                let mut sum = vec![0.0; end];
                for row in bound(block)..end {
                    let first = row * (row + 1) / 2;
                    let values = &self.exchange[first..first + row];
                    let (before, own) = sum.split_at_mut(row);
                    let mut total = self.exchange[first + row] * x[row];
                    for ((value, sum), other) in values.iter().zip(before).zip(x) {
                        total += value * other;
                        *sum += value * x[row];
                    }
                    own[0] += total;
                }
                (end, sum)
            })
            .collect();
        let mut product = vec![0.0; size];
        for (end, part) in parts {
            product[..end].iter_mut().zip(part).for_each(|(product, part)| *product += part);
        }
        product
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A face that is covered, but sees another one because of errors of both values. Equal temperatures exchange nothing, and so the flows do not depend on the value that counts as zero.
    #[test]
    fn covered_face_with_a_view() {
        // `S` of three faces of 1 m²: the first one sees the others.
        let factors = ViewFactors {
            surfaces: [("faces".into(), 0..3)].into(),
            areas: vec![1.0; 3],
            exchange: vec![0.0, 0.9, 0.0, 0.01, 0.0, 0.0],
            covered: vec![0.0, 0.0, 1.0],
            uncertainty: 0.0,
        };
        for is_open in [false, true] {
            let exchange = Exchange::new(factors.clone(), vec![0.1; 3], is_open).expect("solvable");
            let net = exchange.net(&[500.0; 3], &[500.0; 3]);
            assert!(net.iter().all(|net| net.abs() < 1e-10), "{net:?}");
            let [from, above] = [0.0, 500.0]
                .map(|zero| exchange.net(&[600.0 - zero, 500.0 - zero, 500.0 - zero], &[500.0 - zero; 3]));
            assert!(from.iter().zip(&above).all(|(a, b)| (a - b).abs() < 1e-10), "{from:?} {above:?}");
            assert!(net[2].abs() < 1e-10, "{net:?}");
        }
    }

    /// Polished faces deep in an open enclosure, whose view factors add up to 1.01. The excess is an error, not radiation from the surroundings, and does not make the equations unsolvable.
    #[test]
    fn excess_of_view_factors() {
        // `S` of two facing faces of 1 m², one entry per pair.
        let factors = ViewFactors {
            surfaces: [("faces".into(), 0..2)].into(),
            areas: vec![1.0; 2],
            exchange: vec![0.0, 1.01, 0.0],
            covered: vec![0.0; 2],
            uncertainty: 0.0,
        };
        let exchange = Exchange::new(factors, vec![0.005; 2], true).expect("solvable");
        // Nothing but the other face is seen: `Q = (E₁ - E₂) / (2/ε - 1)`, apart from the excess.
        let net = exchange.net(&[500.0, 500.0], &[100.0; 2]);
        assert!(net.iter().all(|net| net.abs() < 1e-10), "{net:?}");
        let net = exchange.net(&[600.0, 500.0], &[100.0; 2]);
        let expected = 100.0 / (2.0 / 0.005 - 1.0);
        assert!((net[0] / expected - 1.0).abs() < 1e-3 && (net[0] + net[1]).abs() < 1e-12, "{net:?}");
    }
}

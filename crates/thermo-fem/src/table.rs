//! Material properties as tables over temperature, linear in between.

use crate::material::MaterialError;

/// Part of an absolute temperature by which a value may lie outside a table. Rounding leaves about 1e-15, for example where a prescribed temperature is the end
/// of the table.
const MARGIN: f64 = 1e-9;

/// Property that is a matrix, constant or linear between given temperatures.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Table<const R: usize, const C: usize> {
    /// Ascending absolute temperatures in K, each with its value. A single one is a constant, and its temperature has no meaning.
    points: Vec<(f64, [[f64; C]; R])>,
}

impl<const R: usize, const C: usize> Table<R, C> {
    /// The same value at all temperatures.
    pub(crate) fn constant(value: [[f64; C]; R]) -> Self {
        Self { points: vec![(0.0, value)] }
    }

    /// Joins constant properties at ascending temperatures.
    pub(crate) fn join(points: impl IntoIterator<Item = (f64, Self)>) -> Result<Self, MaterialError> {
        let mut joined: Vec<(f64, [[f64; C]; R])> = Vec::new();
        for (temperature, property) in points {
            let [(_, value)] = property.points[..] else { return Err(MaterialError::NestedTable) };
            let is_next = joined.last().is_none_or(|&(last, _)| temperature > last);
            if !(temperature > 0.0 && temperature.is_finite() && is_next) {
                return Err(MaterialError::Temperatures);
            }
            joined.push((temperature, value));
        }
        match joined.len() {
            0 | 1 => Err(MaterialError::Temperatures),
            _ => Ok(Self { points: joined }),
        }
    }

    /// The value, if it is the same at all temperatures.
    pub(crate) fn as_constant(&self) -> Option<[[f64; C]; R]> {
        match self.points[..] {
            [(_, value)] => Some(value),
            _ => None,
        }
    }

    /// Lowest and highest temperature, if the property depends on it.
    pub(crate) fn range(&self) -> Option<[f64; 2]> {
        match self.points[..] {
            [(low, _), .., (high, _)] => Some([low, high]),
            _ => None,
        }
    }

    /// Whether the property is known at a temperature.
    pub(crate) fn covers(&self, temperature: f64) -> bool {
        let margin = MARGIN * temperature.abs();
        self.range().is_none_or(|[low, high]| temperature >= low - margin && temperature <= high + margin)
    }

    /// Value and its derivative. Beyond the ends, where an iteration can pass through, the value stays the same. At a given temperature, the derivative is that above it.
    pub(crate) fn at(&self, temperature: f64) -> ([[f64; C]; R], [[f64; C]; R]) {
        let next = self.points.partition_point(|&(given, _)| given <= temperature);
        let zero = [[0.0; C]; R];
        match (next.checked_sub(1).and_then(|i| self.points.get(i)), self.points.get(next)) {
            (Some(&(t0, a)), Some(&(t1, b))) => {
                let slope: [[f64; C]; R] =
                    std::array::from_fn(|i| std::array::from_fn(|j| (b[i][j] - a[i][j]) / (t1 - t0)));
                let part = (temperature - t0) / (t1 - t0);
                // Exact at both ends, and between the values.
                let value =
                    std::array::from_fn(|i| std::array::from_fn(|j| (1.0 - part) * a[i][j] + part * b[i][j]));
                (value, slope)
            }
            (Some(&(_, value)), None) | (None, Some(&(_, value))) => (value, zero),
            (None, None) => (zero, zero),
        }
    }
}

impl Table<3, 3> {
    /// Every value times `(mean / trace)^(1 - part)`, so that the traces are equal for the part 0 and unchanged for 1.
    pub(crate) fn with_variation(&self, part: f64) -> Self {
        let trace = |k: &[[f64; 3]; 3]| k[0][0] + k[1][1] + k[2][2];
        let traces = self.points.iter().map(|(_, k)| trace(k));
        let (low, high) =
            traces.fold((f64::INFINITY, 0.0), |(low, high): (f64, f64), k| (low.min(k), high.max(k)));
        let mean = low.sqrt() * high.sqrt();
        let scaled = |&(temperature, k): &(f64, [[f64; 3]; 3])| {
            let factor = (mean / trace(&k)).powf(1.0 - part);
            (temperature, k.map(|row| row.map(|value| factor * value)))
        };
        // A constant stays what it is.
        if self.points.len() == 1 {
            self.clone()
        } else {
            Self { points: self.points.iter().map(scaled).collect() }
        }
    }

    /// Sum of the traces of several conductivities.
    pub(crate) fn sum_of_traces(tables: &[&Self]) -> Table<1, 1> {
        let mut temperatures: Vec<f64> =
            tables.iter().flat_map(|table| &table.points).map(|&(temperature, _)| temperature).collect();
        temperatures.sort_by(f64::total_cmp);
        temperatures.dedup();
        let trace = |temperature: f64| {
            let sum = tables.iter().map(|table| table.at(temperature).0).map(|k| k[0][0] + k[1][1] + k[2][2]);
            (temperature, [[sum.sum()]])
        };
        Table { points: temperatures.into_iter().map(trace).collect() }
    }
}

impl Table<1, 1> {
    /// The change `d` of the temperature for which `∫ k dT` from `start` to `start + d` is `k(start) step`. All values must be positive.
    pub(crate) fn advance(&self, start: f64, step: f64) -> f64 {
        let sign = step.signum();
        let mut from = (start, self.at(start).0[0][0]);
        let mut left = from.1 * step.abs();
        let next = self.points.partition_point(|&(given, _)| given <= start);
        let above = self.points[next..].iter();
        let below = self.points[..next].iter().rev();
        let ahead: &mut dyn Iterator<Item = &(f64, [[f64; 1]; 1])> =
            if step > 0.0 { &mut above.into_iter() } else { &mut below.into_iter() };
        for &(temperature, [[value]]) in ahead {
            let length = (temperature - from.0).abs();
            let part = 0.5 * (from.1 + value) * length;
            if left <= part && length > 0.0 {
                // `k x + b x² / 2 = left`, in the form that does not cancel.
                let b = (value - from.1) / length;
                let x = 2.0 * left / (from.1 + (from.1 * from.1 + 2.0 * b * left).max(0.0).sqrt());
                return from.0 - start + sign * x;
            }
            left -= part;
            from = (temperature, value);
        }
        from.0 - start + sign * left / from.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values 1 up to 10 K, then 1 to 5 at 12 K: the integral from 9 K is 1 at 10 K, `1 + x + x²` up to 12 K, where it is 7, and grows by 5 for each kelvin above.
    #[test]
    fn steps_follow_the_integral() {
        let points = [(8.0, 1.0), (10.0, 1.0), (12.0, 5.0)];
        let table = Table::join(points.map(|(t, value)| (t, Table::constant([[value]])))).expect("ascending");
        for (step, expected) in
            [(0.5, 0.5), (1.0, 1.0), (1.75, 1.5), (3.0, 2.0), (7.0, 3.0), (17.0, 5.0), (-5.0, -5.0)]
        {
            let found = table.advance(9.0, step);
            assert!((found - expected).abs() < 1e-14, "{step}: {found}");
            // And back, where the step counts with the other conductivity.
            let back = -step / table.at(9.0 + expected).0[0][0];
            assert!((table.advance(9.0 + expected, back) + expected).abs() < 1e-14, "{step}");
        }
        assert_eq!(table.advance(11.0, 0.0), 0.0);
    }
}

//! Prescribed displacements in any direction.
//!
//! At a supported node, the unknowns are the displacements along perpendicular axes of its own, the first of which span the directions held.
//! These can be eliminated like prescribed temperatures, so that the matrix stays symmetric positive definite.

use std::collections::BTreeMap;

use super::{ElasticError, ElasticLoads, Support, VectorValue};
use crate::integrate::{dot, length};

/// Sine of the angle below which a direction counts as contained in others. Directions may be rounded to six decimals, as those of
/// a material may.
const PARALLEL: f64 = 1e-5;

/// Sine of the smallest angle between a direction and others that it is independent of. Forces and differences between prescribed displacements grow
/// as its inverse.
const INDEPENDENT: f64 = 1e-3;

/// Largest difference between displacements prescribed for the same direction, relative to the largest one along any direction held.
const SAME_DISPLACEMENT: f64 = 1e-9;

/// Rounding errors of a component, relative to the length of the vector.
const ROUNDING: f64 = 1e-14;

/// Node with one or more supports.
pub(super) struct HeldNode {
    /// Perpendicular unit vectors as rows. Unknown `i` of the node is the displacement along row `i`.
    pub axes: [[f64; 3]; 3],
    /// Independent directions, as many as there are prescribed unknowns. Each one lies in the span of as many axes as its position says,
    /// counted from one.
    held: Vec<Direction>,
    /// Directions within the span of those in `held`.
    repeated: Vec<Direction>,
}

struct Direction {
    support: String,
    /// Unit vector in global coordinates.
    vector: [f64; 3],
    /// Components along the axes held.
    along: [f64; 3],
    /// Length of the part outside the span, for repeated directions.
    outside: f64,
}

/// The part of `v` at right angles to the unit vectors `axes`.
pub(super) fn perpendicular(mut v: [f64; 3], axes: &[[f64; 3]]) -> [f64; 3] {
    // The second pass removes the rounding errors of the first one.
    for axis in axes.iter().chain(axes) {
        let along = dot(v, *axis);
        v = std::array::from_fn(|i| v[i] - along * axis[i]);
    }
    v
}

pub(super) fn unit(v: [f64; 3]) -> [f64; 3] {
    let length = length(v);
    v.map(|v| v / length)
}

impl Support {
    /// Holds all three directions.
    pub fn fixed() -> Self {
        Self { directions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] }
    }

    /// Holds one to three independent directions of any length, not necessarily at right angles.
    pub fn along(directions: &[[f64; 3]]) -> Result<Self, ElasticError> {
        let mut axes = Vec::new();
        let mut units = Vec::new();
        for direction in directions {
            // Scaled first, because the square of the length can leave the range of the numbers.
            let largest = direction.iter().fold(0.0, |max: f64, d| max.max(d.abs()));
            let vector = unit(direction.map(|d| d / largest));
            let outside = perpendicular(vector, &axes);
            // With three axes, nothing is outside.
            let is_independent = length(outside) > INDEPENDENT;
            // False also for NaN.
            if !is_independent {
                return Err(ElasticError::Directions);
            }
            axes.push(unit(outside));
            units.push(vector);
        }
        if units.is_empty() { Err(ElasticError::Directions) } else { Ok(Self { directions: units }) }
    }

    /// The directions as unit vectors.
    pub fn directions(&self) -> &[[f64; 3]] {
        &self.directions
    }
}

impl HeldNode {
    /// Combines the supports of the node at `at`, in alphabetical order.
    pub fn new<'s>(
        supports: impl IntoIterator<Item = (&'s String, &'s Support)>,
        at: [f64; 3],
    ) -> Result<Self, ElasticError> {
        let mut axes: Vec<[f64; 3]> = Vec::new();
        let (mut held, mut repeated) = (Vec::new(), Vec::new());
        for (name, support) in supports {
            for &vector in &support.directions {
                let outside = perpendicular(vector, &axes);
                let is_new = length(outside) > INDEPENDENT;
                if is_new {
                    axes.push(unit(outside));
                }
                let direction = Direction { support: name.clone(), vector, along: [0.0; 3], outside: 0.0 };
                if is_new { held.push(direction) } else { repeated.push(direction) }
            }
        }
        // Directions found later can contain one that was almost within the span before.
        for direction in held.iter_mut().chain(&mut repeated) {
            let along = direction.along.iter_mut().zip(&axes);
            along.for_each(|(along, axis)| *along = dot(direction.vector, *axis));
        }
        // By construction. Rounding would leave tiny values.
        held.iter_mut().enumerate().for_each(|(i, direction)| direction.along[i + 1..].fill(0.0));
        for direction in &mut repeated {
            direction.outside = length(perpendicular(direction.vector, &axes));
            if direction.outside > PARALLEL {
                let (first, second) = (closest(&held, direction), direction.support.clone());
                return Err(ElasticError::NearlyParallel { first, second, at });
            }
        }
        for unit_vector in Self::fixed_axes() {
            // At least one global axis is far enough from two others; the threshold is below 1/√3.
            if axes.len() < 3 && length(perpendicular(unit_vector, &axes)) > 0.5 {
                axes.push(unit(perpendicular(unit_vector, &axes)));
            }
        }
        let axes = std::array::from_fn(|i| axes[i]);
        Ok(Self { axes, held, repeated })
    }

    pub fn fixed_axes() -> [[f64; 3]; 3] {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    }

    /// Number of prescribed unknowns, which come first.
    pub fn count(&self) -> usize {
        self.held.len()
    }

    /// Prescribed displacements along the axes. `given` returns the displacement in m that a support prescribes here, and `largest` describes the
    /// whole load case.
    pub fn values(
        &self,
        given: impl Fn(&str) -> [f64; 3],
        largest: Largest,
        at: [f64; 3],
    ) -> Result<[f64; 3], ElasticError> {
        let mut values = [0.0; 3];
        // The direction at position `i` is a sum over the axes up to `i`.
        for (i, direction) in self.held.iter().enumerate() {
            let known: f64 = (0..i).map(|j| direction.along[j] * values[j]).sum();
            values[i] = (dot(direction.vector, given(&direction.support)) - known) / direction.along[i];
        }
        for direction in &self.repeated {
            let difference = dot(direction.vector, given(&direction.support)) - dot(direction.along, values);
            let by_angle = (direction.outside + ROUNDING) * largest.length;
            if difference.abs() > SAME_DISPLACEMENT * largest.component + by_angle {
                let (first, second) = (closest(&self.held, direction), direction.support.clone());
                return Err(ElasticError::Conflict { first, second, at });
            }
        }
        Ok(values)
    }

    /// Divides a reaction in N, given along the axes, into forces along the directions held, and adds them to the supports.
    pub fn add_reactions(&self, reactions: [f64; 3], forces: &mut BTreeMap<String, [f64; 3]>) {
        let mut rest = reactions;
        // Only the last direction has a component along the last axis.
        for (i, direction) in self.held.iter().enumerate().rev() {
            let size = rest[i] / direction.along[i];
            rest.iter_mut().zip(direction.along).take(i).for_each(|(rest, along)| *rest -= size * along);
            let force = forces.entry(direction.support.clone()).or_default();
            force.iter_mut().zip(direction.vector).for_each(|(force, v)| *force += size * v);
        }
    }

    /// Components along the axes of a global vector.
    pub fn to_axes(&self, v: [f64; 3]) -> [f64; 3] {
        self.axes.map(|axis| dot(axis, v))
    }

    /// Global vector from its components along the axes.
    pub fn to_global(&self, v: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| (0..3).map(|j| self.axes[j][i] * v[j]).sum())
    }
}

/// The support other than that of `direction` with the most similar direction.
fn closest(held: &[Direction], direction: &Direction) -> String {
    let others = held.iter().filter(|other| other.support != direction.support);
    let parallel = |other: &&Direction| dot(other.vector, direction.vector).abs();
    let first = others.max_by(|a, b| parallel(a).total_cmp(&parallel(b)));
    first.map_or(&direction.support, |other| &other.support).clone()
}

/// Largest prescribed displacement of a load case in m.
#[derive(Clone, Copy, Default)]
pub(super) struct Largest {
    /// Of the components along the directions of the supports.
    component: f64,
    length: f64,
}

/// Largest values of all displacements at the nodes of supports.
pub(super) fn largest_displacement(
    supports: &BTreeMap<String, (Support, Vec<usize>)>,
    nodes: &[[f64; 3]],
    loads: &ElasticLoads<'_>,
) -> Result<Largest, ElasticError> {
    let mut largest = Largest::default();
    for (name, value) in &loads.displacements {
        let (support, held) = supports.get(name).ok_or_else(|| ElasticError::NotSupported(name.clone()))?;
        for &node in held {
            let value = value.at("displacement", name, nodes[node])?;
            largest.length = largest.length.max(length(value));
            for direction in &support.directions {
                largest.component = largest.component.max(dot(*direction, value).abs());
            }
        }
    }
    Ok(largest)
}

impl VectorValue<'_> {
    pub(super) fn at(
        &self,
        quantity: &'static str,
        name: &str,
        at: [f64; 3],
    ) -> Result<[f64; 3], ElasticError> {
        let value = match self {
            Self::Uniform(value) => *value,
            Self::Function(function) => function(at),
        };
        if value.iter().all(|v| v.is_finite()) {
            Ok(value)
        } else {
            Err(ElasticError::NotFinite { quantity, name: name.into(), at })
        }
    }
}

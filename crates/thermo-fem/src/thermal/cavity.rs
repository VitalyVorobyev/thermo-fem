//! Radiation between surfaces that see each other (book chapter "Radiation between surfaces").

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use super::radiation::{emission, slope};
use super::{Case, Instant, System, ThermalError, ThermalLoads, integrate_facets, integrate_surface};
use crate::enclosure::{Enclosure, Exchange, ViewFactors};
use crate::integrate::Point;
use crate::mesh::{Facet, Mesh, Surface};

/// Largest part of the radiation of a face that may be missing in a closed enclosure. Errors of the view factors stay below this, also of coarse faces that see each other through narrow gaps, where they reach 0.01.
const LARGEST_OPENING: f64 = 0.02;

/// Smallest share of the radiation of a part that must reach the surroundings or another part to fix its temperature, if no single face sends more than [`LARGEST_OPENING`] there. Errors of the view factors stay below this on average over many faces, and would otherwise decide the temperature.
const SMALLEST_VIEW: f64 = 1e-3;

const SURROUNDINGS: &str = "temperature of the surroundings";

/// An enclosure on the faces of a mesh.
#[derive(Clone)]
pub(super) struct Cavity<'a> {
    surfaces: Vec<CavitySurface<'a>>,
    /// Faces of all surfaces, one after the other.
    facets: Vec<Facet>,
    emissivities: Vec<f64>,
    /// Area in m² of every face as the integration rule gives it, and its centre.
    areas: Vec<f64>,
    centres: Vec<[f64; 3]>,
    exchange: Arc<Exchange>,
    pub(super) is_open: bool,
}

#[derive(Clone)]
pub(super) struct CavitySurface<'a> {
    pub name: String,
    pub surface: &'a Surface,
    pub emissivity: f64,
    faces: Range<usize>,
}

impl<'a> Cavity<'a> {
    pub(super) fn new(mesh: &'a Mesh, name: &str, enclosure: &Enclosure) -> Result<Self, ThermalError> {
        let names: Vec<&str> = enclosure.emissivities.keys().map(String::as_str).collect();
        let (mut surfaces, mut facets, mut emissivities) = (Vec::new(), Vec::new(), Vec::new());
        for (name, &emissivity) in &enclosure.emissivities {
            let surface = mesh.find_surface(name)?;
            if !(emissivity > 0.0 && emissivity <= 1.0) {
                return Err(ThermalError::Emissivity { name: name.clone(), value: emissivity });
            }
            super::check_untied(mesh, surface)?;
            let first = facets.len();
            facets.extend_from_slice(surface.facets());
            emissivities.resize(facets.len(), emissivity);
            surfaces.push(CavitySurface {
                name: name.clone(),
                surface,
                emissivity,
                faces: first..facets.len(),
            });
        }
        let failed = |error| ThermalError::Enclosure { name: name.into(), error };
        let factors = ViewFactors::new(mesh, &names).map_err(failed)?;
        let exchange = Exchange::new(factors, emissivities.clone(), enclosure.is_open)?;
        let mut cavity = Self {
            surfaces,
            facets,
            emissivities,
            areas: Vec::new(),
            centres: Vec::new(),
            exchange: Arc::new(exchange),
            is_open: enclosure.is_open,
        };
        for face in 0..cavity.facets.len() {
            let (mut area, mut moment) = (0.0, [0.0; 3]);
            cavity.at_points(mesh, face, |point| {
                area += point.measure;
                moment.iter_mut().zip(point.position).for_each(|(sum, x)| *sum += x * point.measure);
            });
            cavity.areas.push(area);
            cavity.centres.push(moment.map(|moment| moment / area));
        }
        let missing: Vec<_> = (0..cavity.facets.len()).map(|face| cavity.exchange.missing(face)).collect();
        check_sums(name, &missing, &cavity.centres, enclosure.is_open)?;
        Ok(cavity)
    }

    pub(super) fn factors(&self) -> &ViewFactors {
        self.exchange.factors()
    }

    pub(super) fn surfaces(&self) -> &[CavitySurface<'a>] {
        &self.surfaces
    }

    pub(super) fn facets(&self) -> &[Facet] {
        &self.facets
    }

    /// Pairs of parts of the mesh that see each other, where `parts` are those that the faces belong to.
    pub(super) fn connected(&self, parts: &[usize]) -> Vec<[usize; 2]> {
        let factors = self.exchange.factors();
        connected(parts, &self.areas, |face, other| factors.exchange_area(face, other))
    }

    /// Those of the `parts` from [`connected`](Self::connected), after all have been joined, whose temperature follows from what they see of the surroundings.
    pub(super) fn held(&self, parts: &[usize]) -> Vec<usize> {
        if !self.is_open {
            return Vec::new();
        }
        // Largest share of a face, radiation to the surroundings in m², and area of every part.
        let mut views: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
        for (face, &part) in parts.iter().enumerate() {
            let (share, area) = (self.exchange.missing(face), self.areas[face]);
            let [largest, sum, total] = views.entry(part).or_default();
            *largest = largest.max(share);
            *sum += share * area;
            *total += area;
        }
        let is_held =
            |[largest, sum, total]: [f64; 3]| largest > LARGEST_OPENING || sum > SMALLEST_VIEW * total;
        views.into_iter().filter(|(_, view)| is_held(*view)).map(|(part, _)| part).collect()
    }

    fn at_points(&self, mesh: &Mesh, face: usize, mut each: impl FnMut(Point<'_>)) {
        let all = |point: Point<'_>| {
            each(point);
            Ok(())
        };
        // Only `each` could fail.
        let _ = integrate_facets(mesh, &self.facets[face..=face], all);
    }

    /// Radiation into the body: calls `each` with the integration points of all faces and what each absorbs and emits in W, and returns the net heat of every face.
    ///
    /// With one value of the irradiation per face, a point absorbs the mean emission of its face plus the net heat.
    ///
    /// `emitted` is `σ T⁴` in W/m² at a point and `surroundings` that of what every face sees through the opening, both relative to the same value, or a change of it.
    fn exchange(
        &self,
        mesh: &Mesh,
        emitted: impl Fn(&Point<'_>) -> f64,
        surroundings: &[f64],
        mut each: impl FnMut(Point<'_>, [f64; 2]),
    ) -> Vec<f64> {
        let mean = |face: usize| {
            let mut sum = 0.0;
            self.at_points(mesh, face, |point| sum += emitted(&point) * point.measure);
            sum / self.areas[face]
        };
        let means: Vec<f64> = (0..self.facets.len()).map(mean).collect();
        let mut net = self.exchange.net(&means, surroundings);
        for (face, net) in net.iter_mut().enumerate() {
            *net = -*net;
            let emissivity = self.emissivities[face];
            let absorbed = emissivity * means[face] + *net / self.areas[face];
            self.at_points(mesh, face, |point| {
                let flows = [absorbed, emissivity * emitted(&point)].map(|flux| flux * point.measure);
                each(point, flows);
            });
        }
        net
    }

    fn add_totals(&self, net: &[f64], flows: &mut BTreeMap<String, f64>) {
        for surface in &self.surfaces {
            *flows.entry(surface.name.clone()).or_default() += net[surface.faces.clone()].iter().sum::<f64>();
        }
    }

    /// Value of the surroundings for every face, zero in a closed enclosure.
    fn surroundings(
        &self,
        value: impl Fn([f64; 3]) -> Result<f64, ThermalError>,
    ) -> Result<Vec<f64>, ThermalError> {
        match self.is_open {
            true => self.centres.iter().map(|&centre| value(centre)).collect(),
            false => Ok(vec![0.0; self.centres.len()]),
        }
    }
}

/// Pairs of `parts` that see each other, given the part and the area in m² of every face, and `A F` of two faces. Views that are smaller than the errors of the view factors do not count.
fn connected(parts: &[usize], areas: &[f64], exchange_area: impl Fn(usize, usize) -> f64) -> Vec<[usize; 2]> {
    let mut of_part: BTreeMap<usize, f64> = BTreeMap::new();
    parts.iter().zip(areas).for_each(|(&part, area)| *of_part.entry(part).or_default() += area);
    if of_part.len() < 2 {
        return Vec::new();
    }
    let names: Vec<usize> = of_part.keys().copied().collect();
    let numbers: BTreeMap<usize, usize> = names.iter().enumerate().map(|(i, &part)| (part, i)).collect();
    let numbered: Vec<usize> = parts.iter().map(|part| numbers[part]).collect();
    // Largest share of a face that arrives at another part, and `A F` in m² of both parts.
    let mut views: BTreeMap<[usize; 2], [f64; 2]> = BTreeMap::new();
    let mut of_face = vec![0.0; names.len()];
    for (face, &part) in parts.iter().enumerate() {
        of_face.fill(0.0);
        for (other, &number) in numbered.iter().enumerate() {
            of_face[number] += exchange_area(face, other);
        }
        for (&other, &view) in
            names.iter().zip(&of_face).filter(|(other, view)| **other != part && **view > 0.0)
        {
            let [largest, sum] = views.entry([part, other]).or_default();
            *largest = largest.max(view / areas[face]);
            *sum += view;
        }
    }
    let is_seen = |([part, other], [largest, sum]): &([usize; 2], [f64; 2])| {
        *largest > LARGEST_OPENING || *sum > SMALLEST_VIEW * of_part[part].min(of_part[other])
    };
    views.into_iter().filter(is_seen).map(|(pair, _)| pair).collect()
}

/// Checks the part of the radiation of every face that reaches no surface. Negative values are errors of the view factors in every enclosure.
fn check_sums(name: &str, missing: &[f64], centres: &[[f64; 3]], is_open: bool) -> Result<(), ThermalError> {
    let (mut low, mut high) = ((0.0, 0), (0.0, 0));
    for (face, &share) in missing.iter().enumerate() {
        if share < low.0 {
            low = (share, face);
        }
        if share > high.0 {
            high = (share, face);
        }
    }
    let enclosure = name.to_owned();
    if low.0 < -LARGEST_OPENING {
        return Err(ThermalError::ViewFactors { enclosure, sum: 1.0 - low.0, at: centres[low.1] });
    }
    if !is_open && high.0 > LARGEST_OPENING {
        return Err(ThermalError::Opening { enclosure, share: high.0, at: centres[high.1] });
    }
    Ok(())
}

impl<'a> System<'a> {
    /// Surfaces that radiate, to each other or to surroundings, with their emissivities.
    pub(super) fn radiating(&self) -> impl Iterator<Item = (&'a Surface, f64)> + Clone + '_ {
        let enclosed = self.cavities.values().flat_map(|cavity| &cavity.surfaces);
        self.radiators.values().copied().chain(enclosed.map(|part| (part.surface, part.emissivity)))
    }

    /// Highest temperature of all surroundings relative to the reference of `case`, or negative infinity.
    pub(super) fn warmest_surroundings(&self, case: Case<'_>, time: Instant) -> Result<f64, ThermalError> {
        let mut highest = f64::NEG_INFINITY;
        self.at_surroundings(case.loads, |name, value, at| {
            highest = highest.max(case.temperature(SURROUNDINGS, name, value, at, time)?);
            Ok(())
        })?;
        Ok(highest)
    }

    /// Calls `each` wherever the temperature of surroundings counts.
    pub(super) fn at_surroundings(
        &self,
        loads: &ThermalLoads<'_>,
        mut each: impl FnMut(&str, &super::Value<'_>, [f64; 3]) -> Result<(), ThermalError>,
    ) -> Result<(), ThermalError> {
        for (name, value) in &loads.surroundings {
            if let Some(&(surface, _)) = self.radiators.get(name) {
                integrate_surface(self.mesh, surface, |point| each(name, value, point.position))?;
            } else if let Some(cavity) = self.cavities.get(name) {
                cavity.centres.iter().try_for_each(|&centre| each(name, value, centre))?;
            }
        }
        Ok(())
    }

    /// Adds the radiation between surfaces to a load vector, and its totals to `flows`.
    pub(super) fn add_enclosed(
        &self,
        case: Case<'_>,
        time: Instant,
        temperature: &[f64],
        load: &mut [f64],
        flows: &mut BTreeMap<String, f64>,
    ) -> Result<(), ThermalError> {
        let emission = |temperature| emission(temperature, case.reference);
        for (name, cavity) in &self.cavities {
            let surroundings = cavity.surroundings(|centre| {
                let value = &case.loads.surroundings[name];
                Ok(emission(case.temperature(SURROUNDINGS, name, value, centre, time)?))
            })?;
            let emitted = |point: &Point<'_>| emission(point.interpolate(temperature));
            let net = cavity.exchange(self.mesh, emitted, &surroundings, |point, [absorbed, emitted]| {
                point.add_to(load, absorbed - emitted);
            });
            cavity.add_totals(&net, flows);
        }
        Ok(())
    }

    /// Change of the radiation between surfaces by a change of the nodal temperatures, without the part `-∫ 4 ε σ |T|³ N N dA` that is in the symmetric matrix. `temperature` is relative to `reference`.
    pub(super) fn add_enclosed_change(
        &self,
        temperature: &[f64],
        reference: f64,
        direction: &[f64],
        factor: f64,
        sum: &mut [f64],
    ) {
        for cavity in self.cavities.values() {
            let emitted = |point: &Point<'_>| {
                slope(1.0, point.interpolate(temperature) + reference) * point.interpolate(direction)
            };
            let constant = vec![0.0; cavity.facets.len()];
            cavity.exchange(self.mesh, emitted, &constant, |point, [absorbed, _]| {
                point.add_to(sum, factor * absorbed);
            });
        }
    }

    /// Change of the radiation between surfaces by a change of the surroundings, where `loads` are those of the state.
    pub(super) fn add_changed_surroundings(
        &self,
        loads: &ThermalLoads<'_>,
        case: Case<'_>,
        load: &mut [f64],
    ) -> Result<(), ThermalError> {
        for (name, cavity) in self.cavities.iter().filter(|(_, cavity)| cavity.is_open) {
            let changes = self.changes(name, cavity, loads, case)?;
            cavity.exchange(
                self.mesh,
                |_| 0.0,
                &changes,
                |point, [absorbed, _]| {
                    point.add_to(load, absorbed);
                },
            );
        }
        Ok(())
    }

    /// Changes of the heat flows between surfaces with the change `response` of the temperatures.
    pub(super) fn add_changed_flows(
        &self,
        loads: &ThermalLoads<'_>,
        state: &[f64],
        case: Case<'_>,
        response: &[f64],
        flows: &mut BTreeMap<String, f64>,
    ) -> Result<(), ThermalError> {
        for (name, cavity) in &self.cavities {
            let changes = self.changes(name, cavity, loads, case)?;
            let emitted =
                |point: &Point<'_>| slope(1.0, point.interpolate(state)) * point.interpolate(response);
            let net = cavity.exchange(self.mesh, emitted, &changes, |_, _| {});
            cavity.add_totals(&net, flows);
        }
        Ok(())
    }

    /// Changes of `σ T⁴` of the surroundings for every face.
    fn changes(
        &self,
        name: &str,
        cavity: &Cavity<'_>,
        loads: &ThermalLoads<'_>,
        case: Case<'_>,
    ) -> Result<Vec<f64>, ThermalError> {
        cavity.surroundings(|centre| {
            let time = Instant::Steady;
            let state = loads.surroundings[name].temperature_at(SURROUNDINGS, name, centre, time)?;
            let change = &case.loads.surroundings[name];
            Ok(slope(1.0, state) * case.temperature(SURROUNDINGS, name, change, centre, time)?)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two faces of part 7 with 1 m² each, and one each of the parts 3 and 5 with 4 and 0.1 m².
    #[test]
    fn parts_that_see_each_other() {
        let pairs = |views: &[([usize; 2], f64)]| {
            let view = |face, other| {
                let found =
                    views.iter().find(|(faces, _)| *faces == [face, other] || *faces == [other, face]);
                found.map_or(0.0, |(_, view)| *view)
            };
            let mut pairs = connected(&[7, 7, 3, 5], &[1.0, 1.0, 4.0, 0.1], view);
            pairs.iter_mut().for_each(|pair| pair.sort_unstable());
            pairs.sort_unstable();
            pairs.dedup();
            pairs
        };
        // Only within a part, or as little as an error of the view factors.
        assert!(pairs(&[([0, 1], 0.5), ([0, 2], 1e-7), ([1, 2], 1.9e-3)]).is_empty());
        // Together more than 0.1 % of the smaller part, although no face sees much.
        assert_eq!(pairs(&[([0, 2], 1.1e-3), ([1, 2], 1e-3)]), [[3, 7]]);
        // The small part sends 1 %, and what it is for the large one does not matter.
        assert_eq!(pairs(&[([2, 3], 1e-3)]), [[3, 5]]);
    }

    #[test]
    fn sums_of_view_factors() {
        let centres = [[0.0; 3], [1.0, 2.0, 3.0]];
        let check = |missing: [f64; 2], is_open| check_sums("room", &missing, &centres, is_open);
        assert_eq!(check([1e-3, -1e-3], false), Ok(()));
        assert_eq!(check([0.0, 0.7], true), Ok(()));
        let opening = check([0.01, 0.7], false);
        assert!(
            matches!(opening, Err(ThermalError::Opening { share: 0.7, at: [1.0, 2.0, 3.0], .. })),
            "{opening:?}"
        );
        for is_open in [false, true] {
            let excess = check([0.7, -0.5], is_open);
            assert!(
                matches!(excess, Err(ThermalError::ViewFactors { sum: 1.5, at: [1.0, 2.0, 3.0], .. })),
                "{excess:?}"
            );
        }
    }
}

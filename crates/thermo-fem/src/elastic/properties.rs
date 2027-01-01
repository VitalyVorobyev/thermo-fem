//! Elasticity and thermal strain at the temperatures of a load case.

use super::{ElasticError, bubble::BubbleMap};
use crate::element::quadrature::{TET_4, TET_14};
use crate::element::{ReferenceElement, Tet10};
use crate::material::{Elasticity, Expansion};
use crate::mesh::{Elements, Mesh};

/// Elasticity matrices of all regions in a temperature field.
pub(super) struct Stiffnesses<'m> {
    elasticities: &'m [Elasticity],
    /// Matrices in Pa of the regions whose elasticity is constant.
    constant: Vec<Option<[[f64; 6]; 6]>>,
    /// Absolute temperature in K at every node.
    temperature: Option<&'m [f64]>,
}

impl<'m> Stiffnesses<'m> {
    /// Without a temperature, tables have one of their values.
    pub(super) fn new(elasticities: &'m [Elasticity], temperature: Option<&'m [f64]>) -> Self {
        Self {
            elasticities,
            constant: elasticities.iter().map(Elasticity::as_constant).collect(),
            temperature,
        }
    }

    /// Matrix in Pa where the nodes of an element have the values `shape` of their shape functions.
    pub(super) fn at(&self, region: usize, nodes: &[usize], shape: &[f64]) -> [[f64; 6]; 6] {
        self.constant[region].unwrap_or_else(|| {
            let temperature = self.temperature.map_or(0.0, |values| interpolate(values, nodes, shape));
            self.elasticities[region].at(temperature)
        })
    }
}

/// Temperature of a load case, checked.
pub(super) struct Heat<'t> {
    /// Absolute temperature in K at every node.
    pub temperature: &'t [f64],
    /// Thermal expansion and stress-free temperature of every region.
    pub regions: Vec<(Expansion, f64)>,
}

impl Heat<'_> {
    /// Thermal strain in Voigt order where the nodes of an element have the values `shape` of their shape functions.
    pub(super) fn strain(&self, region: usize, nodes: &[usize], shape: &[f64]) -> [f64; 6] {
        let (expansion, stress_free) = &self.regions[region];
        // The difference first, which loses no digits by adding large numbers.
        let warmer =
            nodes.iter().zip(shape).map(|(&node, shape)| shape * (self.temperature[node] - stress_free));
        let e = expansion.strain(*stress_free, warmer.sum());
        [e[0][0], e[1][1], e[2][2], 2.0 * e[1][2], 2.0 * e[0][2], 2.0 * e[0][1]]
    }
}

fn interpolate(values: &[f64], nodes: &[usize], shape: &[f64]) -> f64 {
    nodes.iter().zip(shape).map(|(&node, shape)| shape * values[node]).sum()
}

/// Checks that the tables cover the stress-free temperatures and those of all nodes and integration points.
pub(super) fn check_tables(
    mesh: &Mesh,
    bubbles: &BubbleMap,
    elasticities: &[Elasticity],
    heat: &Heat<'_>,
) -> Result<(), ElasticError> {
    let outside = |quantity, property, region: usize, temperature, range: Option<[f64; 2]>| {
        let region = mesh.regions()[region].name().into();
        Err(ElasticError::OutsideTable {
            quantity,
            property,
            region,
            temperature,
            range: range.unwrap_or_default(),
        })
    };
    for (region, (expansion, stress_free)) in heat.regions.iter().enumerate() {
        if !expansion.tensors().covers(*stress_free) {
            let range = expansion.tensors().range();
            return outside("stress-free temperature", "thermal expansion", region, *stress_free, range);
        }
    }
    let check = |region: usize, temperature: f64| {
        let (elasticity, (expansion, _)) = (&elasticities[region], &heat.regions[region]);
        if !elasticity.covers(temperature) {
            return outside("temperature", "elasticity", region, temperature, elasticity.range());
        }
        if !expansion.tensors().covers(temperature) {
            return outside(
                "temperature",
                "thermal expansion",
                region,
                temperature,
                expansion.tensors().range(),
            );
        }
        Ok(())
    };
    let shapes_of = |rule: &[crate::element::quadrature::QuadraturePoint<3>]| -> Vec<[f64; 10]> {
        rule.iter().map(|point| Tet10::values(point.xi)).collect()
    };
    let standard = shapes_of(TET_4.points);
    // Stresses are evaluated at the four points in all elements.
    let with_bubbles = [shapes_of(TET_14.points), standard.clone()].concat();
    for (element, &region) in mesh.element_regions().iter().enumerate() {
        if elasticities[region].range().is_none() && heat.regions[region].0.tensors().range().is_none() {
            continue;
        }
        let nodes = mesh.elements().nodes(element);
        nodes.iter().try_for_each(|&node| check(region, heat.temperature[node]))?;
        // Inside linear elements, the temperature is between those of the nodes.
        if matches!(mesh.elements(), Elements::Tet10(_)) {
            let shapes = if bubbles.of(element).is_some() { &with_bubbles } else { &standard };
            shapes.iter().try_for_each(|shape| check(region, interpolate(heat.temperature, nodes, shape)))?;
        }
    }
    Ok(())
}

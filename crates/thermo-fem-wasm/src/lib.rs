//! Solves problem files in a browser, for the demo in the book: the same calculation as the command line, and what a page needs to draw its result.

mod skin;

use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::mesh::{Mesh, MeshData};
use thermo_fem::recover::{nodal_stress, von_mises};
use thermo_fem::thermal::SteadyConduction;
use thermo_fem_io::{parse_msh_data, parse_problem};
use wasm_bindgen::prelude::*;

use skin::Skin;

/// A mesh with its outer surface.
#[wasm_bindgen]
pub struct Model {
    data: MeshData,
    skin: Skin,
}

/// Fields of the first load case at the vertices of the outer surface.
#[wasm_bindgen]
pub struct Solution {
    temperature: Vec<f64>,
    displacement: Vec<f64>,
    von_mises: Vec<f64>,
    highest: Vec<f64>,
}

#[wasm_bindgen]
impl Model {
    /// Reads the text of a mesh file of Gmsh.
    ///
    /// # Errors
    /// If it is not a valid mesh.
    #[wasm_bindgen(constructor)]
    pub fn new(mesh: &[u8]) -> Result<Self, JsError> {
        let data = parse_msh_data(mesh)?;
        let skin = Skin::new(&Mesh::new(data.clone())?);
        Ok(Self { data, skin })
    }

    /// Positions of the vertices in m, three numbers each.
    pub fn positions(&self) -> Vec<f64> {
        self.skin.vertices.iter().flat_map(|vertex| self.data.nodes[vertex.node]).collect()
    }

    /// Index of the region of each vertex. At the border between two regions, each has its own vertices.
    pub fn regions(&self) -> Vec<u32> {
        self.skin.vertices.iter().map(|vertex| vertex.region as u32).collect()
    }

    /// Names of the regions, in the order of their indices.
    #[wasm_bindgen(js_name = regionNames)]
    pub fn region_names(&self) -> Vec<String> {
        self.data.regions.iter().map(|(name, _)| name.clone()).collect()
    }

    /// Triangles of the outer surface, three vertices each, in the order that turns right-handed about the outward normal.
    pub fn triangles(&self) -> Vec<u32> {
        self.skin.triangles.iter().flatten().copied().collect()
    }

    /// Lines to draw, two vertices each: sharp edges and borders between regions.
    pub fn lines(&self) -> Vec<u32> {
        self.skin.lines.iter().flatten().copied().collect()
    }

    /// Solves the first load case of a problem file, which must be steady and have temperatures and displacements. Its entry `mesh` is not used.
    ///
    /// # Errors
    /// If the problem is not valid, does not fit the mesh or has no solution.
    pub fn solve(&self, problem: &str) -> Result<Solution, JsError> {
        let problem = parse_problem(problem)?;
        let (Some((_, case)), None) = (problem.cases.first(), &problem.transient) else {
            return Err(JsError::new("expected a steady problem with a load case"));
        };
        let mesh = problem.build_mesh(self.data.clone())?;
        if mesh.nodes().len() != self.data.nodes.len() {
            return Err(JsError::new("surfaces with a conductance are not supported"));
        }
        let solver = SparseCholesky;
        let state = SteadyConduction::new(&mesh, &problem.model, &solver)?.solve(&case.loads())?;
        let Some(elastic) = problem.elastostatics(&mesh, &solver)? else {
            return Err(JsError::new("expected a problem with supports"));
        };
        let temperature = Some(&state.values[..]);
        let displacement = elastic.solve(&case.mechanical.loads(temperature))?;
        let stress = nodal_stress(&mesh, &elastic.stresses(&displacement, temperature)?)?;
        let vertices = &self.skin.vertices;
        let highest = stress.iter().flat_map(|stress| {
            let mut highest = [0.0_f64; 3];
            for (node, &temperature) in state.values.iter().enumerate() {
                // Only nodes of the region have a stress.
                if let Some(stress) = stress.at(node) {
                    let length = displacement.values[node].iter().map(|u| u * u).sum::<f64>().sqrt();
                    for (highest, value) in highest.iter_mut().zip([temperature, length, von_mises(&stress)])
                    {
                        *highest = highest.max(value);
                    }
                }
            }
            highest
        });
        Ok(Solution {
            temperature: vertices.iter().map(|vertex| state.values[vertex.node]).collect(),
            displacement: vertices.iter().flat_map(|vertex| displacement.values[vertex.node]).collect(),
            // Every vertex belongs to an element of its region.
            von_mises: vertices
                .iter()
                .map(|vertex| {
                    stress[vertex.region].at(vertex.node).map_or(f64::NAN, |stress| von_mises(&stress))
                })
                .collect(),
            highest: highest.collect(),
        })
    }
}

#[wasm_bindgen]
impl Solution {
    /// Temperature in K at each vertex.
    pub fn temperature(&self) -> Vec<f64> {
        self.temperature.clone()
    }

    /// Displacement in m, three numbers for each vertex.
    pub fn displacement(&self) -> Vec<f64> {
        self.displacement.clone()
    }

    /// Equivalent stress in Pa at each vertex, in its region.
    #[wasm_bindgen(js_name = vonMises)]
    pub fn von_mises(&self) -> Vec<f64> {
        self.von_mises.clone()
    }

    /// Highest temperature in K, displacement in m and equivalent stress in Pa of each region, also inside.
    pub fn highest(&self) -> Vec<f64> {
        self.highest.clone()
    }
}

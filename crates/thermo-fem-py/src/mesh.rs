//! Meshes and arrays.

use std::path::PathBuf;

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use thermo_fem::mesh::{Elements, Mesh as Checked, MeshData, Triangles};
use thermo_fem_io::{MshError, read_msh_data};

use crate::Failure;

/// Rows of `N` numbers as an array with two axes.
pub(crate) fn rows<'py, T: numpy::Element, const N: usize>(
    py: Python<'py>,
    values: Vec<[T; N]>,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let count = values.len();
    PyArray1::from_vec(py, values.into_flattened()).reshape([count, N])
}

fn signed(indices: impl IntoIterator<Item = usize>) -> Vec<i64> {
    // No mesh in memory has more nodes than `i64` can count.
    indices.into_iter().map(|index| index as i64).collect()
}

fn index(value: i64) -> Result<usize, Failure> {
    usize::try_from(value).map_err(|_| Failure::Input(format!("{value} is not an index")))
}

fn indices(values: &PyReadonlyArray1<'_, i64>) -> Result<Vec<usize>, Failure> {
    values.as_array().iter().map(|&value| index(value)).collect()
}

fn index_rows<const N: usize>(values: &PyReadonlyArray2<'_, i64>) -> Result<Vec<[usize; N]>, Failure> {
    let row = |row: numpy::ndarray::ArrayView1<'_, i64>| {
        let mut nodes = [0; N];
        for (node, &value) in nodes.iter_mut().zip(row) {
            *node = index(value)?;
        }
        Ok(nodes)
    };
    values.as_array().rows().into_iter().map(row).collect()
}

/// Names with an array each.
type Named<A> = Vec<(String, A)>;

/// Nodes, elements and named groups. Whether they fit together is only partly checked before a problem uses them, because ties matter for it.
#[pyclass(frozen, module = "thermo_fem._native")]
pub(crate) struct Mesh {
    pub(crate) data: MeshData,
}

#[pymethods]
impl Mesh {
    #[new]
    fn new(
        points: PyReadonlyArray2<'_, f64>,
        tetrahedra: PyReadonlyArray2<'_, i64>,
        regions: Named<PyReadonlyArray1<'_, i64>>,
        surfaces: Named<PyReadonlyArray2<'_, i64>>,
        node_sets: Named<PyReadonlyArray1<'_, i64>>,
    ) -> Result<Self, Failure> {
        if points.shape()[1] != 3 {
            return Err(Failure::Input(format!(
                "points: expected three coordinates in each row, not {}",
                points.shape()[1]
            )));
        }
        let nodes: Vec<_> = points.as_array().rows().into_iter().map(|p| [p[0], p[1], p[2]]).collect();
        let (elements, per_triangle) = match tetrahedra.shape()[1] {
            4 => (Elements::Tet4(index_rows(&tetrahedra)?), 3),
            10 => (Elements::Tet10(index_rows(&tetrahedra)?), 6),
            other => {
                return Err(Failure::Input(format!(
                    "tetrahedra: expected 4 or 10 nodes in each row, not {other}"
                )));
            }
        };
        let triangles = |(name, values): (String, PyReadonlyArray2<'_, i64>)| match values.shape()[1] {
            found if found != per_triangle => Err(Failure::Input(format!(
                "surfaces: `{name}` has {found} nodes in each row, but the faces of the tetrahedra have {per_triangle}"
            ))),
            3 => Ok((name, Triangles::Tri3(index_rows(&values)?))),
            _ => Ok((name, Triangles::Tri6(index_rows(&values)?))),
        };
        let named = |(name, values): (String, PyReadonlyArray1<'_, i64>)| Ok((name, indices(&values)?));
        let data = MeshData {
            // Messages name nodes and elements by these numbers, which are therefore the indices.
            node_tags: (0..nodes.len() as u64).collect(),
            element_tags: (0..elements.len() as u64).collect(),
            nodes,
            elements,
            regions: regions.into_iter().map(named).collect::<Result<_, Failure>>()?,
            surfaces: surfaces.into_iter().map(triangles).collect::<Result<_, _>>()?,
            node_sets: node_sets.into_iter().map(named).collect::<Result<_, Failure>>()?,
        };
        Self::joined(vec![data])
    }

    /// Puts parts into one mesh. Indices of each further part continue after those of the parts before.
    #[staticmethod]
    fn join(parts: Vec<PyRef<'_, Self>>) -> Result<Self, Failure> {
        Self::joined(parts.iter().map(|part| part.data.clone()).collect())
    }

    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows(py, self.data.nodes.clone())
    }

    fn tetrahedra<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        match &self.data.elements {
            Elements::Tet4(nodes) => rows(py, nodes.iter().map(|n| n.map(|i| i as i64)).collect()),
            Elements::Tet10(nodes) => rows(py, nodes.iter().map(|n| n.map(|i| i as i64)).collect()),
        }
    }

    fn regions<'py>(&self, py: Python<'py>) -> Named<Bound<'py, PyArray1<i64>>> {
        groups(py, &self.data.regions)
    }

    fn node_sets<'py>(&self, py: Python<'py>) -> Named<Bound<'py, PyArray1<i64>>> {
        groups(py, &self.data.node_sets)
    }

    fn surfaces<'py>(&self, py: Python<'py>) -> PyResult<Named<Bound<'py, PyArray2<i64>>>> {
        let triangles = |(name, triangles): &(String, Triangles)| {
            let array = match triangles {
                Triangles::Tri3(nodes) => rows(py, nodes.iter().map(|n| n.map(|i| i as i64)).collect()),
                Triangles::Tri6(nodes) => rows(py, nodes.iter().map(|n| n.map(|i| i as i64)).collect()),
            };
            Ok((name.clone(), array?))
        };
        self.data.surfaces.iter().map(triangles).collect()
    }
}

fn groups<'py>(py: Python<'py>, groups: &Named<Vec<usize>>) -> Named<Bound<'py, PyArray1<i64>>> {
    let array = |values: &Vec<usize>| PyArray1::from_vec(py, signed(values.iter().copied()));
    groups.iter().map(|(name, values)| (name.clone(), array(values))).collect()
}

impl Mesh {
    /// Also checks that all indices exist, so that later steps can rely on them.
    fn joined(parts: Vec<MeshData>) -> Result<Self, Failure> {
        Ok(Self { data: MeshData::join(parts)? })
    }

    /// The mesh that a problem was solved on. Joints with a conductance or a stiffness have their own nodes on each side.
    pub(crate) fn of(mesh: &Checked) -> Self {
        let triangles = |surface: &thermo_fem::mesh::Surface| {
            let faces = surface.facets().iter().map(|facet| mesh.face_nodes(facet.face));
            match mesh.elements() {
                Elements::Tet4(_) => Triangles::Tri3(faces.map(first).collect()),
                Elements::Tet10(_) => Triangles::Tri6(faces.map(first).collect()),
            }
        };
        let data = MeshData {
            nodes: mesh.nodes().to_vec(),
            node_tags: mesh.node_tags().to_vec(),
            elements: mesh.elements().clone(),
            element_tags: mesh.element_tags().to_vec(),
            regions: mesh.regions().iter().map(|r| (r.name().into(), r.elements().to_vec())).collect(),
            surfaces: mesh.surfaces().iter().map(|s| (s.name().into(), triangles(s))).collect(),
            node_sets: mesh.node_sets().iter().map(|s| (s.name().into(), s.nodes().to_vec())).collect(),
        };
        Self { data }
    }
}

/// The first `N` nodes of a face, which has exactly as many.
fn first<const N: usize>(nodes: impl Iterator<Item = usize>) -> [usize; N] {
    let mut all = [0; N];
    all.iter_mut().zip(nodes).for_each(|(slot, node)| *slot = node);
    all
}

/// Reads mesh files of Gmsh, whose parts become one mesh.
#[pyfunction]
pub(crate) fn read_mesh(py: Python<'_>, paths: Vec<PathBuf>) -> Result<Mesh, Failure> {
    py.detach(|| {
        let read = |path: &PathBuf| {
            read_msh_data(path).map_err(|error| match error {
                // This one names the file itself.
                MshError::Io { .. } => error.into(),
                _ => Failure::Input(format!("{}: {error}", path.display())),
            })
        };
        Mesh::joined(paths.iter().map(read).collect::<Result<_, _>>()?)
    })
}

# Using Python

The Python package `thermo-fem` has the same capabilities as the command line, with NumPy arrays for meshes and results. It needs Python 3.11 or newer:

```sh
pip install thermo-fem
```

There are ready packages for Linux, macOS and Windows. On other systems, such as Windows on ARM or Alpine Linux, the command compiles the library, which takes [Rust](https://rustup.rs) and a few minutes.

The examples below are tested with every change, and the first one is compared with CalculiX.

## Describing a model

All fields have the names, units and meaning of the entries in a [problem file](usage.md): SI units, and absolute temperatures as numbers in kelvin or texts such as `"20 °C"`.
The example is a circuit board that is glued into an aluminium housing.

```python
{{#include ../../crates/thermo-fem-py/examples/assembly.py:materials}}
```

A model assigns materials to the regions of the mesh, and conditions to its surfaces and node sets. With `supports`, it also calculates the deformation.

```python
{{#include ../../crates/thermo-fem-py/examples/assembly.py:model}}
```

Every surface and node set needs a role in the model or in the load case, or is listed in `unused`. A misspelt name or a forgotten condition is therefore an error, not a wrong result.

## Solving

```python
{{#include ../../crates/thermo-fem-py/examples/assembly.py:solve}}
```

Results are attributes: `temperature`, `displacement` and `element_stress` are arrays with one row for each node or element, and `nodal_stress` has smooth values for each region. `heat` and `forces` tell where heat and forces come from and where they go.
`report` has the summary that the command line writes, with the accuracy of the solution. Temperatures are in kelvin; `to_celsius` converts them, and `celsius` does the opposite.
An array follows the nodes of `result.mesh`, which has nodes of its own on both sides of joints with a `conductance`. Arrays in results are read-only, so make a copy to change one.

For questions about a surface, `result.surface(...)` uses the shape functions of the elements, so that the answer does not depend on how the nodes are distributed. `at` gives values at the closest points of the surface, also between nodes.

```python
{{#include ../../crates/thermo-fem-py/examples/assembly.py:evaluate}}
```

## Variants

Models, materials and load cases cannot be changed, but `dataclasses.replace` makes changed copies. `solve` prepares the solution anew for every call. For several load cases, `solve_all` does this only once and takes little more time than for one. If a case has no solution, the exception has the results of the others in its attribute `results`.

```python
{{#include ../../crates/thermo-fem-py/examples/assembly.py:variants}}
```

`solver="direct"` or `solver="iterative"` replaces the [automatic choice](linear-solvers.md). Other Python threads go on during a calculation.

## Meshes from arrays

`read_mesh` reads files of Gmsh, also several parts at once. Meshes from elsewhere are given as arrays:

```python
{{#include ../../crates/thermo-fem-py/examples/arrays.py:mesh}}
```

Without `regions`, all elements belong to the region `"body"`. Elements with ten nodes are far more accurate for bending. Their nodes follow the order of VTK, meshio and CalculiX, in which the last two differ from Gmsh.
`nearest_node` finds the node closest to a point, and `with_node_sets` adds names for nodes, for example to hold a part at three points:

```python
mesh = mesh.with_node_sets({"foot": [mesh.nearest_node([0.0, 0.0, 0.0])]})
```

## Other packages

[PyVista](https://pyvista.org) draws results, here with the displacement a thousand times larger:

```python
grid = result.to_pyvista()
grid.warp_by_vector("u", factor=1000).plot(scalars="T")
```

The fields have the same names as in [result files](capabilities.md#result-files). PyVista is not installed with this package. The extra `pyvista` adds it: `pip install "thermo-fem[pyvista]"`.

[meshio](https://pypi.org/project/meshio/) reads meshes in many formats besides that of Gmsh, and orders the nodes of an element in the same way:

```python
source = meshio.read("board.inp")  # in mm
triangles, lid = source.cells_dict["triangle6"], source.cell_sets_dict["lid"]["triangle6"]
mesh = tf.Mesh(source.points * 1e-3, source.cells_dict["tetra10"], surfaces={"lid": triangles[lid]})
```

Nodes that no tetrahedron uses are an error. Name regions, surfaces and node sets yourself, and check them, for example with `mesh.surfaces` or in a picture. There is no automatic conversion, because meshio 5.3 loses or confuses names in some files without a message, for example in Abaqus files with sets of sets or with several blocks of nodes.

## Parts with a mesh of their own

`read_mesh` with several files, or `join_meshes`, puts parts into one mesh. [Ties](ties.md) connect their surfaces, whose triangles do not have to match:

```python
{{#include ../../crates/thermo-fem-py/examples/parts.py:tie}}
```

Without an entry in `conductance`, the parts are bonded perfectly. Compare the covered area with what you expect, because faces that are too far apart stay open.

## Joints that give way

A surface between two regions of one mesh is bonded, unless it has an entry in `joints`, with a [stiffness](joints.md) along its normal and one across it:

```python
model = tf.Model(
    mesh,
    regions={"board": laminate, "chip": ceramic},
    joints={"glue": tf.Joint(normal=2e12, tangential=5e11)},  # N/m³
    conductance={"glue": 5000.0},
    supports={"base": tf.FIXED},
    stress_free="20 °C",
)
```

`result.forces.joints["glue"]` is the force of the glue on the part whose region comes first in the mesh.

## Courses in time

Heat loads can be lists of pairs of time and value, linear in between. Properties can be tables over temperature.

```python
{{#include ../../crates/thermo-fem-py/examples/arrays.py:transient}}
```

The result is a sequence with one entry for each output time, and `states.temperature` has all temperatures in one array.

## Problem files and errors

`read_problem("housing.toml").solve()` solves all load cases of a [problem file](usage.md) and gives the same results as the command line.

| Exception | Meaning |
|---|---|
| `InputError`, a `ValueError` | The mesh, the model or a load is wrong. The message names the entry, such as `convection.lid` |
| `SolveError`, a `RuntimeError` | There is no solution, or it cannot be found |
| `MissingResultError`, an `AttributeError` | The model does not calculate this result. `hasattr(result, "displacement")` tells it beforehand |
| `OSError`, such as `FileNotFoundError` | A file cannot be read or written |

If only some load cases fail, the attribute `results` of the exception has the others. It also has what exists of those that failed, such as the output times before the error, or temperatures without the deformation.

The first three have the common base `thermo_fem.Error`. The package is completely annotated for `mypy` and `pyright`.

# Embedding the library

This chapter shows how a Rust program solves a problem with `thermo-fem`. All code is taken from
[examples](https://github.com/VitalyVorobyev/thermo-fem/tree/main/crates/thermo-fem-io/examples) that are compiled and compared with CalculiX in every
test run. Two packages are needed: `thermo-fem` solves, and `thermo-fem-io` reads and writes files. A program that makes its own meshes and keeps the results in memory needs
only the first one.

Everything is in SI units, and temperatures are absolute. Parts of the model are addressed by the names that the
[mesh file](capabilities.md#mesh-files) gives them.

## Describing the models

A model holds what stays the same in all load cases: materials, film coefficients, which surfaces have a given temperature, and supports. The example is
a circuit board that is glued into an aluminium housing. Its laminate has different properties along three axes.

```rust,noplayground
{{#include ../../crates/thermo-fem-io/examples/assembly.rs:models}}
```

Conditions that are not mentioned do not exist: a surface without one is insulated and free. Constructors of materials refuse values that no material can have. Models and
loads are plain structures with public fields. Always end them with `..Default::default()`, so that the program still compiles when a later version adds a field.

## Solving

Conduction comes first, and its result is a load of the elastic problem.

```rust,noplayground
{{#include ../../crates/thermo-fem-io/examples/assembly.rs:solve}}
```

`new` checks the model, assembles the matrix and factorizes it, which takes most of the time. `solve` then takes little time, so keep the problem object
for further load cases. With [radiation](heat-conduction.md) or a conductivity or elasticity that depends on temperature, `solve` factorizes for every load case.

Values of loads can also depend on position or time, see `Value` in the documentation of the library.

## Evaluating results

Results have one value per node, in the order of `Mesh::nodes`. For questions about a surface, `SurfaceView` integrates with the shape functions of the elements, so the answer does not
depend on how the nodes are distributed.

```rust,noplayground
{{#include ../../crates/thermo-fem-io/examples/assembly.rs:evaluate}}
```

The rigid motion matters for the pointing of an optical part, and what is left for its image quality, see
[From displacements to optics](optics.md). `SurfaceView::closest` finds the point of the surface next to a position, where `value` and `vector` evaluate a field. `SurfaceView::samples` gives the points and weights for fits of your own, such as Zernike polynomials.

Compare the heat and force balances in the results with what you expect. The supports in this example leave every part free to expand, so their forces are zero up to rounding. Large forces show that the
supports hold more than they should.

Stress and files for ParaView:

```rust,noplayground
{{#include ../../crates/thermo-fem-io/examples/assembly.rs:write}}
```

## Problem files

A program can also read the [problem files](usage.md) of the command line, for example to change a value and solve again. This code handles all
of them, steady and transient, with and without deformation:

```rust,noplayground
{{#include ../../crates/thermo-fem-io/examples/problem_file.rs:solve}}
```

`read_mesh` reads all mesh files, finds names that do not match, [ties](ties.md) parts, and separates them at joints with a [conductance](heat-conduction.md) or a [stiffness](thermo-elasticity.md#joints-that-give-way), where the temperature or the displacement jumps. For mesh data in memory, `build_mesh` does the same, and `prepare_mesh` checks a mesh that is already built and separates its joints.
`Problem::from_description` reads the same entries from other formats, such as JSON, in which `mesh` is optional.
Without problem files, call `Mesh::split` for such joints. The model has their conductances in `ConductionModel::conductances`, which every surface at which the mesh is split needs, and their stiffnesses in `ElasticModel::joints`. If the meshes of two parts do not match, read each with `read_msh_data`, put them together with `MeshData::join`, and tie their surfaces with `Mesh::with_ties`.

In transient problems, the callback receives every accepted step, and the calculation keeps none of them. With an error, the callback can end the calculation, for example when a limit is reached or the user cancels.

## Choosing a solver

| Solver | Use |
|---|---|
| `SparseCholesky` | Direct. For elastic problems as long as the factor fits into memory, and for conduction with many load cases or time steps |
| `ConjugateGradients` | Iterative, with little memory. For large steady conduction problems |
| `Multigrid` | Iterative, for elastic problems with several hundred thousand unknowns or more. Not for thin parts of flat elements that bend freely, nor for nearly incompressible regions |
| `Automatic` | Direct as long as the factorization needs less than 2 GB, or 8 GB with nearly incompressible regions, otherwise iterative. For models of unknown size |

[Linear solvers](linear-solvers.md) gives the reasons and the limits. Own solvers can be connected through the trait `LinearSolver`.

Assembly and factorization use the threads of [Rayon](https://docs.rs/rayon)'s global pool. To limit them, call the library inside a pool of your own with
`ThreadPool::install`.

The library also compiles for `wasm32-unknown-unknown` and then uses one thread. The [demo](demo.md) solves its problem that way, beside the page in a web worker.

## Errors

The library reports invalid input as an error and not by a panic. Each error names the region, surface or node it belongs to, and its message can be shown to users. Accuracy is checked too:
a solution that does not fulfil the equations is an error. The mesh itself is not judged: whether it is fine enough shows only the comparison with a finer one.

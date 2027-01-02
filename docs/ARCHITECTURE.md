# Architecture

## Workspace

| Crate | Responsibility | Must not |
|---|---|---|
| `crates/thermo-fem` | Library: mesh, elements, materials, assembly, physics, solvers | Read or write files, print |
| `crates/thermo-fem-io` | Gmsh `.msh` 4.1, problem manifest, VTU and nodal results; unit and ordering conversion | Contain physics |
| `crates/thermo-fem-cli` | Thin `thermo-fem` binary over the two | Contain logic worth testing alone |
| `crates/thermo-fem-py` (not on crates.io) | Python package: typed dataclasses in `python/thermo_fem`, and a private native module that passes arrays and descriptions | Check input that `thermo-fem-io` checks, contain physics |
| `crates/thermo-fem-wasm` (not on crates.io) | The demo in the book: solves problem files in a browser and extracts the surface to draw. The page is in `book/src/demo` | Serve other uses |
| `validation` (unpublished) | Reference cases, benchmarks, CalculiX harness | Be a dependency of the others |

One numerical crate instead of several: elements, assembly and solvers change together, and module visibility is a
sufficient boundary. Split only when a consumer needs a part alone.

Modules of `thermo-fem`, each depending only on those above it:

```text
element     shape functions, quadrature, geometry mapping (Tet4, Tet10, Tri3, Tri6)
mesh        nodes, elements, named regions / surfaces / node sets
material    conductivity, elasticity and expansion tensors with orientation
assembly    sparsity pattern, parallel assembly, block structure
constraint  prescribed values and ties, eliminated as `u = T x`
integrate   integrals over regions and surfaces for loads (private)
linsolve    solver trait, direct and iterative solvers, orderings
thermal     steady, nonlinear and transient conduction (one private `System` holds matrix, loads and heat flows of all)
enclosure   view factors between outer faces, with shadows, and the exchange of radiation; `thermal/cavity.rs` applies it to a mesh
elastic     elastostatics; supports in any direction by unknowns along the axes of each supported node, check for free rigid motions, inertia relief
recover     stress at the nodes of each region by patches of elements, von Mises and principal stresses
surface     fields, area weights and rigid motion on one side of a named surface; depends only on element, mesh and integrate
```

## Data contract

External tools must be able to swap CalculiX and `thermo-fem` without changing downstream code. Conventions:
`docs/CONVENTIONS.md`.

**Problem** = mesh with named regions, surfaces and node sets, from one file or one per part, plus:
- ties between named surfaces, with an optional largest gap;
- material per region: k (isotropic or orthotropic), ρ, c_p (needed for transient analysis), elasticity (isotropic E with ν or bulk modulus, or orthotropic), α (same), each constant or a table over temperature except ρ,
  optional orientation, optional stress-free temperature (default: one global value), element formulation (standard or nearly incompressible);
- thermal (constant or tabulated in time): prescribed T, flux, volumetric source, convection, radiation to ambient and between surfaces, interface conductance;
- mechanical: prescribed components of u, pressure, traction, nodal force, gravity, 3-2-1 supports, normal and tangential stiffness of joints;
- analysis: thermal, elastic, or both. Thermal is steady or transient (initial temperature, end time, output times). Elastic
  takes the computed temperature at every output time, a given nodal temperature field, or none;
- load cases: any number of named cases that differ only in loads and prescribed values, not in which unknowns are prescribed or
  in film coefficients. They share one matrix and one factorization; with radiation or a conductivity that depends on temperature,
  each case has its own Newton iteration, and with an elasticity that depends on temperature its own elastic matrix.

**Result** = nodal T and u by mesh tag (nodes duplicated at an interface: by mesh tag and region), optional flux, strain, stress and reactions, and a report with solver, residuals,
energy or force balance, iteration counts, and the supports used. One result per load case. Named surfaces can be evaluated at any face point with shape functions,
because optical post-processing needs it (`book/src/optics.md`). Zernike fits and optical formats stay downstream.

**Files.** The manifest is TOML with a format version; unknown keys are errors (`book/src/usage.md`). Results are a binary VTU with all fields (one per
output time, listed in a PVD file, if transient), a `report.json`, and optionally `nodal.csv`. The VTU also holds mesh tags (`node`, `element`) and the index of each element's `region`; its
arrays are inline base64, because the raw appended form is not valid XML and `meshio` fails to read it without compression. `nodal.csv` has the
columns of the reference data (`docs/VERIFICATION.md`), then `case` and `region`; `region` is set only where a node has two values at an
interface. These formats may still change in 0.x releases.

**Linear response.** `thermo-vision` uses the library to reduce an assembly to the motion of mounting faces and the
temperature of a few points per unit load. It needs the load cases above, the integral of each shape function over a named
surface (area weights), and for radiating problems the solution of the system linearized at the converged state.

Region and surface names are the only link between mesh and problem. An unknown or unused name is an error. The
manifest lists surfaces and node sets that are deliberately unused.

## Design rules

1. **The mesh is conforming and checked once**, when it is built, so later stages need no checks. It has one
   element type (all Tet4 or all Tet10), and every element has exactly one region. A surface triangle is stored as
   the element face it lies on, two for an internal surface; normals come from the element, never from the file.
   Regions share nodes, so perfect bonding needs nothing. An interface with finite conductance or stiffness is made by
   duplicating nodes along a named internal surface. Displacement stays continuous unless the elastic model has a stiffness for the surface. Its unknowns are then those of a mesh split at such surfaces alone (`Mesh::joined_nodes`), wherever else the mesh is split. Coincident nodes
   that are not shared are an error, because an unmerged assembly would act as an insulating crack. Parts that
   touch or overlap without coincident nodes are not recognized. Surfaces whose triangles do not match are tied by name (`Mesh::with_ties`), never by proximity alone. If a distance can be a gap or the sagitta of a coarse chord, `max_gap` must decide: every rule that guessed from angles or neighbours failed on some shape;
   a tie moves the dependent nodes once to close gaps, so the mesh holds the final coordinates and physics sees only weights.
2. **Global matrices are symmetric positive definite.** Constraints are eliminated, never penalized or enforced with
   multipliers. Ties use the mortar method with continuous linear multipliers at the vertices and local ones at the edges (`book/src/ties.md`): joining nodes to faces fails the patch test,
   biorthogonal functions for all nodes of a quadratic triangle contain only constants, which costs half an order in the flux, and multipliers at the vertices alone make thin bonds several percent too soft. Nearly incompressible regions use the 3D Crouzeix-Raviart element (quadratic plus face and cell bubbles,
   discontinuous linear pressure), with pressure and cell bubble condensed out. The simpler quadratic / constant-pressure
   element (B-bar) is unstable in 3D; do not use it (`book/src/incompressibility.md`). Elements of other regions carry the
   bubbles of the faces they share with such a region and need a rule of degree 3 or more. One Cholesky or CG path
   then serves all physics. Only the derivatives of a conductivity that depends on temperature and of radiation between surfaces are unsymmetric. They are never assembled: GMRES applies it, with
   the factorization of its symmetric part as the preconditioner (`book/src/heat-conduction.md`).
3. **Physics never names a solver.** `linsolve` offers a trait with separate analyse, factorize and solve steps, so
   time stepping and Newton iterations reuse work. A factorization owns its matrix, so that every solve can check the
   true residual; copies of a matrix share its pattern. The solver receives a problem description, not a bare matrix: the
   matrix, a map from each unknown to (entity, component) and entity coordinates. For multigrid, `Structure` also
   tells which entities are mid-edge nodes, with their two ends, and along which axes the unknowns of held nodes point; rigid-body modes follow from that. At ties it also names the nodes that a middle follows instead, and the unknowns to solve together. A block size
   alone is not enough, because a roller support removes one component of a node. Entities are nodes or faces: the nearly
   incompressible element has unknowns on faces. Every solve returns the
   backward error; not converging is an error.
4. **Thermal strain uses the full quadratic temperature at the four stiffness points** of Tet10. Interpolating linearly from
   the corners looks more consistent but costs one order of displacement accuracy and biases expansion. Report stress at
   those points or extrapolated linearly from them, never evaluated directly at nodes. CalculiX `C3D10` does the same;
   its `C3D10T` uses the linear variant, so never compare with `C3D10T`.
5. **Supports are checked** geometrically for each connected part (joined by faces; a common edge is a hinge) before factorizing. Free rigid-body modes are reported by
   name ("free rotation about x"). Joints without tangential stiffness count by what the facets resist beyond the angles between them, because a faceted ball in its cavity would otherwise hold or not depending on the mesh. A failed factorization is not a reliable test, since rounding can hide a zero pivot. Supports of a free assembly are 3-2-1 so that they add no stress. A body without supports is a mode of its own (`Elastostatics::unsupported`, inertia relief), never a
   fallback when supports are missing.
   For conduction, every part joined by faces needs a prescribed temperature, convection, or an interface or a view to a part that has it.
   As a second line of defence, the solver rejects pivots at rounding level.
   Heat conduction is solved relative to a temperature close to the solution, not to absolute zero, so that rounding follows the temperature differences.
6. **Assembly is parallel and deterministic**: the same input gives bitwise equal matrices for any thread count. Elements that
   follow each other fill neighbouring rows, so threads get small blocks of rows one by one; a few large pieces leave most threads idle.
   Solutions may differ in the last digits, because faer's parallel kernels sum in a different order.
7. **Invalid input gives a typed error** naming the region, surface or element. Leaving a table of a property is such an error too. Only an excess of 0.025 % of the absolute temperature, which calculated temperatures can have, takes the value at the end.
8. **Heat is stored as enthalpy**, with exact integrals of the tables. `c(T) ΔT` would lose heat in every step in which `c` varies (`book/src/time-integration.md`).

## Linear solvers

Measured with faer 0.24 on Tet10 elasticity, Apple M4 Pro:

| Model | DoF | Ordering | Factor size | Factorization |
|---|---|---|---|---|
| Cube (worst case) | 202k | faer AMD | 4.6 GB | 11.5 s |
| Cube | 202k | nested dissection | 2.3 GB | 4.2 s |
| Plate 8:8:1 | 217k | nested dissection | 1.5 GB | 2.5 s |
| Cube | 986k | nested dissection | 20.6 GB (predicted) | not feasible on 24 GB |

- **Sparse Cholesky is the default** up to a few hundred thousand DoF. A solve takes about 0.2 s once factorized, which
  suits transient runs.
- **Nested dissection from node coordinates** (`linsolve/dissection.rs`): the best of all cuts along the three axes, then single exchanges that
  smooth the separator. On unstructured assemblies it is as good as multilevel graph partitioning (`feral-metis`), which would be another
  dependency, and the smoothing is what makes it so. Hill climbing would gain another 1 %. AMD wins for wires, coils and strips a few
  cells thick, up to twice, so it is tried too if the predicted factor is below 300 MB.
  Orders entities, then expands to unknowns.
- **Decide by predicted factor size**, which the symbolic step gives before numeric work, not by the number of unknowns.
- **faer details**: supernodes are factorized one after another (only dense kernels are parallel), pivot indices in errors refer
  to the permuted matrix (counted from one for simplicial, from zero for supernodal factors), and its built-in CG has no iteration limit by default.
- **CG with block-Jacobi is not a general fallback.** It needed 1200 iterations on the cube and did not converge on the
  plate within 2100 (relative residual 0.17). On a smaller plate held at one end, with 112k DoF, it took 2500.
- **Multigrid for large elasticity** (`linsolve/multigrid`): Tet10 → Tet4 on the same mesh → smoothed aggregation with rigid-body modes →
  Cholesky at 3000 unknowns, 17 to 18 iterations from 50k to 970k DoF. The strength threshold must fall from level to level, or coarse levels
  become dense. Coarse matrices need exact symmetry: where a stiff part moves rigidly in a soft one, rounding makes their triangles differ. At ties, middles of edges must follow the face opposite and not their own ends, and the nodes opposite need a common
  sparse factorization with the edges that keep an unknown: without it, up to 1523 instead of 23 iterations if the dependent side is much stiffer. Flat elements in
  freely bending parts (10:1: 290 iterations) and nearly incompressible regions (ν 0.4999: 820) belong to the direct solver.
  `Automatic` uses multigrid above a predicted factor of 2 GB, and of 8 GB if there are bubble unknowns.
- **A small residual does not prove that a part is held.** `check_held` estimates the change by rounding, once per factorization, for an arbitrary load: the real one can hide a loose part. Pivots and coarse
  levels miss hinges, whose motion involves many nodes. A fixed limit for `xᵀKx / xᵀDx` does not work: it falls with refinement while the sensitivity stays the same, so it refused valid slender beams.
- **For conduction, CG with diagonal scaling is enough**: incomplete Cholesky saves iterations but no time, since its triangular solves are serial. `Automatic` picks it above a
  predicted factor of 2 GB. Flat elements slow it down. Flat parts have small factors and stay direct, but a compact model
  with a thin conducting layer can exceed the limit and need many iterations; `--solver direct` is the way out.
- **Only final solutions need a limit on the smallest eigenvalue.** A Newton correction may be 10 % wrong, and radiation at a
  few kelvin has tangents that a limit strict enough for linear problems would reject. Hence `solve_correction`.

## Dependencies

Pure Rust and permissive licences, enforced by `deny.toml` for everything compiled on the listed targets. `faer` for sparse Cholesky
(without default features, with `std`, `rayon` and `sparse-linalg`: the default `npy` feature pulls in a C compiler), `rayon` for parallelism, `serde`
with `toml` for manifests and `serde_json` for reports, `thiserror` for error types. Gmsh and CalculiX (both GPL) are separate programs used only to produce reference data.

The Python package adds `pyo3`, `numpy` and `pythonize`, which its macros and conversions need; they compile under `unsafe_code = "forbid"`.

The `.msh` reader is our own: `mshio` ignores physical group names, which are the only link between mesh and problem, and gives
no line numbers.

## Python package

- **One description.** The dataclasses become a dictionary with the entries of a problem file, which `Problem::from_description` reads. Names, units and checks therefore cannot differ from those of files.
  `thermo-fem-io` reads it through `toml::Value`, whose errors name the entry; those of most other formats only give a position.
- **Scalar results come from `Report`**, arrays from the native module. A new entry in the report reaches `Result.report` without any change.
- **No object keeps a factorization between calls**: the solvers borrow the mesh, and holding both in one Python object would take `unsafe` or a further dependency. `solve_all` shares it between load cases.
- Tests use the installed wheel, not the source folder. `just python-check` runs the linters and type checkers in strict mode.

## Releases

Pushing a tag `v<version>` starts `.github/workflows/release.yml`. It builds and tests the wheels of the Python package, then publishes `thermo-fem`, `thermo-fem-io` and `thermo-fem-cli` to crates.io and the Python package to PyPI, which cannot be undone. Release when a significant batch has gathered, not after each PR.

1. Review the public interface (`rust-api-revision`). In a PR, give "Unreleased" in `CHANGELOG.md` the version and date, and raise `version` in the root `Cargo.toml` at `[workspace.package]`, and for `thermo-fem` and `thermo-fem-io` at `[workspace.dependencies]`. Run `just package`.
2. After the merge, wait for CI on `main`, then tag that commit and push the tag. The workflow stops if the tag differs from the version or if CI has not passed for the commit.
3. Install the published program and the Python package, and solve an example with each.

There is no stored token: crates.io and PyPI trust this repository, the workflow `release.yml`, and the environments `release` and `pypi`. crates.io accepts only packages that exist already, so the first version of a new one is published by hand, and its name then added to the workflow.

Wheels (`.github/workflows/python-wheels.yml`) for Linux and macOS are linked with Zig on Linux, because there are few macOS runners; those for Windows are built there. Every platform has three: one for the stable interface of Python, which serves all versions from 3.11, one for its successor, which serves all from 3.15, also without the global lock, and one for free-threaded 3.14, which has neither. Each is tested on its platform with the oldest and newest Python. Pull requests that change the packaging or the dependencies do the same, except on macOS: start the workflow by hand before a release, so that the tag does not meet a surprise there. Wheels contain the licences of the compiled packages (`scripts/third_party_licences.py`).

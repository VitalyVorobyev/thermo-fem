# Changelog

All packages share one version, on crates.io and PyPI. In 0.x releases, the interface and the file formats can change with the second number.

## Unreleased

### Added

- Joints that give way: `ElasticModel::joints`, `[joints]` in problem files and `Model.joints` in Python give a surface between two parts a stiffness along its normal and across it, for soft glue or parts that slide on each other. `ForceBalance::joints` and the report have the force through each. Parts that can slide or turn on joints without tangential stiffness are an error, also on curved seats (`ElasticError::CurvedSeat`).

### Changed

- `ElasticModel` has the further field `joints`. A literal that lists all fields needs it, or ends with `..Default::default()`.

## 0.4.0 (2027-01-02)

### Added

- A Python package with the same capabilities as the command line: `pip install thermo-fem`. It takes and returns NumPy arrays, has complete type annotations, and converts results to PyVista. Wheels exist for Linux, macOS and Windows, from Python 3.11, also free-threaded.
- A demo in the book that calculates in the browser. The library compiles for `wasm32-unknown-unknown`, where it uses one thread.
- `SurfaceView::closest` finds the point of a surface closest to a position, and `SurfaceView::weights` gives the nodes and weights of a value there.
- `Problem::from_description` reads a problem from other formats than TOML, such as JSON, and `Problem::build_mesh` takes its mesh from memory instead of files.

## 0.3.0 (2027-01-02)

### Added

- Surfaces can exchange radiation with each other, with reflection and shadows, in closed and open enclosures: `ConductionModel::enclosures`, and `[enclosures]` in problem files. The report describes what the surfaces of each enclosure see. The linear response includes it.
- `enclosure::ViewFactors` calculates how much radiation goes from one surface to another, past everything between them.
- `Elastostatics::unsupported` and `inertia_relief = true` in problem files calculate bodies without supports, whose inertia balances the loads. `Displacement::acceleration` and the report have their acceleration.
- `Problem::elastostatics` prepares the deformation of a problem file.

### Changed

- `ConductionModel` has the further field `enclosures`. A literal that lists all fields needs it, or ends with `..Default::default()`.

## 0.2.0 (2027-01-01)

### Added

- `Automatic` also solves elastic problems: directly if the factor needs less than 2 GB, or 8 GB with nearly incompressible regions, and otherwise with multigrid.
- `Elastostatics::solver_name`.
- `Mesh::with_ties` connects surfaces whose triangles do not match, for heat conduction and elasticity, so that parts can be meshed one by one. `ForceBalance::ties` has the forces.
- Transients can start from temperatures by node, such as an earlier result: `TransientConduction::solve` and its variants take an `InitialTemperature`, into which a `Value` and a slice convert.
- Problem files can have a list of meshes and a section `[ties]`, and the report describes each tie. From Rust, `read_msh_data` and `MeshData::join` put parts together.
- Conductivity, heat capacity, elasticity and thermal expansion can depend on temperature: `Conductivity::table`, `HeatCapacity::table`, `Elasticity::table`, `Expansion::table`, and lists of temperatures and values in problem files.

### Changed

- The program no longer solves every deformation directly. Large models take the automatic choice, which needs far less memory. It is slower for large plates of flat cells; `--solver direct` gives the previous behaviour.
- `--solver` applies to temperature and deformation.
- `Problem::read_mesh` replaces `read_msh` followed by `Problem::prepare_mesh`, which remains for meshes that do not come from a file. `Problem::meshes` replaces `Problem::mesh`.
- `TransientConduction::new` and `thermo_fem_io::Transient` hold a `HeatCapacity` for each region instead of a number. `HeatCapacity::constant` converts one.
- `Conductivity::tensor`, `Expansion::tensor` and `Elasticity::matrix` need a temperature and return nothing outside a table. These types are no longer `Copy`.
- `Multigrid` takes up to 10 000 iterations by default instead of 1000, which was too few for plates of very flat cells.

## 0.1.0 (2027-01-01)

First release.

- Gmsh meshes (`.msh` 4.1) of linear or quadratic tetrahedra, problem files in TOML, results in VTU and CSV.
- Steady and transient heat conduction with convection, radiation to the surroundings, heat sources and joints with a conductance.
- Linear elasticity with thermal expansion, mechanical loads, supports in any direction, nearly incompressible materials and smooth stress at the nodes.
- Values on surfaces: temperature, displacement, normals, and the rigid motion closest to a displacement.
- Sparse Cholesky factorization, conjugate gradients, and multigrid for elastic problems with a million unknowns.
- The program `thermo-fem`, which solves a problem file.

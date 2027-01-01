# Changelog

All three packages share one version. In 0.x releases, the interface and the file formats can change with the second number.

## Unreleased

### Added

- `Automatic` also solves elastic problems: directly if the factor needs less than 2 GB, or 8 GB with nearly incompressible regions, and otherwise with multigrid.
- `Elastostatics::solver_name`.
- Conductivity and heat capacity can depend on temperature: `Conductivity::table`, `HeatCapacity::table`.

### Changed

- The program no longer solves every deformation directly. Large models take the automatic choice, which needs far less memory. It is slower for large plates of flat cells; `--solver direct` gives the previous behaviour.
- `--solver` applies to temperature and deformation.
- `TransientConduction::new` and `thermo_fem_io::Transient` hold a `HeatCapacity` for each region instead of a number. `HeatCapacity::constant` converts one.
- `Conductivity::tensor` needs a temperature and returns nothing outside a table. `Conductivity` is no longer `Copy`.
- `Multigrid` takes up to 10 000 iterations by default instead of 1000, which was too few for plates of very flat cells.

## 0.1.0 (2027-01-01)

First release.

- Gmsh meshes (`.msh` 4.1) of linear or quadratic tetrahedra, problem files in TOML, results in VTU and CSV.
- Steady and transient heat conduction with convection, radiation to the surroundings, heat sources and joints with a conductance.
- Linear elasticity with thermal expansion, mechanical loads, supports in any direction, nearly incompressible materials and smooth stress at the nodes.
- Values on surfaces: temperature, displacement, normals, and the rigid motion closest to a displacement.
- Sparse Cholesky factorization, conjugate gradients, and multigrid for elastic problems with a million unknowns.
- The program `thermo-fem`, which solves a problem file.

# thermo-fem

A Rust finite element library for **heat conduction** and **linear thermo-elasticity**, made for precision mechanical and
optical assemblies: compute the temperature field, then the deformation it causes.

> **Status:** early development. Steady and transient heat conduction can be solved from Rust or on the command line; thermo-elasticity is not available yet. See
> [Capabilities](https://vitalyvorobyev.github.io/thermo-fem/capabilities.html) for the current state.

## Goals

- **Embeddable.** A library with a small interface, permissive licence, and no C or Fortran toolchain.
- **Verified.** Every feature is tested against exact solutions, published benchmarks or CalculiX.
- **Accurate in bending.** Optical housings fail by warping, not by uniform expansion. Quadratic tetrahedra (Tet10) are the
  standard element.
- **Ready for optical analysis.** Results can be evaluated on named surfaces, as structural-thermal-optical performance (STOP)
  analysis needs.

## Scope

The library reads [Gmsh](https://gmsh.info) meshes and solves conduction first, then elasticity with the resulting thermal
strain. It does not mesh geometry, read CAD files, or simulate contact mechanics, plasticity or fluid flow. Meshes of adjacent
parts must match at their interface.

## Documentation

The [book](https://vitalyvorobyev.github.io/thermo-fem/) covers theory, algorithms, literature and benchmarks, and compares
the project with related software.

## Development

Requires Rust, [just](https://just.systems) and, for reference data, [pixi](https://pixi.sh).

```sh
just tools    # install pinned documentation and reference tools
just verify   # checks, tests and book
just parity   # compare reference data with CalculiX
```

## License

[MIT](LICENSE)

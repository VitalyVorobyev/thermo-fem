# Capabilities

This page lists what the current version can do. The theory chapters explain the methods the library is designed
around and the reasons for choosing them; a method is available only if it appears here.

| Area | Available |
|---|---|
| Mesh input | None yet |
| Heat conduction | None yet |
| Thermo-elasticity | None yet |
| Result output | None yet |

The library is in early development and has no stable release. Its interface will change.

## Verified so far

The reference tool chain (Gmsh and CalculiX) that the library will be compared with reproduces the exact solution of
a [freely expanding block](benchmarks.md#freely-expanding-block).

## Outside the scope

- CAD import and mesh generation. Use [Gmsh](https://gmsh.info) or another mesher.
- Contact, friction, bolt preload, plasticity and large deformation.
- Fluid flow. Convection enters through film coefficients.
- Two-way coupling. Deformation does not change the heat conduction problem.
- Meshes that do not match at part interfaces.

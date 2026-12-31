# Capabilities

This page lists what the current version can do. The theory chapters explain the methods the library is designed
around and the reasons for choosing them; a method is available only if it appears here.

| Area | Available |
|---|---|
| Mesh input | Gmsh `.msh` 4.1, ASCII and binary, see [below](#mesh-files) |
| Heat conduction | None yet |
| Thermo-elasticity | None yet |
| Result output | VTU files with node and element fields; nodal values as CSV, see [below](#result-files) |

The library is in early development and has no stable release. Its interface will change.

## Mesh files

Meshes consist of linear (Tet4) or quadratic (Tet10) tetrahedra, not both, with coordinates in metres. In Gmsh, save them with
`-format msh41`. Physical groups give the parts of the model their names:

| Physical group | Becomes |
|---|---|
| Volume | Region with one material. Every meshed volume needs exactly one |
| Surface | Surface for boundary conditions, on the boundary or inside the body |
| Curve, point | Set of nodes, for example for supports |

Neighbouring parts must share their nodes, which in Gmsh takes `BooleanFragments` or `Coherence`. The mesh is checked when it is read.
Reported with their line, tag or name are:

- inverted, flat or folded elements, and neighbours that overlap at a common face;
- unconnected nodes at the same place;
- volumes without a physical group or without elements, and unnamed or empty groups;
- damaged files.

Two parts that touch or overlap without any common node positions are *not* detected and stay unconnected.

## Result files

**VTU** files hold the mesh and any number of scalar and vector fields in double precision, for ParaView and other programs based on VTK.
They also contain the tags of the mesh file (`node`, `element`) and the number of each element's region (`region`, counted from 0).

**CSV** files with one row per node serve to compare results between programs. The columns are
`time,node,x,y,z,T,ux,uy,uz,case,region`, in SI units with absolute temperatures. `node` is the tag in the mesh file, and values that were not
computed stay empty.

## Verified so far

The reference tool chain (Gmsh and CalculiX) that the library will be compared with reproduces the exact solution of
a [freely expanding block](benchmarks.md#freely-expanding-block).

Volumes, surface areas and normals of generated and Gmsh meshes agree with exact geometry to rounding error. On a ball with curved
quadratic elements, volume and area converge with the fourth power of the element size, as theory predicts.

VTU files are read back with [meshio](https://github.com/nschloe/meshio), which must return the same coordinates, elements and fields bit for bit.

## Outside the scope

- CAD import and mesh generation. Use [Gmsh](https://gmsh.info) or another mesher.
- Contact, friction, bolt preload, plasticity and large deformation.
- Fluid flow. Convection enters through film coefficients.
- Two-way coupling. Deformation does not change the heat conduction problem.
- Meshes that do not match at part interfaces.

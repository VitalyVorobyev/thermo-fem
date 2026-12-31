# Introduction

Precision optical and mechanical assemblies rarely fail by breaking. They fail because a housing warps by a few
micrometres when its electronics warm up. Predicting this takes two steps: compute the temperature field, then the
deformation it causes. `thermo-fem` is a Rust library for these two steps.

It aims to be

- **embeddable**: a library first, with a small interface and no C or Fortran toolchain;
- **verified**: every feature is tested against exact solutions, published benchmarks or
  [CalculiX](http://www.calculix.de/) {{#cite dhondt2004finite}};
- **accurate in bending**: quadratic tetrahedra are the standard element;
- **ready for optics**: results can be evaluated on named surfaces with the element's own shape functions, as
  [optical post-processing](optics.md) needs.

See [Capabilities](capabilities.md) for what works today. This book explains the methods, why they were chosen, and
which publications they rest on. Statements with a citation come from the cited source; the rest is standard finite
element theory or our own reasoning, and is marked where the difference matters.

## Related software

Many mature solvers cover this physics. Choose one of them if it fits.

| Software | Licence | Notes |
|---|---|---|
| CalculiX {{#cite dhondt2004finite}} | GPL | Complete structural and thermal solver with Abaqus-style input. Our reference |
| Elmer, code_aster | GPL family | Large multiphysics and mechanics packages |
| DOLFINx / FEniCSx {{#cite baratta2023dolfinx}} | LGPL | Equations written in a form language; C++ and Python |
| MFEM {{#cite anderson2021mfem}} | BSD | Scalable high-order library in C++ |
| FieldCraft | MIT / Apache-2.0 | Pure-Rust CAE application with meshing, structural, thermal and flow analysis |
| fenris {{#cite longva2020higher}} | MIT / Apache-2.0 | Rust element and assembly library from graphics research; last release in 2023 |

`thermo-fem` is neither the first nor the broadest of these. It is meant for programs that need thermo-elastic results
in-process, under a permissive licence, and with attention to what precision assemblies depend on: finite interface
conductance, stress-free kinematic supports, and thin elastomer bonds.

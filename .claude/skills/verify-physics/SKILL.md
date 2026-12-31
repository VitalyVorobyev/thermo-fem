---
name: verify-physics
description: How to add verification to thermo-fem - patch tests, manufactured solutions with convergence orders, NAFEMS benchmarks and CalculiX parity cases. Use when writing or changing tests for elements, physics, boundary conditions or solvers, when adding a case under validation/, or when a parity or convergence test fails.
---

# Verify physics

Norms, tolerances and tiers are defined in `docs/VERIFICATION.md`. Pick the strongest test that applies:

| Question | Test |
|---|---|
| Is the element consistent? | Patch test on a distorted mesh: exact to solver precision |
| Is the discretization right? | Manufactured solution, observed order on 3 or more refinements |
| Is the boundary term right? | Exact solution dominated by that term |
| Are the pieces assembled into the right problem? | NAFEMS benchmark |
| Does it hold on realistic geometry? | CalculiX parity |

## Manufactured solutions

1. Choose a smooth field *outside* the finite element space (e.g. products of sines); a quadratic is exact for Tet10
   and shows no order. Avoid symmetry that hides sign errors. Make each term contribute.
2. Derive source and boundary data by hand or symbolically, and put the derivation in the test's doc comment.
3. Use unstructured or perturbed meshes. Measure the L2 error with quadrature at least two degrees higher than
   the element's.
4. Assert that the observed order on the finest pair is within 0.15 of theory, and not only that the error is small.

## NAFEMS

Take geometry, data and target from the book's benchmark page and its cited source. Test at two mesh densities;
the finer must meet the tolerance and be closer to the target.

## CalculiX parity

1. Create `validation/cases/<name>/mesh.geo` (metres, physical groups for every region and surface) and `job.inp`.
   Copy the structure of `free_gradient_block`. `@FACES group, F{n}, ...` applies face loads to a surface group.
2. Request `*NODE OUTPUT` and `*ELEMENT OUTPUT`. The `FILE` variants switch the result to 6-digit ASCII.
3. `just parity-update <name>`, inspect `validation/out/<name>/ccx.log`, and commit `reference/<name>`.
4. Where an exact solution exists, also check the reference itself in `validation/tests/reference_data.rs`.
5. Compare on the committed mesh, node by node, by node tag. Interface conductance has no direct counterpart: model it in
   CalculiX as a thin meshed layer of conductivity `h_c t`, and compare away from the layer.

## If parity fails

Refine the mesh. If the difference shrinks with refinement, the two codes discretize differently (quadrature, thermal
strain interpolation); find which and document it. If it does not shrink, one of them solves a different problem.

# Nearly incompressible materials

Silicone and other elastomer bonds barely change volume: their Poisson's ratio lies just below ½. In [optical mounts](optics.md#elastomer-bonds) such
bonds are thin and decide how much stress reaches the optic.

## Locking

As $\nu \to \tfrac12$, the parameter $\lambda = 2\mu\nu/(1-2\nu)$ grows without bound and forces every element to keep its volume. Standard elements have too few free
motions left to deform correctly under this constraint. They lock: the result is far too stiff {{#cite babuska1992locking}}.

We compared elements on a bonded layer ten times as wide as thick between rigid faces, with one layer of cells through the thickness. The table shows the apparent
stiffness divided by Young's modulus.

| ν | Converged | Standard Tet10 | Crouzeix–Raviart |
|---|---|---|---|
| 0.49 | 7.5 | 9.0 | 7.7 |
| 0.499 | 13.6 | 45.8 | 14.3 |
| 0.4999 | 15.0 | 378 | 15.7 |

A standard Tet10 mesh with one element across a silicone bond is therefore unusable, even though the result looks plausible.

## Choosing an element

The remedy is to interpolate the pressure separately in a space $Q$ and to use only the projection of the volume change onto it:

$$ a(\mathbf u, \mathbf v) = \int 2\mu\, \boldsymbol\varepsilon(\mathbf u) : \boldsymbol\varepsilon(\mathbf v) \,dV
+ \int \lambda\, (\Pi_Q \nabla\!\cdot\!\mathbf u)\, (\Pi_Q \nabla\!\cdot\!\mathbf v) \,dV . $$

If $Q$ is discontinuous between elements, pressure can be eliminated within each element, and the global matrix stays symmetric positive definite. This alone does not make
the element accurate. The pair of displacement and pressure must also satisfy the inf-sup condition; otherwise pressure oscillates or some locking
remains.

| Displacement / pressure | Inf-sup stable in 3D | Eliminated per element |
|---|---|---|
| Quadratic / constant (mean dilatation, B-bar, {{#cite hughes1980generalization}}) | **no** {{#cite diening2021fortin}} | yes |
| Quadratic / linear discontinuous | **no**, fails on certain meshes {{#cite sauter2022infsup}} | yes |
| Quadratic with face and cell bubbles / linear discontinuous {{#cite crouzeix1973conforming}} | yes | yes |
| Quadratic / linear continuous (Taylor–Hood) | yes, with mild mesh conditions {{#cite boffi1997three}} | no, indefinite system |

The first row deserves attention. The pair is stable and popular in two dimensions, and similar elements are used in commercial codes. In three dimensions there is
an explicit counterexample with eight tetrahedra {{#cite diening2021fortin}}. The reason is that quadratic displacement has no unknown that controls the
flow through a single face.

The design uses the third row, the element of Crouzeix and Raviart. It adds one cubic bubble per face and one quartic bubble per cell to the quadratic
displacement. It is stable, second-order accurate in strain, and keeps the global matrix positive definite. Face bubbles are shared between neighbours and add unknowns,
about 2.5 times as many in total as standard Tet10, but only within the regions that need them.

## Using it

- Select the formulation per material region. We recommend it above $\nu \approx 0.45$.
- Give the bulk modulus if it is known. A Poisson's ratio rounded from 0.4995 to 0.49 changes the stiffness of a thin bond substantially.
- The condition number still grows with $\lambda/\mu$. Direct solvers cope well; iterative solvers slow down.

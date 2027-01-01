# Nearly incompressible materials

Silicone and other elastomer bonds barely change volume: their Poisson's ratio lies just below ½. In [optical mounts](optics.md#elastomer-bonds) such
bonds are thin and decide how much stress reaches the optic.

## Locking

As $\nu \to \tfrac12$, the parameter $\lambda = 2\mu\nu/(1-2\nu)$ grows without bound and forces every element to keep its volume. Standard elements have too few free
motions left to deform correctly under this constraint. They lock: the result is far too stiff {{#cite babuska1992locking}}.

We compared elements on a square bonded layer ten times as wide as thick between rigid faces, with 10 × 10 cells of six tetrahedra and one layer of cells through the thickness. The table shows the apparent
stiffness, mean stress divided by mean strain, in multiples of Young's modulus. The converged values come from a separate program with elements of higher order.

| ν | Converged | Standard Tet10 | Crouzeix–Raviart |
|---|---|---|---|
| 0.49 | 7.39 | 9.00 | 7.71 |
| 0.499 | 13.45 | 45.8 | 14.25 |
| 0.4999 | 14.76 | 378 | 15.69 |

A standard Tet10 mesh with one element across a silicone bond is therefore unusable, even though the result looks plausible.

## Choosing an element

The remedy is to interpolate the pressure separately in a space $Q$ and to use only the projection $\Pi_Q$ of the volume change onto it. The strain

$$ \bar{\boldsymbol\varepsilon}(\mathbf u) = \boldsymbol\varepsilon(\mathbf u)
+ \tfrac13 \left( \Pi_Q \nabla\!\cdot\!\mathbf u - \nabla\!\cdot\!\mathbf u \right) \mathbf I $$

then takes the place of $\boldsymbol\varepsilon$ in the energy $\tfrac12 \int \bar{\boldsymbol\varepsilon} : \mathbf D \bar{\boldsymbol\varepsilon} \,dV$ {{#cite hughes1980generalization}}.
This form works for any elasticity $\mathbf D$, also an orthotropic one.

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

`thermo-fem` uses the third row, the element of Crouzeix and Raviart. It adds one cubic bubble per face and one quartic bubble per cell to the quadratic
displacement. It is stable, second-order accurate in strain, and keeps the global matrix positive definite. Face bubbles are shared between neighbours and add unknowns,
about 2.5 times as many in total as standard Tet10, but only within the regions that need them.

With barycentric coordinates $L_i$, the bubbles are $27 L_i L_j L_k$ for a face and $256 L_0 L_1 L_2 L_3$ for the cell. Their details are:

- $Q$ contains the functions that are linear in the element, and $\Pi_Q$ is the projection with the smallest mean square error.
- The bubble of the cell touches no other element and is eliminated from each element before assembly.
- An element of another region keeps its standard formulation, but gets the bubbles of the faces it shares with a nearly incompressible one. Otherwise displacement would not be continuous.
- The volume change by [thermal expansion](thermo-elasticity.md#interpolation-of-the-thermal-strain) is projected in the same way, so that free expansion stays free of stress.
- On a supported surface, the bubbles are held in the same directions as the nodes. A support on a set of nodes does not hold them. Where the given displacement depends on position, they make it exact at the centre of each face.
- Loads act on the bubbles too. Forces on supports follow from the nodes alone, because the shape functions of the nodes already add up to one.

- The element matrices are integrated with 14 points. For elements with straight edges, this is exact up to the product of the cell bubble with itself, which comes out 7 % too large. That does not change the order of accuracy.

## Using it

- Hold faces by surfaces, not by sets of nodes. Between held nodes the material could flow through the faces, and a thin bond would be several times too soft: 1.9 instead of 14.25 in the table above at $\nu = 0.499$.
- Select the formulation per region, which must consist of quadratic elements. We recommend it above $\nu \approx 0.45$.
- Give the bulk modulus $K$ instead of Poisson's ratio if it is known. With Young's modulus, $\nu = \tfrac12 - E / (6K)$. A Poisson's ratio rounded from 0.4995 to 0.49 changes the stiffness of a thin bond substantially.
- Prescribe the displacement of the whole surface of a region only if it keeps the volume. Any error in the volume, also from values given between the nodes, is multiplied by the bulk modulus and becomes pressure.
- The condition number still grows with $K/\mu$, and with the slenderness of the body. The direct solver copes with $K/\mu = 10^{11}$ in a block, but only $10^5$ or less in a bar 100 times longer than high. Beyond its limit it reports that the matrix is
  not positive definite, or that rounding could change the solution. For example, $E$ = 2 MPa with $K$ = 1 GPa gives $K/\mu = 1500$. In such a bar, the forces on supports already have an error of $2 \cdot 10^{-4}$ of the load at $10^4$, while the deflection is accurate. Iterative solvers slow down.

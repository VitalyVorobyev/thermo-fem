# Elements and quadrature

## Why quadratic tetrahedra

Tetrahedra can fill any shape automatically, which is why most meshes of real parts consist of them. The linear element Tet4 has constant
strain. In bending, strain varies linearly through the thickness, and Tet4 can follow this only with many small elements; coarse meshes
are far too stiff. The quadratic element Tet10 has linear strain and represents pure bending exactly on straight-sided elements.

In a large comparison on several elliptic problems, including loaded beams, linear tetrahedra were the least efficient choice throughout, while quadratic
tetrahedra were generally more efficient than linear tetrahedra and than linear or quadratic hexahedra {{#cite schneider2022large}}. An earlier
structural study also found quadratic tetrahedra equivalent to linear hexahedra {{#cite cifuentes1992performance}}. Tet10 is therefore the standard
element here. Tet4 serves for conduction and quick checks.

For smooth solutions, quadratic elements converge with the cube of the element size in displacement and temperature, and with its square in
gradients {{#cite ciarlet1972interpolation}}. Re-entrant corners and the edges of bonded interfaces limit the rate for any element.

## Curved boundaries

Mid-edge nodes may lie on the true surface, which gives curved elements. The convergence order is kept as long as they move away from the edge
midpoint only by an amount of order $h^2$ {{#cite ciarlet1972combined}}, and general constructions with optimal order exist
{{#cite lenoir1986optimal}}. Too much curvature can turn an element inside out, so the determinant of the element mapping must be positive
everywhere. `thermo-fem` checks this for the whole element, not only at its nodes.

## Quadrature

Integrals are evaluated with rules that have only positive weights and interior points. Such rules are published up to high degree
{{#cite zhang2009set}} {{#cite witherden2015identification}}. The classic tables {{#cite keast1986moderate}} {{#cite dunavant1985high}} contain some rules
with negative weights.

| Integral | Rule | Degree |
|---|---|---|
| Tet10 stiffness and conductivity | 4 points | 2 |
| Tet10 heat capacity, body loads on curved elements | 14 points | 5 |
| Tri6 pressure, flux, convection, radiation | 7 points | 5 |

Four points integrate the stiffness of a straight Tet10 exactly and give it full rank: 24 for elasticity and 9 for conduction, which leaves only
rigid motion or constant temperature free. On curved elements, the integrand is a rational function that no rule integrates exactly; degree 2 is enough to
keep the convergence order {{#cite ciarlet1972combined}}.

The same four points would give the heat capacity matrix a rank of 4 instead of 10. CalculiX does this, so small differences in transient
results on coarse meshes are expected.

### Loads that look wrong

A uniform volume load on a Tet10 gives each corner $-V/20$ and each mid-edge node $+V/5$. A uniform load on a flat Tri6 gives the corners nothing and
each mid-edge node a third. These values are correct: they do the same work as the distributed load for every quadratic displacement.

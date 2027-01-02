# Thermo-elasticity

## Discrete problem

With the strain-displacement matrix $\mathbf B$ and the elasticity matrix $\mathbf D$, the
[weak form](governing-equations.md#linear-thermo-elasticity) becomes $\mathbf K \mathbf u = \mathbf f$ with

$$ \mathbf K = \int_\Omega \mathbf B^T \mathbf D \mathbf B \,dV, \qquad
\mathbf f_{th} = \int_\Omega \mathbf B^T \mathbf D\, \boldsymbol\alpha\, (T - T_0) \,dV , $$

plus the usual terms for body force and traction. Orthotropic elasticity and expansion are given in material axes and rotated to global axes.

$\mathbf K$ is integrated with one point in Tet4 and four points in Tet10, which is exact for elements with straight edges and constant $\mathbf D$. Regions of [nearly incompressible materials](incompressibility.md) can use
an element of their own. It and its neighbours are integrated with 14 points, which is not exact but [accurate enough](incompressibility.md#choosing-an-element). A pressure acts along the normal at each integration point of the surface, so that it stays normal
to curved faces. The load does not follow the deformation.

Orthotropic constants must give every deformation a positive energy, otherwise $\mathbf K$ is not positive definite. With $\nu_{ij}$ as in the compliance $-\nu_{ij} / E_i$, this requires $\nu_{ij}^2 < E_i / E_j$ for each pair, and for all together

$$ 1 - \nu_{12}^2 \frac{E_2}{E_1} - \nu_{13}^2 \frac{E_3}{E_1} - \nu_{23}^2 \frac{E_3}{E_2} - 2\, \nu_{12} \nu_{13} \nu_{23} \frac{E_3}{E_1} > 0 . $$

Constants from different sources can violate this, and are rejected.

$T_0$ is the temperature at which the assembly is free of stress, often that of curing or assembly. It can differ between
materials, for example when an adhesive cures at a raised temperature.

## Interpolation of the thermal strain

Quadratic displacement gives linear strain, but a quadratic temperature field gives a quadratic thermal strain. The displacement cannot follow the
quadratic part, which remains as stress that oscillates within each element. Such inconsistent interpolation of coupled strain fields is a known source of
self-equilibrating stress oscillations {{#cite prathap1987field}}, and thermal stress is a case of it {{#cite prathap1995consistent}}.

Two treatments are in use:

- **Quadratic temperature at the four stiffness points.** The displacement keeps its full order of accuracy. Stress is meaningful at these points and when
  extrapolated linearly from them, but not when evaluated directly at the nodes.
- **Linear temperature from the corner nodes.** Stress is smoother on regular meshes, but the mid-edge temperatures are ignored. This biases the expansion
  wherever the temperature profile is curved, and displacement loses one order of accuracy.

Displacement matters most for optical alignment, so `thermo-fem` uses the first treatment. In a numerical experiment with a strongly curved temperature
profile, the second overestimated the expansion by 3 %, against 0.06 % for the first. Linear elements (Tet4) have constant strain and use the mean temperature of their nodes.

CalculiX offers both, as element types `C3D10` and `C3D10T`. We confirmed the difference by changing only the mid-edge temperatures of a model:
the displacement changed with `C3D10` and stayed identical with `C3D10T`. Comparisons with `thermo-fem` need `C3D10`.

## Properties that depend on temperature

**Expansion.** Data sheets give two kinds of coefficients, and mixing them up causes significant errors {{#cite tucker2023calculating}}:

- The *secant* or mean coefficient $\alpha(T)$ is the strain between a reference temperature $T_{ref}$, often 20 °C, and $T$, divided by $T - T_{ref}$. `Expansion::table` needs this one, with its $T_{ref}$.
- The *tangent* or instantaneous coefficient is the derivative $d\varepsilon / dT$ at $T$. Its mean value between $T_{ref}$ and $T$ is the secant coefficient.

The reference temperature belongs to the measurement and has nothing to do with the temperature $T_0$ at which a part of the assembly is free of stress. The strain from $T_0$ is the difference of two strains from $T_{ref}$:

$$ \boldsymbol\varepsilon^{th} = \boldsymbol\alpha(T)\,(T - T_{ref}) - \boldsymbol\alpha(T_0)\,(T_0 - T_{ref}) . $$

For a constant $\boldsymbol\alpha$, $T_{ref}$ cancels. For a bar with a tangent coefficient of 12 · 10⁻⁶ /K at 20 °C that rises by 1.5 · 10⁻⁸ /K for each kelvin, cooled from $T_0$ = 350 K to 250 K, the formula $\alpha(T)\,(T - T_0)$ would be wrong by 3.5 %.

**Elasticity.** A table of isotropic materials is linear in Young's modulus and Poisson's ratio. If any entry is orthotropic or given by its bulk modulus, the components of $\mathbf D$ are linear instead. This keeps every value in between possible,
because a mean of positive definite matrices is positive definite. Both agree at the entries of the table.

Stress is $\mathbf D(T)\,(\boldsymbol\varepsilon - \boldsymbol\varepsilon^{th})$ with the current temperature, so it does not depend on the order in which loads and temperatures were applied. All properties are taken at each integration point. In Tet4, this is the centroid; in Tet10, a mean temperature of the element would be worse.
In a bar between walls whose modulus falls from 200 GPa to 80 GPa along its length, the modulus at the mean temperature would make the stress 7 % too large.

The matrix then depends on the temperature, so every load case and every output time takes a factorization of its own. Without such tables, all of them share one.

Each table must cover the temperatures at all nodes and integration points of its region, and that of the expansion also $T_0$. Only an excess of 0.025 % of the absolute temperature, 0.1 K at 400 K, counts as inside. Otherwise the load case is an error.

## Supports

A static problem has a unique solution only if the supports prevent all six rigid-body motions. Exactly six constraints, arranged as 3-2-1, do this
without resisting thermal expansion: all three directions at one point, two at a second, and one at a third. A free body with a uniform or linear temperature
change then stays [free of stress](verification.md#patch-tests).

A support holds each of its nodes in one to three directions, which need not follow the global axes. At such a node, the unknowns are the displacements along perpendicular axes of its own, and the first ones span the directions held. With the
matrix $\mathbf Q$ of these axes, $\mathbf u = \mathbf Q^T \mathbf u'$ and the element matrices become $\mathbf Q \mathbf K \mathbf Q^T$. The unknowns held are then eliminated like prescribed temperatures, and the matrix stays symmetric and positive definite. Where supports meet, a node is held in the
directions of all of them. If they prescribe different displacements for a common direction, this is an error.

Two directions that differ by a small angle $\theta$ would also hold the node at right angles to them, with opposite forces that grow as $1/\theta$. This usually comes from rounded numbers. Directions of different supports at a common node therefore count as equal below $10^{-5}$ rad, and are an error between that and $10^{-3}$ rad. Close to these limits, it can depend on the order of the names whether there is an error. Supports without a common node are used as given. If only a small angle between them holds a body, its displacement can be very large.

The reaction at a node follows from $\mathbf K \mathbf u - \mathbf f$. Every support pushes only along its own directions, like a guide without friction. This divides the reaction at a node between up to three independent directions. Any further ones are redundant and get no force.

Additional constraints model real over-constraint, such as a housing screwed to a rigid plate, and create real stress. Displacement and stress close to a
point support are not meaningful, because the exact solution is singular there.

### Missing supports

Before solving, the library checks that no part can move without deforming. Elements joined by faces form one part. Parts that share only an edge can turn about it like a hinge, and those that share a node can turn
about it in all directions. Each part $p$ with centre $\mathbf c_p$ and radius $r_p$ gets six unknowns, $\mathbf v_p$ and $\mathbf w_p$, for the motion

$$ \mathbf u(\mathbf x) = \mathbf v_p + \mathbf w_p \times \frac{\mathbf x - \mathbf c_p}{r_p} . $$

It must vanish along every direction held at a node, and parts must agree at common nodes. The motions that fulfil all these conditions are free. They are
reported for the first part that has any, as translations, rotations about an axis, or screws.

Of all conditions, the library first selects the few that decide, at most six for each part: always the one that the motions still possible violate most. Motions whose largest displacement along any direction held is below $10^{-5}$ of their size count as free. The result therefore does not depend on the number of nodes. In very slender bodies, two short
lever arms can multiply, so that a motion counts as free although each of them is above this limit. The same is possible in long chains of parts that only hold each other.

Parts that are held on their own are taken as fixed for their neighbours. Up to 500 of the others can hold each other, for example in a closed loop of hinges. More are an error.

The result does not depend on the material, unlike a test by the factorization. For a block in a guide that was tilted by between $3 \cdot 10^{-6}$ and $10^{-2}$ rad, about half of the factorizations succeeded although the block could slide, with displacements of $10^6$ m or more.

[Joints that give way](#joints-that-give-way) resist all motions of their sides against each other, or without $k_t$ only those along the normal. A flat one then leaves two translations and a rotation free, a cylinder a translation and a rotation, and a sphere three rotations. For each pair of parts, a motion counts as free if its displacement along the normals, as a root mean square over the joint, is below
$10^{-5}$ of its size. The flat or quadratic faces of a mesh are not quite those of a cylinder or sphere, so a ball in a mesh of its cavity would hold by the edges between the faces, more weakly the finer the mesh. Motions against such edges therefore count as free too: those whose displacement along the normals is not larger than the whole one times the sine of the angle between neighbouring faces of the joint. Angles above 30° are taken as
edges of the real part. In a coarse mesh, a slightly conical seat can thus count as a cylinder. Give the joint a small $k_t$, or support the part, if it is held by something else.

If the solver still reports that the matrix is not positive definite, rounding errors would decide the result. Possible causes are an extremely slender body (a beam 3000 times longer than high) or extremely different stiffnesses.

## Joints that give way

Parts that share faces are bonded. A layer of glue, an optical contact or two metal faces pressed together are softer than that. Meshing a layer a hundred times thinner than the parts takes many elements, and between metal faces there is no layer to mesh. A joint with a stiffness describes both by what matters for the parts: the
stress that it passes on for the displacement $\mathbf u_1 - \mathbf u_2$ of its sides against each other. With the normal $\mathbf n$, the side 2 pulls at the side 1 by

$$ \mathbf t = -\left[ k_n\, \mathbf n \mathbf n^T + k_t\, (\mathbf I - \mathbf n \mathbf n^T) \right] (\mathbf u_1 - \mathbf u_2) . $$

The stiffnesses $k_n$ along the normal and $k_t$ along the face are given per area, in N/m³. Jointed rock was modelled in this way early on {{#cite goodman1968model}}. As at an [interface with a conductance](heat-conduction.md#interfaces-with-finite-conductance), the mesh carries the joint as pairs of coincident faces with separate nodes. Each pair adds

$$ \delta \mathbf u^T \mathbf K_j\, \mathbf u = \int (\delta\mathbf u_1 - \delta\mathbf u_2)^T \left[ k_n\, \mathbf n \mathbf n^T + k_t\, (\mathbf I - \mathbf n \mathbf n^T) \right] (\mathbf u_1 - \mathbf u_2) \,dA , $$

so the matrix stays symmetric and positive definite. The normal is that of the curved face at each of 7 integration points. They integrate the product of two quadratic functions on flat faces exactly, so a uniform stress and one that varies linearly over the joint pass through it without an error.

**Alternatives.** Springs between pairs of nodes need an area for each node, and the corners of a quadratic triangle get none under a uniform stress. Integration at the nodes instead of inside the faces reduces oscillations of the stress along stiff joints {{#cite schellekens1993numerical}}, but would not pass a linear stress exactly. The library therefore
gives the force through the joint, a sum in which oscillations cancel, and not a stress at its points. A layer of solid elements resolves the stress in the glue and its rim, which a joint cannot; use the [nearly incompressible](incompressibility.md) element there for silicone.

### What it leaves out

- The joint is linear. It pulls as it pushes, and with $k_t$ it resists any shear: nothing opens, slips or wears. Compare the tension and shear that the force through the joint implies with what the real joint can bear.
- The layer has no thickness: it does not expand, and its own weight and its stiffness within the plane are missing.
- The two sides interact only at the same place. A nearly incompressible layer between wide faces is much stiffer inside than at its rim, where it can bulge out. One pair of numbers is then a mean for the whole joint.
- Load on a joint is an error, because it does not tell which side it acts on. Supports of a surface hold the side that belongs to it, and those of a node set hold both.
- Joints next to [nearly incompressible](incompressibility.md) regions and at the faces of [ties](ties.md) are an error.

Where a joint ends inside a body, the nodes of its edge stay shared, so its sides cannot move apart there. Refine the mesh at such an edge.

### Which value to use

For a layer of thickness $t$ that is much thinner than wide, with Young's modulus $E$, Poisson's ratio $\nu$ and shear modulus $G$,

$$ k_t = \frac{G}{t} , \qquad \frac{E}{t} \le k_n \le \frac{1 - \nu}{(1 + \nu)(1 - 2 \nu)} \frac{E}{t} . $$

The upper limit holds if the parts keep the layer from contracting sideways, as stiff parts do away from its rim. For 0.1 mm of an epoxy with $E$ = 3 GPa and $\nu$ = 0.35, $k_t$ is 1.1 · 10¹³ N/m³ and $k_n$ is 3 to 4.8 · 10¹³ N/m³. Close to $\nu = ½$ the limits are far apart, and $k_n$ of a layer of rubber depends on its width.

The stiffness of faces pressed together depends on pressure and roughness, and that of screwed parts also on where the screws press. It is rarely known well. Vary it over its plausible range before you trust a result.

### How much it matters

A joint gives way noticeably if $k$ is not much larger than $E / L$, with the modulus $E$ of the parts and the length $L$ over which they deform. A steel ball of 5 mm radius in an aluminium shell of 10 mm, cooled by 20 K, gets a pressure of 17.8 MPa if it is bonded, 7.2 MPa with $k_n$ = 10¹³ N/m³ and 1.1 MPa with 10¹² N/m³.

If two layers of the thicknesses $t_1$ and $t_2$ expand differently by $\Delta\varepsilon$ and do not bend, they slide against each other at their free end, at the distance $\ell$ from the middle, by {{#cite chen1979thermal}}

$$ \delta = \Delta\varepsilon\, \frac{\tanh \beta \ell}{\beta} , \qquad \beta^2 = k_t \left( \frac{1}{E_1 t_1} + \frac{1}{E_2 t_2} \right) . $$

So a joint holds the layers together only if they are longer than about $1 / \beta$. For a circuit board of 0.8 mm on 2 mm of aluminium, this is 35 mm at $k_t$ = 10¹⁰ N/m³ and 3.5 mm at 10¹² N/m³.

**Limits of the numbers.** For large $k$, the result approaches that of bonded parts, with a difference in proportion to $1 / k$. With elements of size $\ell$, rounding takes over at about $k \ell / E = 10^7$, where the difference was 4 · 10⁻⁹ of the largest displacement in a test. Beyond, the error grows in proportion to $k$, to 10⁻⁶ at $10^{10}$, until the solver reports that the matrix is not positive definite. Leave the stiffness out if parts are bonded. If a soft joint alone holds a part, rounding errors grow as $E / (k \ell)$; they were 7 · 10⁻¹⁰ of the displacement at 10⁴.

## Inertia relief

A body without supports, such as a satellite or a drone in flight, accelerates under its loads. Holding it at some points instead would change its stress and deformation, as a comparison for the structure of a drone shows {{#cite lassoperdomo2024influence}}. With `Elastostatics::unsupported`, or `inertia_relief = true` in a problem file, its inertia balances the loads instead.

The loads have a resultant $\mathbf F$ and a moment $\mathbf M$ about the centre of mass $\mathbf c$. With the mass $m$ and the inertia tensor $\mathbf J$ about $\mathbf c$, they accelerate the body as a whole:

$$ \mathbf a = \mathbf F / m, \qquad \boldsymbol\alpha = \mathbf J^{-1} \mathbf M . $$

In axes that move with the body, the volume force $-\rho\, (\mathbf a + \boldsymbol\alpha \times (\mathbf x - \mathbf c))$ acts in addition to the loads. Together they are in balance, so the body deforms as in a static problem. This determines the displacement up to a rigid motion. The library gives the one relative to the mean motion of the mass:

$$ \int \rho\, \mathbf u \, dV = \mathbf 0, \qquad \int \rho\, (\mathbf x - \mathbf c) \times \mathbf u \, dV = \mathbf 0 . $$

The second condition makes the mean rotation $\mathbf J^{-1} \int \rho\, (\mathbf x - \mathbf c) \times \mathbf u \, dV$ zero, in which the mass counts more the farther it is from the centre. This is not the mean of the local rotation. In [nearly incompressible](incompressibility.md) regions, $\mathbf u$ includes what moves between the nodes, so the same sums over the nodal values alone are only approximately zero. Parts joined by ties count as they are meshed.

To solve the equations, three nodes far from each other get 3-2-1 supports. Mass, inertia tensor and volume force are integrated with the same points, and the shape functions contain all rigid motions, so the discrete forces balance up to rounding, also on curved elements. The three supports carry nothing, and which nodes they hold does not matter. What they do carry comes from rounding, which grows for very slender bodies and materials close to incompressible. More than 0.1 % of the sum of the forces on all nodes is an error. This is a coarse check: a rod 1000 times as long as thick, with Poisson's ratio 0.499, reaches this limit with a deflection that is wrong by 0.2 %. The sum includes the forces of thermal expansion, which can be far greater than a small load on the same body. For such a slender body, calculate the load once without the temperature.

- Stress depends only on loads, inertia and temperature. Gravity alone gives free fall: no stress.
- The body starts from rest. Centrifugal forces of a body that already turns are not included. In Rust they can be given as a volume force that depends on the position, with `VectorValue::Function`; a problem file has only uniform ones.
- The loads change slowly compared with the vibrations of the body. Vibrations are not calculated.
- All parts must move as one body. Parts that can move against each other, as separate ones do or two that share only one edge, are an error.
- Every region needs a density. Masses that are not in the mesh are missing in the inertia.

## Stress recovery

Finite element stress is discontinuous between elements and most accurate at certain interior points. Extrapolating from these and averaging at nodes gives
a smooth field. Zienkiewicz and Zhu fit a polynomial to the stress samples of all elements around a node, and found up to two additional orders of accuracy for
quadratic elements in one and two dimensions {{#cite zienkiewicz1992superconvergent}}. For quadratic tetrahedra, we know a proof of a higher order only on uniform meshes {{#cite brandts2005superconvergence}}. The method is used on
other meshes too {{#cite khoei2008three}}.

`thermo-fem` recovers the stress in these steps:

1. For each corner node of an element, take the elements around it. At the surface of a body these are few and lie on one side, where fits converge more slowly {{#cite bouillard1996superconvergent}}. Add whole layers of neighbours until there are at least 16 elements.
   The added elements have a weight of one fifth, so that the result stays local.
2. Fit a polynomial to the stress at the four points of each of these elements by least squares, quadratic in the three coordinates. Linear elements (Tet4) have one value each and get a linear polynomial.
3. Evaluate it at the node, and in the middle of each edge that starts there. A mid-edge node gets the mean of both ends of its edge.

Coordinates are scaled by the extent of the elements in all directions, so that stretched elements in thin layers do not matter. Stress that is a polynomial of this degree is recovered exactly.

A value at a node is a weighted sum of the stress at the points of the patch. The sum of the absolute weights is the factor by which errors can grow, about 2 inside a body, 3 to 4 at its surface and up to 13 in bars and distorted thin layers. If it exceeds 15, the points hardly determine the polynomial, and the patch is extended, up to about 200 elements. If that does not help, as in regions of a few elements, the polynomial is
linear (Tet10) or the mean is taken (Tet4).

The table compares this with the mean of the values that the elements around a node extrapolate to it. The smooth solutions are manufactured ones in blocks and plates with displaced nodes, and Lamé's solution for a cylinder under inner pressure, all with a Poisson's ratio of 0.3. Errors are root mean squares over the body, relative to that of the stress in the elements. The last column compares the largest errors at the
surface, of cylinders at the inner one.

| Body | Cells | Recovered | Mean | Largest at the surface, recovered / mean |
|---|---|---|---|---|
| Block 100 × 80 × 60 mm | 4 × 4 × 4 | 26 % | 71 % | 0.39 |
| | 8 × 8 × 8 | 15 % | 70 % | 0.31 |
| Plate 100 × 80 × 10 mm | 6 × 6 × 1 | 51 % | 72 % | 0.45 |
| Plate 100 × 80 × 1 mm | 16 × 16 × 1 | 28 % | 55 % | 1.20 |
| Bar 100 × 5 × 5 mm | 40 × 1 × 1 | 98 % | 92 % | 0.85 |
| Cylinder, outer radius twice the inner one | 8 through the wall, 1 along the axis | 78 % | 99 % | 1.12 |
| | 16 through the wall, 1 along the axis | 51 % | 97 % | 0.98 |
| Block 100 × 80 × 60 mm, Tet4 | 6 × 6 × 6 | 37 % | 50 % | 0.69 |
| | 12 × 12 × 12 | 25 % | 36 % | 0.99 |

Recovery gains most inside solid bodies. Bars with one cell in their section gain nothing. At surfaces, where stress is often largest, neither method is always better: refine the mesh there and compare the results.

**Edges with infinite stress.** At the rim of a bond and at re-entrant corners, the exact stress of linear elasticity is infinite. No polynomial follows it, and the fits near such an edge give peaks that do not exist. We cooled a strip of steel and aluminium with a 0.2 mm layer of epoxy between them by 50 K. This is the peel stress in the epoxy at the steel, in MPa, with elements of 0.25 mm:

| Distance from the edge | Recovered | Mean | Much finer mesh |
|---|---|---|---|
| 0.25 mm (1 element) | 28.9 | 12.5 | 11.0 |
| 0.5 mm | 12.2 | 9.7 | 9.8 |
| 0.75 mm | 7.9 | 7.6 | 7.8 |
| 1 mm | 5.8 | 5.8 | 6.0 |

With elements of 0.125 mm, the value one element from the edge was four times too large, and the one at four elements still 10 %. Do not rely on recovered stress within about four elements of such edges. The stress at the points of the elements is the better guide there. At the edge itself and at point supports, any stress is a finite number without a meaning, which grows with every refinement of the mesh.

At the interface of two bonded materials, displacement and traction are continuous, but the in-plane stress jumps. Averaging across the interface gives a
value that belongs to neither side. Recovery for interface problems therefore treats each side separately {{#cite guo2018gradient}}, or keeps only the
continuous normal component {{#cite cai2009recovery}}. `thermo-fem` follows the first approach: every region is recovered from its own elements only, and an interface node has one stress value per region.


# Joints that give way

Parts that share faces are bonded: the displacement is the same on both sides. A joint that gives way lets the sides of a named surface move against each other, against a resistance in proportion to the relative displacement. It describes a thin layer of soft glue
without elements for the glue, or two parts that slide on each other.

## The law

Side 1 has the displacement $\mathbf u_1$ and the outward normal $\mathbf n$, side 2 has $\mathbf u_2$. The joint pulls on side 1 with the traction

$$ \mathbf t = -\mathbf K\, (\mathbf u_1 - \mathbf u_2), \qquad \mathbf K = k_n\, \mathbf n \mathbf n^T + k_t\, (\mathbf I - \mathbf n \mathbf n^T), $$

and on side 2 with the opposite. $k_n$ and $k_t$ are stresses per displacement, in N/m³. Goodman, Taylor and Brekke introduced such stiffnesses for cracks in rock {{#cite goodman1968model}}. Both sides have nodes of their own at the same places, and the joint adds

$$ \int_\Gamma (\mathbf v_1 - \mathbf v_2) \cdot \mathbf K\, (\mathbf u_1 - \mathbf u_2) \, dA $$

to the weak form {{#cite vignollet2015numerical}}. It is symmetric and never negative, so the system keeps its solvers, and a common motion of both sides causes no force. The normal follows the curved faces of quadratic elements.

The law is linear. This has consequences that the library does not check:

- **A joint pulls as well as it pushes.** Parts that only lie on each other would separate under tension. Look at the force of the joint, and at the displacement of both sides: if they move apart where nothing holds them together, the result is not valid.
- **There is no friction.** With $k_t = 0$, the sides slide freely, and with $k_t > 0$ the resistance has no upper limit.
- The sides can overlap, by the pressure divided by $k_n$.
- The joint does not expand with temperature, and its stiffness does not depend on it.

## Stiffness of a layer of glue

For an isotropic layer of thickness $t$ that is much softer than the parts, with Lamé's constants $\lambda$ and $\mu$, asymptotic analysis gives {{#cite rizzoni2014higher}}

$$ k_n = \frac{\lambda + 2 \mu}{t} = \frac{2 \mu\, (1 - \nu)}{(1 - 2 \nu)\, t}, \qquad k_t = \frac{\mu}{t} . $$

The normal stiffness is not $E / t$: the parts keep the layer from contracting sideways, so it is stiffer. The error is in proportion to the thickness. In a calculation with glue 10⁴ times softer than the parts, it was 4 % of the displacement for a layer of a twentieth of the length of the bond, and 0.5 % for a two-hundredth
{{#cite dumont2018soft}}.

**Limit: glue that hardly changes its volume.** Near its edge, such a layer bulges out instead of being compressed, and $k_n$ from the formula is too large. For a disc of diameter $D$ between rigid plates, the error stays below 10 % if {{#cite movchan2021axisymmetric}}

$$ \frac{t}{D} < 0.046\, \chi, \qquad \chi^2 = \frac{3\, (1 - 2 \nu)}{2\, (1 - \nu)} . $$

For a hundredth of the diameter, this allows a Poisson's ratio of up to about 0.49, and for a thousandth up to about 0.4999. Silicone between lens and cell is usually outside this limit. Mesh it, with the [element for such materials](incompressibility.md).

The joint has no thickness, and the parts touch. If the mesh has the parts at their true size without the gap for the glue, distances across the joint are too short by $t$. Stress peaks at the edge of a bond are not those of real glue.

## Supports and free motions

Before solving, the library checks that [no part can move without deforming](thermo-elasticity.md#missing-supports), and a joint counts according to its stiffness. With $k_t > 0$, it holds all motions of a part. With $k_t = 0$, it holds only those that
open or close it: a part on a single flat seat can slide in two directions and turn, which is an error before the factorization. Three seats at right angles to each other hold it.

### Curved seats

A shaft in a bore or a ball in a socket turns freely if $k_t = 0$. In the mesh, its seat is not exactly round, and the facets hold it weakly. The equations then have a solution, but it depends only on the mesh. For $N$ elements around the shaft,
much stiffer than the joint, the seat resists turning as if $k_t$ were the following part of $k_n$:

| $N$ | Linear, $\tfrac{1}{3} \sin^2(\pi / N)$ | Quadratic |
|---|---|---|
| 12 | 2·10⁻² | 2·10⁻⁶ |
| 24 | 6·10⁻³ | 3·10⁻⁸ |
| 48 | 1·10⁻³ | 5·10⁻¹⁰ |

So the library reports such motions as an error that names the joints. It looks at the motions that everything else leaves free: supports, ties, flat seats and joints with tangential stiffness. For each smooth curved face, it compares two quantities:

- **The hold** is the mean of $(\tilde{\mathbf n} \cdot \mathbf d)^2$ over the face, with the displacement $\mathbf d$ of one side against the other. The normal $\tilde{\mathbf n}$ comes closer to that of the real surface than the normal $\mathbf n$ of the facet: at each corner, it is the mean over the facets around it, weighted with their angles there, and it is interpolated in between.
- **The doubt** is the mean of $\sum_i \left( (\tilde{\mathbf n}_i - \mathbf n_i) \cdot \mathbf d \right)^2$ over the same face, with the corners $i$ of each facet. It tells how much the mesh bends between its facets in the direction of the motion. Facets in one plane count as one, so that dividing them does not make the seat seem flat. Across a single row of flat facets, where the mesh does not show a curvature,
  it is estimated from the curvature beside it. Quadratic elements need a second estimate: in a regular mesh of a cone or a screw thread, all facets have the same error and do not bend against each other. But their nodes lie on the real surface. So a cubic polynomial is fitted to the nodes around each facet, and the doubt also contains the tilt of the facet against it, as a mean over its nodes.

A seat holds a motion if the hold is larger than 1.5 times the doubt with linear elements, and than 3 times with quadratic ones. With several seats, each difference may be multiplied by any positive factor before they are added, because a motion that is really free fails at every seat. The library looks for factors with which
the sum is positive for all motions. Faces of fewer than 8 facets get no factor of their own. They count towards the largest face between the same two parts, or are judged together if there is none. So a small key or pad may need smaller elements before the check recognizes what it holds. Parts that are held in this way then hold others. Parts that only hold each other are judged together, and if they have more than 100 free motions, without these factors.

This criterion is our own, and its factors come from experiments. In about 38 600 random cases, irregular shafts and balls on up to four pads, with 10 to 40 elements around the axis, it accepted a free motion of a ball in 3 and of a shaft in none. All 3 had a pad that is a single element wide. In a quarter of the cases, it also had doubts about a motion that the seat does hold. The tests also contain cones, screw threads, curved bodies of revolution and journals with a fillet and a shoulder, in regular meshes only.

**The check can refuse a seat that does hold its part**, if its mesh is too coarse to show it. In the tests, a cone with a half angle of 10 to 30 degrees was recognized with 48 linear elements around it, or with 12 quadratic ones whose middle nodes lie on the cone. Middle nodes on the chords make a quadratic mesh as angular as a linear one.
Smaller elements help if their nodes lie on the real surface; dividing the elements of a coarse mesh does not. A small tangential stiffness helps too, as real seats have friction. An oval or conical section that continues smoothly into a long round one belongs to the same face and can be too small a part of it.

**Two flat faces at less than 55 degrees to each other look like a coarse round seat**, such as the flanks of a shallow groove. The check then has doubts about the motion across them. At larger angles, it sees an edge between separate flat faces, which hold a part as described above. For faces beside a seat, this limit is 40 degrees. So a round seat needs at least 9 elements around it: a shaft with 6 is a hexagon.

**It cannot recognize every round seat on narrow pads.** If they are a single element wide, linear or with middle nodes that are not on the real surface, and the shaft has no surface beside them, the mesh does not show how the seat bends across them. Flat pads then count as flat faces. For pads that are curved along their length, such as on an oval body, a motion that is free can pass as held too. Two elements across each pad are enough to show it.

## Accuracy

With $h$ the element size and $E$ Young's modulus of the parts, $k h / E$ tells how stiff a joint is for the mesh. Uniform and linear stress across a tilted joint is exact: to 10⁻¹¹ of the largest displacement for $k h / E$ from 10⁻³ to 10³, and to 2·10⁻¹⁰ up to 10⁶. Two further tests:

| Test | Result |
|---|---|
| Ball in a shell, the joint between them, under pressure and under torsion | Order 3.0 in the displacement with quadratic elements, and 1.9 with linear ones |
| Joint against a layer of glue with elements of its own, 0.8, 0.4 and 0.2 mm thick, between plates of 40 mm x 20 mm | Differences of 2.4, 1.3 and 0.6 %, in proportion to the thickness as the theory says |

An assembly with heat and a joint agrees with [CalculiX](benchmarks.md#carrier-on-a-joint-that-gives-way) to 5·10⁻⁷.

The displacement converges with the [order of the elements](elements.md) for any stiffness, if the solution is smooth on both sides. On a mesh that matches at the joint, this follows from the best approximation in the energy of parts and joint: the jump of the interpolated displacement is the interpolated jump, so a stiff joint costs no accuracy.

The force of the whole joint is accurate. Its traction at single points is less so: in very stiff joints it can oscillate from node to node where it changes steeply {{#cite schellekens1993numerical}}. This is a matter of element size at such places, and the library reports no traction at points. Integration at the nodes, the usual remedy for elements with four corners, is not possible here: the integral of the corner functions of a triangle with six nodes is zero.

A very large stiffness acts like a penalty and amplifies rounding, and so does a very small one that alone holds a part. Aluminium parts with elements of 10 mm lose no visible digits between 10⁷ and 10²⁰ N/m³. The [multigrid solver](linear-solvers.md) needs more iterations if a joint is stiff: for the same parts, about three times as many at 10¹⁴ N/m³ and ten times as many at 10¹⁷ as without a joint. For a perfect bond, leave the surface without an entry.

## At the edge of a joint

Where the joint ends inside a body, both sides share the nodes at its edge, so the displacement cannot jump there. This makes the joint too stiff next to the edge, by an amount that decreases with the element size. A piece that is one linear element wide has no nodes of its own; if it has no connection to a wider piece, this is an error. Where the joint reaches the surface of the body, both sides separate completely.

The mesh can also be split at surfaces that only resist heat. They stay bonded: the displacement is the same as if the mesh had been split at the joints alone.

A support on a surface of one part holds only the side of this part where it reaches a joint. A node set contains the nodes of both sides, so a support at the edge of one part holds the other part too. Loads on a joint are an error, because it would not be clear which side they push.

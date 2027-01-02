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

**Curved seats without tangential stiffness.** A shaft in a bore or a ball in a socket turns freely in reality. In the mesh, its seat is not exactly round, and the faces hold it weakly, so that the library cannot report this motion. For a shaft with 12, 24 and 48 elements around it, the seat resists turning as if $k_t$ were
$9 \cdot 10^{-3}$, $4 \cdot 10^{-3}$ and $1 \cdot 10^{-3}$ of $k_n$ with linear elements, and $10^{-6}$, $2 \cdot 10^{-8}$ and $3 \cdot 10^{-10}$ with quadratic ones. With linear elements, this looks like a real support. Use quadratic elements, and hold such motions by a support or a tangential stiffness.

## Accuracy

MEASURED

The displacement converges with the [order of the elements](elements.md) for any stiffness, if the solution is smooth on both sides. On a mesh that matches at the joint, this follows from the best approximation in the energy of parts and joint: the jump of the interpolated displacement is the interpolated jump, so a stiff joint costs nothing extra.

The force of the whole joint is accurate. Its traction at single points is less so: in very stiff joints it can oscillate from node to node where it changes steeply {{#cite schellekens1993numerical}}. This is a matter of element size at such places, and the library reports no traction at points. Integration at the nodes, the usual remedy for elements with four corners, is not possible here: the integral of the corner functions of a triangle with six nodes is zero.

A very large stiffness acts like a penalty and amplifies rounding. For a perfect bond, leave the surface without an entry.

## At the edge of a joint

Where the joint ends inside a body, both sides share the nodes at its edge, so the displacement cannot jump there. This makes the joint too stiff next to the edge, by an amount that decreases with the element size. A piece that is one linear element wide has no nodes of its own; if it has no connection to a wider piece, this is an error. Where the joint reaches the surface of the body, both sides separate completely.

The mesh can also be split at surfaces that only resist heat. They stay bonded: the displacement is the same as if the mesh had been split at the joints alone.

Supports hold both sides at the nodes of a joint. Loads on a joint are an error, because it would not be clear which side they push.

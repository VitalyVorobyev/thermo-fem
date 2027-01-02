# Ties between meshes that do not match

Parts that were meshed one by one have different triangles where they touch. A tie connects two such surfaces: the *dependent* one follows the *independent* one. Joining each node to the face opposite is simple, but it does not even transmit a
uniform flux exactly. The library uses a mortar method, which demands equality in a weighted mean instead.

## The condition

Let $u_d$ and $u_i$ be the temperature or the displacement on both sides, and $\Gamma$ the part of the surface where they face each other. For every multiplier function $\mu$,

$$
\int_\Gamma \mu \, (u_d - u_i) \, dA = 0 .
$$

Testing the equations of both parts with functions that satisfy this condition gives one problem for the whole body. The heat or force that leaves one side enters the other exactly, whatever the meshes. The error has the optimal order if
the multipliers contain all polynomials of one degree less than the elements, and if there are not too many of them {{#cite lamichhane2006higher}}. If they contain the constants, a uniform flux or stress passes a flat interface with straight edges exactly.

## Choice of multipliers

One dependent value per multiplier is eliminated from the system, so that the matrix stays symmetric and positive definite. For this to be cheap, the matrix $\int \mu_i \varphi_j \, dA$ of the dependent unknowns must be diagonal.

**Linear elements** have one multiplier per vertex, a combination of the barycentric coordinates $\lambda$ on each face for which $\int \mu_i \lambda_j \, dA = 0$ if $i \neq j$. On a face covered entirely, it is $\mu_1 = 3\lambda_1 - \lambda_2 - \lambda_3$.

**Quadratic elements** need multipliers that contain all linear functions. Functions of this kind for all six nodes of a triangle do not exist {{#cite lamichhane2006higher}}. The common remedies for solids contain only constants {{#cite popp2012mortar}}, for which theory loses half an order in
the flux. Therefore the multipliers are built in two steps. First, the vertices get the continuous linear functions $\lambda_i$, as proposed by {{#cite lamichhane2006higher}}. The function of a vertex becomes

$$
\Phi_i = \varphi_i + \sum_e c_{ie} \, \varphi_e ,
\qquad
\int_\Gamma \Phi_i \, \lambda_j \, dA = 0 \quad (j \neq i)
$$

with the functions $\varphi_e$ of the edges at the vertex. On flat faces that are covered entirely, $c_{ie} = 1/12$. The library solves the small system for $c_{ie}$ at each vertex, so that the matrix is diagonal on curved and partly covered faces too. The nodal value at a mid-edge node is
then $u_e = x_e + \sum_i c_{ie} u_i$ with the unknown $x_e$.

These conditions alone leave each $x_e$ free. That has the optimal order, but in a layer thinner than its elements are wide, both sides can then slide past each other almost without resistance: a lens held by 0.5 mm of silicone rubber with cells 1.5 mm high sank 7 % too far under its own weight. So in the second step, every edge gets a function $\psi_e$ too, a
quadratic polynomial on each face at the edge, with

$$
\int_\Gamma \psi_e \, \Phi_i \, dA = 0 , \qquad \int_\Gamma \psi_e \, \varphi_f \, dA = 0 \quad (f \neq e) .
$$

It gives $x_e$ directly from the other side. Together, there are as many conditions as nodes, and the linear functions are still among the multipliers. Two flat meshes that match are therefore joined exactly, as if they were one, also where a contact ends at the edges of faces. If their nodes differ by only $10^{-7}$ of a cell there, other rules apply at the end of the contact, and single displacements can differ by a few percent. Nearly incompressible regions are an exception: both sides have functions on their faces, which the conditions join only in the mean.

Edges without a face that is covered by at least a half keep the unknown $x_e$.

With the matrix $T$ that gives all nodal values $u = T x$ from the remaining unknowns, the system becomes $T^T K T x = T^T f$.

## Integration

The integrands have kinks along the edges of both meshes. Ignoring this fails for partly covered faces, however many points the rule has {{#cite farah2015segment}}. So each pair of faces is projected along the normal of the dependent face, the
common part of both triangles is divided into triangles, and a rule of degree 5 is used on each. Both sides use the same points. On curved faces, the points are found on the real faces. Edges that are curved within
the surface, as at the rim of a disc, are replaced by up to ten chords each. For a uniform flux between two rings with four and six elements per quarter, single chords would cause an error of 1.4 % of the temperature range. With up to ten it is 0.03 %, and falls quickly with the element size.

Two faces belong together if they are closer than a tenth of the edges of the smaller one and the angle between their normals is above 120°. Farther ones are left out, because a surface may leave the other one. So compare the covered area that the library reports with the expected one. Leave chamfers out of a tied surface: next to the contact they are still close enough, and would be pulled flat.

If elements of very different size meet at a curve, small faces can lie farther from a large one than that, up to a tenth of its edges. This cannot be told from a real gap: a small pad above the middle of a long chord looks like a shelf above a flat plate. Therefore it is an error that gives the distances, and `max_gap` has to decide. Then two faces belong together if their whole common part is within this distance, and
all others stay open without an error. So choose it with a margin, and compare the covered area afterwards. A chord of length $L$ lies up to $R - \sqrt{R^2 - L^2/4}$ away from a curve with the radius $R$.

A face that lies opposite several layers is an error.

## Edges of the tie

Some vertices of the dependent surface cannot have a multiplier: those with a prescribed value, those that an earlier tie uses, and those whose surroundings the other side hardly covers. Dropping the multiplier alone would lose constants and linear functions near the edge. Instead, it is added to those of
neighbours with the weights that extrapolate linear functions to the vertex {{#cite lamichhane2006higher}}. So several ties can meet at an edge, and a tie can end at a surface with a prescribed temperature. A flux that varies linearly passes exactly if two rows of
vertices without such a restriction are left, and a uniform one if there is one vertex.

A multiplier is only given to vertices of the same contact, at most three faces away: the flux through one contact says nothing about another. If there is none, such as under a long rib narrower than the faces of the dependent surface, the mesh is refused. The same holds for a contact without any vertex that belongs to it alone,
such as one of many small tiles on a coarse plate: otherwise only the mean temperature of several tiles would follow the plate. Then exchange the surfaces.

**Check the result.** No rule for meshes can tell where heat will enter. Next to a contact edge, in an area not larger than the faces of the dependent surface, the two sides can differ by much more than the mesh suggests.

- `tie_difference` in the report, or `Tie::mean_difference`, gives the root mean square of the difference between both sides. For a rib of 4 × 20 mm on dependent faces of 10 mm, with its heat at the far end, it is 8 % of the whole temperature range, and 0.02 % if the rib depends on the plate.
  Above a few percent, use smaller elements at the contact. A small value alone does not show that the mesh is fine enough, and a small contact beside a large one hardly changes it. With a conductance, the value is the temperature jump at the joint.
- Temperatures below all prescribed ones, without any cooling, show the same problem.
- A second calculation with the surfaces exchanged shows how much the result depends on the mesh.

Give each contact several dependent faces in both directions.

## Curved surfaces and gaps

Two meshes of one curved surface do not coincide. There are small gaps and overlaps, and a rotation of the whole body, $u = \omega \times x$, would satisfy the condition only if the coordinates do. So the dependent surface is moved once, before anything is calculated, until

$$
\int_\Gamma \mu \, (x_d - x_i) \, dA = 0
$$

holds for all multipliers. Moving nodes for this purpose goes back to {{#cite puso2004mortar}}. The library first moves the surface by a field that is linear on each face, which keeps it smooth, and then single nodes by the small rest. Where the other side covers only a small part of the faces at a vertex, the gap hardly determines this field. A small weight on its differences between neighbours therefore lets such a vertex move with the others. If a node would have to move much farther than the gap is wide, the mesh is refused. Mid-edge nodes of the adjacent edges go along, so that straight edges stay straight.
This also closes a uniform gap within the limit above, for example where the thickness of an adhesive was left out.

A uniform flux does not pass a curved interface exactly, because the integrals on both sides differ slightly. This error vanishes with refinement.

## Jumps in time

A prescribed temperature can jump, and parts can start with different temperatures. Just after that, the nodal values $u^*$ contradict the tie. The solution starts from the values $u = T x$ closest to them in the norm of the heat capacity $C$, which satisfy $T^T C \, (u - u^*) = 0$
at all unknowns that are not prescribed. This is a time step without duration, so no heat is lost: what the nodes of one side release passes through the tie or comes from the prescribed temperature.

If only one side of the tie has the prescribed temperature, values near its edge can lie beyond the given ones at first, in tests by up to 190 % of the jump if that side depends, and by up to 90 % otherwise. The values even out during the first steps, more slowly in a poor conductor. Prescribe the temperature on both sides, let the other side depend, or let the temperature rise within a short time, if these first moments matter. After a very large jump, they can lie below absolute zero or outside a table of a property, which is an error.

## Ties with a conductance

With a conductance $h$, there is no condition. The flux $h\,(T_d - T_i)$ enters the equations directly:

$$
\int_\Gamma h \, (T_d - T_i) \, (v_d - v_i) \, dA .
$$

For values of $h$ much larger than $k$ divided by the element size, this term forces two functions to agree that cannot. The error then grows, and iterative solvers take longer. Such a joint hardly resists heat; use a tie without conductance. Nitsche's method, which
{{#cite luthen2018improved}} analyse for boundaries with any conductance, would avoid this.

## Displacements

Each multiplier gives three conditions, one for each direction. All ties hold displacements together, also those with a thermal conductance: parts can neither slide nor separate. For a joint that [gives way](thermo-elasticity.md#joints-that-give-way), the parts need a common mesh.

**Supports.** A support can hold a vertex of the dependent surface along some directions, such as the normal of a symmetry plane. Only the conditions along these directions then pass to the neighbours, in the same way as for temperatures. Their own axes do not have to agree with those of the vertex. If all vertices near a part
of the tie are held along a direction, as in a slice that is one element thick and held on both sides, the model is refused. Exchange the surfaces, hold only one side, or use more elements.

**Free motions.** Before the matrix is built, the library checks whether the supports hold every part. A tie enters this check with its own conditions, so a part that only a tie holds needs no support. The conditions of vertices have to be enough for this. Those of edges would hold a small chip on one large face too, but so softly that displacements under shear came out up to twice too large. Such a mesh is refused; exchange the surfaces or use smaller elements.

**Nearly incompressible regions** have [additional functions on their faces](incompressibility.md). They also describe the displacement of a tied face, on either side, and take part in the mean $\int_\Gamma \mu \, (u_d - u_i) \, dA$.

## Which side depends

- The surface that lies entirely on the other one should be the dependent one, for example that of a chip on a board.
- Otherwise choose the finer one. Both choices have the same order, but a coarse dependent surface follows less detail. For the lens in its ring of silicone, compared with a mesh in one piece, its motion under its own weight changed by less than 0.9 % with the finer surfaces as the dependent ones, and by up to 2.6 % with the coarser ones.
- Each vertex of the dependent surface connects all opposite nodes near it with each other. If its faces are much larger, the matrix becomes dense there, and the calculation needs far more time and memory. A vertex that would connect more than 10 000 nodes is an error.
- A surface with prescribed values at all its vertices, or in a region more than three faces wide, cannot depend on a surface without them.

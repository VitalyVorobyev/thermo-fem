# Ties between meshes that do not match

Parts that were meshed one by one have different triangles where they touch. A tie connects two such surfaces: the *dependent* one follows the *independent* one. Joining each node to the face opposite is simple, but it does not even transmit a
uniform flux exactly. The library uses a mortar method, which demands equality in a weighted mean instead.

## The condition

Let $u_d$ and $u_i$ be the temperature on both sides, and $\Gamma$ the part of the surface where they face each other. For every multiplier function $\mu$,

$$
\int_\Gamma \mu \, (u_d - u_i) \, dA = 0 .
$$

Testing the equations of both parts with functions that satisfy this condition gives one problem for the whole body. The heat that leaves one side enters the other exactly, whatever the meshes. The error has the optimal order if
the multipliers contain all polynomials of one degree less than the elements, and if there are not too many of them {{#cite lamichhane2006higher}}. If they contain the constants, a uniform flux passes a flat interface exactly.

## Choice of multipliers

One dependent value per multiplier is eliminated from the system, so that the matrix stays symmetric and positive definite. For this to be cheap, the matrix $\int \mu_i \varphi_j \, dA$ of the dependent unknowns must be diagonal.

**Linear elements** have one multiplier per vertex, a combination of the barycentric coordinates $\lambda$ on each face for which $\int \mu_i \lambda_j \, dA = 0$ if $i \neq j$. On a face covered entirely, it is $\mu_1 = 3\lambda_1 - \lambda_2 - \lambda_3$.

**Quadratic elements** need multipliers that contain all linear functions. Functions of this kind for all six nodes of a triangle do not exist {{#cite lamichhane2006higher}}. The common remedies for solids contain only constants {{#cite popp2012mortar}}, for which theory loses half an order in
the flux. Therefore only the vertices get a multiplier, the continuous linear function $\lambda_i$, as proposed by {{#cite lamichhane2006higher}}. The mid-edge values stay unknowns. The function of a vertex becomes

$$
\tilde\varphi_i = \varphi_i + \sum_e c_{ie} \, \varphi_e ,
\qquad
\int_\Gamma \tilde\varphi_i \, \lambda_j \, dA = 0 \quad (j \neq i)
$$

with the functions $\varphi_e$ of the edges at the vertex. On flat faces that are covered entirely, $c_{ie} = 1/12$. The library solves the small system for $c_{ie}$ at each vertex, so that the matrix is diagonal on curved and partly covered faces too. The nodal value at a mid-edge node is
then $u_e = x_e + \sum_i c_{ie} u_i$ with the unknown $x_e$.

With the matrix $T$ that gives all nodal values $u = T x$ from the remaining unknowns, the system becomes $T^T K T x = T^T f$.

## Integration

The integrands have kinks along the edges of both meshes. Ignoring this fails for partly covered faces, however many points the rule has {{#cite farah2015segment}}. So each pair of faces is projected along the normal of the dependent face, the
common part of both triangles is divided into triangles, and a rule of degree 5 is used on each. Both sides use the same points. On curved faces, the points are found on the real faces, but the common part is bounded by straight lines between the corners.

Two faces belong together if they are closer than a tenth of the longest edge of the dependent face and the angle between their normals is above 120°.

## Edges of the tie

Some vertices of the dependent surface cannot have a multiplier: those with a prescribed value, those that an earlier tie uses, and those whose surroundings the other side hardly covers. Dropping the multiplier alone would lose constants and linear functions near the edge. Instead, it is added to those of
neighbours with the weights that extrapolate linear functions to the vertex {{#cite lamichhane2006higher}}. So several ties can meet at an edge, and a tie can end at a surface with a prescribed temperature. A flux that varies linearly passes exactly if two rows of
vertices without such a restriction are left, and a uniform one if there is one vertex. Without any near, the mesh is refused.

## Curved surfaces and gaps

Two meshes of one curved surface do not coincide. There are small gaps and overlaps, and a rotation of the whole body, $u = \omega \times x$, would satisfy the condition only if the coordinates do. So the dependent surface is moved once, before anything is calculated, until

$$
\int_\Gamma \mu \, (x_d - x_i) \, dA = 0
$$

holds for all multipliers. Moving nodes for this purpose goes back to {{#cite puso2004mortar}}. The library first moves the surface by a field that is linear on each face, and then the vertices by the small rest. Mid-edge nodes of the adjacent edges go along, so that straight edges stay straight.
This also closes a uniform gap, for example where the thickness of an adhesive was left out.

A uniform flux does not pass a curved interface exactly, because the integrals on both sides differ slightly. This error vanishes with refinement.

## Ties with a conductance

With a conductance $h$, there is no condition. The flux $h\,(T_d - T_i)$ enters the equations directly:

$$
\int_\Gamma h \, (T_d - T_i) \, (v_d - v_i) \, dA .
$$

For values of $h$ much larger than $k$ divided by the element size, this term forces two functions to agree that cannot. The error then grows, and iterative solvers take longer. Such a joint hardly resists heat; use a tie without conductance. Nitsche's method, which
{{#cite luthen2018improved}} analyse for boundaries with any conductance, would avoid this.

## Which side depends

- The surface that lies entirely on the other one should be the dependent one, for example that of a chip on a board.
- Otherwise choose the finer one. Both choices have the same order, but a coarse dependent surface follows less detail.
- A surface with prescribed values at all its vertices cannot depend on another one.

# Linear solvers

Almost all computing time and memory goes into solving $\mathbf K \mathbf x = \mathbf f$ with a large, sparse, symmetric positive
definite matrix. The formulation keeps this property on purpose, so that one family of solvers serves all physics.

## Constraints

Prescribed values and supports are eliminated from the system. Writing the full vector as
$\mathbf u = \mathbf T \hat{\mathbf u} + \mathbf g$ with the remaining unknowns $\hat{\mathbf u}$ gives

$$ \mathbf T^T \mathbf K \mathbf T\, \hat{\mathbf u} = \mathbf T^T (\mathbf f - \mathbf K \mathbf g) . $$

This transformation reduces the number of equations and can be carried out during element assembly
{{#cite shephard1984linear}}. The alternatives are worse here: penalty terms degrade conditioning and satisfy the constraint only
approximately, and Lagrange multipliers make the matrix indefinite.

A body that can still move freely has a singular matrix. A failed factorization is not a reliable sign of this, because
rounding can turn a zero pivot into a tiny positive one. Farhat and Géradin combine geometric with algebraic information
for this reason {{#cite farhat1998general}}. For each connected part, the design checks which of the six rigid-body motions its
supports leave free, before any factorization, so that the missing support can be named.

## Sparse Cholesky factorization

A direct solver is robust against thin parts and large stiffness ratios, and once factorized it solves further right-hand
sides cheaply. Modern implementations group columns with equal sparsity into dense blocks {{#cite ng1993block}}. The library
builds on the Rust linear algebra library faer {{#cite kazdadi2026faer}}.

Memory depends on the order of elimination:

- **Minimum degree** orderings eliminate the least connected unknown first. AMD does this with cheap approximate degrees
  {{#cite amestoy1996approximate}}.
- **Nested dissection** splits the mesh with a small separator, orders both halves first and the separator last, and repeats.
  It is asymptotically optimal on regular 2D grids {{#cite george1973nested}} and efficient for any graph class with small separators
  {{#cite lipton1979generalized}}.

For 3D meshes with $N$ unknowns, nested dissection needs $O(N^{4/3})$ memory and $O(N^2)$ operations
{{#cite cambier2020algebraic}}. Well-shaped meshes have good separators that can be found from node coordinates alone
{{#cite miller1998geometric}}; multilevel graph methods also work without coordinates {{#cite karypis1998fast}}.

The simplest geometric variant cuts at a plane across the longest side of the bounding box. We measured it with faer 0.24 on
Tet10 elasticity, using 8 threads of an Apple M4 Pro:

| Model | Unknowns | Ordering | Factor | Factorization time |
|---|---|---|---|---|
| Cube | 202 000 | AMD | 4.1 GB | 18.5 s |
| Cube | 202 000 | Coordinate nested dissection | 2.5 GB | 8.8 s |
| Plate, 8:8:1 | 214 000 | AMD | 2.3 GB | 6.8 s |
| Plate, 8:8:1 | 214 000 | Coordinate nested dissection | 1.8 GB | 4.2 s |
| Cube | 971 000 | Coordinate nested dissection | 22 GB (predicted) | not run |

These are regular meshes; the advantage on irregular assemblies may differ. The last row shows the limit of direct solvers: from a
few hundred thousand unknowns upwards, an iterative method is needed. The factor size is known before any numerical work,
so the choice can be based on predicted memory.

## Conjugate gradients

The conjugate gradient method {{#cite hestenes1952methods}} needs only matrix-vector products, but its iteration count grows with
the square root of the condition number. That number grows like $h^{-2}$ under uniform refinement
{{#cite kamenski2014conditioning}}. Diagonal scaling repairs the effect of non-uniform element volumes, not this growth.

Incomplete Cholesky factorization is a stronger preconditioner. Its existence is guaranteed for M-matrices
{{#cite meijerink1977iterative}}, which elasticity matrices generally are not; shifted {{#cite manteuffel1980incomplete}} and
robust {{#cite ajiz1984robust}} variants exist for the general positive definite case.

For thin parts, simple preconditioning is not enough. With 3×3 block-diagonal preconditioning, the cube above took 1225 iterations
to reach a relative residual of $10^{-10}$. The plate was still at 0.17 after 2112 iterations.

**When to stop.** A residual should be judged relative to the size of matrix, solution and right-hand side, that is, as a
backward error {{#cite arioli1992stopping}}:

$$ \eta = \frac{\lVert \mathbf f - \mathbf K \mathbf x \rVert}{\lVert \mathbf K \rVert \lVert \mathbf x \rVert + \lVert \mathbf f \rVert} . $$

Comparing the residual with $\mathbf f$ alone would reject correct results. Errors in the last digit of the solution,
$\varepsilon \approx 10^{-16}$, already leave a residual of the order $\varepsilon \lVert \mathbf K \rVert \lVert \mathbf x \rVert$,
which can be far larger than $\varepsilon \lVert \mathbf f \rVert$. Take a copper bar with a uniform temperature of 293.15 K, divided into 25 600 cells of
0.1 mm and cooled at one end with 10 W/(m² K), and solve for absolute temperatures. Errors in the last digit of the temperatures give $\lVert \mathbf f - \mathbf K \mathbf x \rVert / \lVert \mathbf f \rVert \approx 2 \cdot 10^{-8}$,
but $\eta = 10^{-16}$. The library reduces this effect by solving relative to the middle of the given temperatures, but it remains wherever the solution is far from this value. It accepts a direct solution if $\eta \le 10^{-14}$ in the maximum norm, which detects a broken factorization.

A body that nothing holds needs a separate check. Rounding can leave a tiny positive last pivot, and the huge solution that follows has a small $\eta$.
The library therefore rejects a pivot below $10^{-11}$ of its diagonal entry. In exact arithmetic this ratio is at least the inverse condition number
of the matrix scaled to a unit diagonal, so rounding would affect the fifth digit of such a solution.

Even then, a small residual does not guarantee a small error, which can be larger than $\eta$ by about twice the condition number. The error in the energy norm can
be estimated from quantities the iteration computes anyway {{#cite meurant2021accurate}}.

## Multigrid

Multigrid removes the growth of the iteration count by correcting smooth errors on coarser levels. Smoothed aggregation
{{#cite vanek1996algebraic}} {{#cite vanek2001convergence}} builds these levels from the matrix and from vectors that the operator barely
resists: constants for conduction, the six rigid-body motions for elasticity.

Supplying the rigid-body motions matters. In published tests with about 60 000 and 80 000 unknowns, they reduced the iteration count
by a factor of three to four, and storing the matrix in 3×3 blocks recovered the extra memory they need
{{#cite demidov2022efficient}}.

Quadratic elements are harder. In one study of a quadratic vector Laplacian, standard algebraic multigrid lost efficiency with
refinement, while treating linear and quadratic unknowns separately kept the count constant {{#cite yang2015algebraic}}. A natural hierarchy for
Tet10 is therefore to go first to linear elements on the same mesh and to aggregate from there. We found no publication that tests
this exact combination, so it has to be confirmed by measurement.

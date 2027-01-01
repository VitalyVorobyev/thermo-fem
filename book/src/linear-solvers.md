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

The library uses nested dissection from node coordinates:

1. Sort the nodes of a part along each axis. Nodes below a cut with a neighbour above it, or the other way round, form a separator. A single sweep gives its size for every cut, and the smallest one is taken, as long as no side gets more than 70 % of the nodes. More equal sides are preferred.
2. In irregular meshes, such a separator is ragged. Nodes leave it if none or one of their neighbours has to replace them, as long as this makes the separator smaller or the sides more equal, within the same limit.
3. Take the axis with the best result, and repeat in both sides.

The factor for quadratic elasticity, as predicted by faer 0.24, compared with AMD and with the multilevel graph method in the Rust library `feral-metis` 0.4:

| Model | Unknowns | AMD | Graph method | Library |
|---|---|---|---|---|
| Cube | 73 000 | 1002 MB | 585 MB | 560 MB |
| Plate, 20:20:1 | 98 000 | 372 MB | 372 MB | 359 MB |
| Bar, 50:1:1 | 97 000 | 354 MB | 279 MB | 264 MB |
| Thin ring | 66 000 | 243 MB | 192 MB | 235 MB |
| Board with a bonded part, unstructured | 99 000 | 431 MB | 357 MB | 329 MB |
| Pressed module, unstructured | 82 000 | 921 MB | 625 MB | 632 MB |
| Two blocks, unstructured | 83 000 | 588 MB | 414 MB | 405 MB |
| Assembly with three parts, unstructured | 67 000 | 432 MB | 322 MB | 308 MB |

For plates and shells one cell thick, both orders are within about 5 % of each other. AMD is better for wires, coils, thin strips and other parts that are only a few cells thick, by up to a factor of about two, and for very small meshes. All these have small factors. If the predicted factor is below 300 MB, the library therefore tries AMD as well and keeps the better order.

Larger problems on an Apple M4 Pro:

| Model | Unknowns | Ordering | Factor | Factorization time |
|---|---|---|---|---|
| Cube | 202 000 | AMD | 4.6 GB | 11.5 s |
| Cube | 202 000 | Library | 2.3 GB | 4.2 s |
| Plate, 8:8:1 | 217 000 | Library | 1.5 GB | 2.5 s |
| Cube | 986 000 | Library | 20.6 GB (predicted) | not run |

The whole calculation for the cube with 202 000 unknowns takes 5 s and 3.8 GB on the same computer, which has 8 fast and 4 efficient cores:

| Step | Time |
|---|---|
| Checks of mesh and model, assembly | 0.14 s |
| Order of elimination | 0.48 s |
| Factorization | 4.2 s |
| Solution, and for each further load | 0.11 s |
| Stress in the elements and at the nodes | 0.08 s |

`just bench` in the repository repeats this measurement.

Memory grows faster than the number of unknowns, which is the limit of direct solvers: from a
few hundred thousand unknowns upwards, an iterative method is needed. The factor size is known before any numerical work,
so the choice can be based on predicted memory.

## Conjugate gradients

The conjugate gradient method {{#cite hestenes1952methods}} needs only matrix-vector products, but its iteration count grows with
the square root of the condition number. That number grows like $h^{-2}$ under uniform refinement
{{#cite kamenski2014conditioning}}. Diagonal scaling repairs the effect of non-uniform element volumes, not this growth.

Incomplete Cholesky factorization is a stronger preconditioner. Its existence is guaranteed for M-matrices
{{#cite meijerink1977iterative}}, which elasticity matrices generally are not; shifted {{#cite manteuffel1980incomplete}} and
robust {{#cite ajiz1984robust}} variants exist for the general positive definite case.

For heat conduction, the library offers conjugate gradients with diagonal scaling (`ConjugateGradients`). On quadratic elements, incomplete Cholesky factorization needed a third of the iterations
but no less time, because its triangular solves run on one thread, and doubled the memory. The number of iterations grows with the number of elements across the model, and much more with flat elements or thin layers of a good conductor:

| Model | Nodes | Direct solver | Conjugate gradients |
|---|---|---|---|
| Cube | 223 000 | 3.2 s, 1.35 GB | 0.8 s, 710 iterations |
| Cube | 1 020 000 | 10.8 GB (predicted) | 4.7 s, 1150 iterations |
| Plate, 200:200:1, cells 10:1 | 481 000 | 2.5 s, 0.6 GB | 18 s, 11 900 iterations |
| Board with 1 mm cells and a copper layer of 1 mm | 78 000 | 0.7 s | 0.3 s, 550 iterations |
| The same with 35 µm of copper | 78 000 | 0.7 s | 3.2 s, 7070 iterations |

So the direct solver is better for thin parts, whose factor is small. A compact model with a thin layer, such as a board with copper foil, has a large factor and also needs many iterations. There, the direct solver is better as long as there is enough memory. It is also better for many load cases or time steps, because an existing factor gives another solution in 0.2 s for the smaller cube, against 0.8 s for another iteration.
The command-line program (`Automatic` in the library) uses it for temperatures up to a predicted factor of 2 GB, and conjugate gradients beyond that, unless `--solver` says otherwise.
Both meet the same limit for the backward error, given below. With flat cells or strongly different conductivities, conjugate gradients end closer to it, and their error can be much larger than that of the direct solver.

For thin elastic parts, simple preconditioning is not enough. With 3×3 block-diagonal preconditioning, the elastic cube with 202 000 unknowns took 1225 iterations
to reach a relative residual of $10^{-10}$. The plate was still at 0.17 after 2112 iterations.

**When to stop.** A residual should be judged relative to the size of matrix, solution and right-hand side, that is, as a
backward error {{#cite arioli1992stopping}}:

$$ \eta = \frac{\lVert \mathbf f - \mathbf K \mathbf x \rVert}{\lVert \mathbf K \rVert \lVert \mathbf x \rVert + \lVert \mathbf f \rVert} . $$

Comparing the residual with $\mathbf f$ alone would reject correct results. Errors in the last digit of the solution,
$\varepsilon \approx 10^{-16}$, already leave a residual of the order $\varepsilon \lVert \mathbf K \rVert \lVert \mathbf x \rVert$,
which can be far larger than $\varepsilon \lVert \mathbf f \rVert$. Take a copper bar with a uniform temperature of 293.15 K, divided into 25 600 cells of
0.1 mm and cooled at one end with 10 W/(m² K), and solve for absolute temperatures. Errors in the last digit of the temperatures give $\lVert \mathbf f - \mathbf K \mathbf x \rVert / \lVert \mathbf f \rVert \approx 2 \cdot 10^{-8}$,
but $\eta = 10^{-16}$. The library reduces this effect by solving relative to the middle of the given temperatures, but it remains wherever the solution is far from this value. It accepts a solution if $\eta \le 10^{-14}$ in the maximum norm, which detects a broken factorization and ends the iteration.

A body that nothing holds needs a separate check. Rounding can leave a tiny positive last pivot, and the huge solution that follows has a small $\eta$.
The library therefore rejects a pivot below $10^{-11}$ of its diagonal entry. In exact arithmetic this ratio is at least the inverse condition number
of the matrix scaled to a unit diagonal, so rounding would affect the fifth digit of such a solution.
Conjugate gradients have no pivots. Their coefficients form a tridiagonal matrix. In exact arithmetic, its smallest eigenvalue approaches from above the smallest one of the scaled matrix whose eigenvector the load contains. Rounding changes that part of the solution by a few $\varepsilon$ divided by the eigenvalue.
Below $10^{-11}$, the solution is rejected. The direct solver accepts weaker supports, because its pivot is larger than the eigenvalue by up to about the number of nodes. In large models, its solutions can then be wrong by 0.1 % or more, too. A singular matrix whose load is balanced goes unnoticed, as the load does not contain the eigenvector; for heat conduction, the library checks beforehand that every part is held.
Steps of Newton's method for radiation have no such limit, because the next step corrects the error. The iteration only ends when the changes are negligible, or when they no longer decrease and the equations are fulfilled up to rounding. If rounding makes the corrections much too small, it does not get there and reports that.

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

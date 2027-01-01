# Heat conduction

## Discrete problem

With shape functions $N_i$, the [weak form](governing-equations.md#heat-conduction) becomes
$\mathbf C \dot{\mathbf T} + \mathbf K \mathbf T = \mathbf f$ with

$$ C_{ij} = \int_\Omega \rho c_p N_i N_j \,dV, \qquad
K_{ij} = \int_\Omega \nabla N_i \cdot \mathbf k \nabla N_j \,dV + \int_{\Gamma_h} h N_i N_j \,dA . $$

$\mathbf C$ is positive definite. $\mathbf K$ is positive definite once every connected body is linked to a known temperature,
through a prescribed value, convection, radiation or an interface to such a body. Without that link a steady temperature is
undetermined, and the problem is rejected. Bodies that share only an edge or a node do not count as linked: such a contact has no area,
and the heat through it would depend on the mesh.

Orthotropic conductivity is given in material axes and rotated to global axes, $\mathbf k = \mathbf R\, \mathbf k_m \mathbf R^T$. Circuit
boards need this: they conduct far better in their plane than through their thickness.

## Interfaces with finite conductance

Two parts pressed together touch only at some points. The heat flux through the joint is proportional to the temperature jump:

$$ q = h_c\,(T_1 - T_2) . $$

The mesh carries this as pairs of coincident faces with separate nodes. With $H_{ij} = \int h_c N_i N_j \,dA$, each pair adds

$$ \mathbf K_c = \begin{bmatrix} \mathbf H & -\mathbf H \\ -\mathbf H & \mathbf H \end{bmatrix}, \qquad
\mathbf x^T \mathbf K_c \mathbf x = \int h_c\,(T_1 - T_2)^2 \,dA \ge 0 . $$

The matrix stays symmetric and positive semi-definite, and equal temperatures on both sides exchange no heat. Elements of this kind are
used for coupled thermo-elastic fracture {{#cite sapora2014coupled}}, where conductance changes as the joint opens. With constant conductance
those coupling terms vanish. Well-posedness and error estimates for diffusion with contact resistance are given by Ben Belgacem and co-authors
{{#cite benbelgacem2015finite}}.

A very large $h_c$ acts like a penalty and degrades the conditioning. In a wall of two layers with elements of size $\ell$, the error from rounding is
10⁻¹¹ of the temperature difference at $h_c \ell / k = 10^6$, and it grows in proportion to $h_c$. This is the difference in the whole model: next to parts at very different temperatures, small differences across a stiff joint are less accurate. If the parts differ, the one with the larger $\ell / k$ counts. For a perfect bond, let
both parts share their nodes. The other extreme matters if the joint alone fixes the temperature of a part: below about $h_c \ell / k = 10^{-8}$ this temperature loses accuracy, and with
still smaller values the matrix can no longer be told from a singular one, which the solver reports.

Where the joint ends inside a body, the nodes of its edge stay shared, and so the temperature cannot jump there. This constraint makes the joint conduct too well next to the edge, by an amount that decreases only in proportion
to the element size, also with quadratic elements. Refine the mesh there; a strip of the joint that is one linear element wide has no nodes away from its edges and stays bonded, which is reported only if it is not connected to a wider part of the joint. Where the joint reaches the surface of the body, both sides separate completely.

### Which value to use

Conductance is the least certain number in most thermal models. For flat, rough metal surfaces with contact pressure $P$, a widely
used correlation is

$$ \frac{h_c\,\sigma}{k_s\, m} = 1.25 \left( \frac{P}{H_c} \right)^{0.95} , $$

with combined roughness $\sigma$, combined surface slope $m$, harmonic mean conductivity $k_s$ and microhardness $H_c$
{{#cite yovanovich2005four}}. It goes back to Cooper, Mikic and Yovanovich {{#cite cooper1969thermal}}. A filler of thickness $t$ and
conductivity $k$ adds the resistance $t/k$ in series; a gas gap conducts in parallel {{#cite savija2003review}}.

Bolted joints are much worse than this ideal, because bolts press only locally. Measurements on small bolted aluminium blocks in air gave about
6000 W/(m² K) bare and 1160 W/(m² K) with a 0.2 mm silicone layer {{#cite yeh2001experimental}}. Large plates with bolts at the edge can be
far lower away from the bolts. Vary the value over its plausible range before trusting a result.

## Conductivity that depends on temperature

The conductivity of a region can be a table over temperature, linear in between. Then $\mathbf K(\mathbf T)\, \mathbf T = \mathbf f$ is nonlinear. The derivative

$$ J_{ij} = K_{ij}(\mathbf T) + \int_\Omega \nabla N_i \cdot \mathbf k'(T)\, \nabla T \, N_j \,dV $$

is not symmetric, so the [solvers](linear-solvers.md) for symmetric matrices cannot factorize it. Repeated solutions with $\mathbf K(\mathbf T)$ alone approach the solution, but each one only
reduces the error by about the relative change of the conductivity across the model. The library uses Newton's method with the exact derivative instead. Each step is calculated with the method of generalized minimal residuals (GMRES)
{{#cite saad1986gmres}}, which needs no symmetry, with the factorization of $\mathbf K(\mathbf T)$ as its preconditioner. Radiation enters the factorized matrix, because its derivative is symmetric.

A full step can be too long if the conductivity varies strongly. With the preconditioner $\mathbf M$ and the part $\alpha$ of the step $\mathbf d$, the residual $\mathbf r$ must fulfil

$$ \lVert \mathbf M^{-1} \mathbf r(\mathbf T + \alpha \mathbf d) \rVert \le (1 - 10^{-4} \alpha) \lVert \mathbf M^{-1} \mathbf r(\mathbf T) \rVert , $$

otherwise $\alpha$ is halved. Where the conductivity is smooth, a sufficiently short step always passes {{#cite eisenstat1994globally}}. Two measures reduce the number of short steps:

- For one material without sources, $\Theta = \int k \,dT$ satisfies a linear equation (Kirchhoff's transformation). So the step is taken along $\Theta$ at every node, with $\Delta\Theta = \alpha\, k(T)\, d$. At a joint of several materials, $k$ is the sum of theirs,
  and in an orthotropic one the sum of the three conductivities. For short steps, this is the same as $\Delta T = \alpha\, d$.
- If less than a tenth of a step passes, the calculation starts again with tables whose variation is reduced: each conductivity is multiplied by $(\bar k / k)^{1 - p}$, where $\bar k$ is a mean value of the table. From the solution for $p = 0$, $p$ rises to 1 in stages, and
  every stage starts at the solution of the one before.

In test slabs, tables similar to those of copper and sapphire at low temperature, and changes by a factor of 3 within 10 K, always led to a solution, mostly within 10 steps and at most in about 25. With a factor of 10 within 10 K, about one case in seven failed on coarse meshes, and with 100 more.
Such a failure is reported as an error. The reason is the discrete equations: where an element spans more than about $2k/k'$ in temperature, warming one of its corners can reduce the heat that flows away from it. A table with a less abrupt change helps, and for moderate factors a finer mesh.

**A solution on a coarse mesh can still be far from the truth, and nothing reports this.** In a slab from 280 K to 400 K with 6 linear elements across, each spans 20 K. If the conductivity falls 10-fold between 300 K and 310 K, the heat flow is about 10 % too small, and with a 100-fold fall it is only about a quarter of the
correct one. So the elements must resolve the temperature range of a steep change: repeat the calculation with a finer mesh.

**What is known about the solution.** If $k$ is bounded and changes at a bounded rate, the continuous problem has exactly one solution {{#cite hlavacek1994galerkin}}. For smooth $k$ and fine enough meshes, so has the
discrete one, with the same orders of convergence as for constant conductivity, and the quadrature rules of the [constant case](elements.md#quadrature) suffice {{#cite abdulle2012priori}}. On coarse meshes, several discrete solutions
can exist {{#cite andre1996uniqueness}}. For tables, whose slope jumps, these results on the discrete solution do not hold as they stand. In our tests with a fine enough mesh, the error still falls with the expected order.

The table must cover every temperature in the region. While the iteration is on its way, it may leave the table, and the value at its end is used. If the solution is outside, also at a [stage](time-integration.md) within a time step, this is an error: a conductivity that is
continued without notice would look like a result.

The [linear response](#linear-response) uses the same exact derivative.

## Radiation to the surroundings

A small convex surface at $T$ in large surroundings at $T_\infty$ loses the net flux $\varepsilon\sigma(T^4 - T_\infty^4)$
{{#cite modest2022radiative}}. This makes the problem nonlinear. Newton's method uses

$$ R_i = \int_{\Gamma_r} \varepsilon\sigma\,(T^4 - T_\infty^4)\, N_i \,dA, \qquad
J_{ij} = \int_{\Gamma_r} 4\,\varepsilon\sigma\, T^3 N_i N_j \,dA . $$

The tangent is symmetric and positive semi-definite, so the same linear solvers apply. The flux increases with temperature, so the
discrete solution is unique. The steady problem in three dimensions has been analysed in this form, as an equivalent minimisation problem
solved with Newton iteration {{#cite liu2009numerical}}. Residual and tangent must use the same quadrature rule, otherwise quadratic
convergence is lost.

The iteration starts from a uniform temperature at least as high as every given one, and high enough for the radiating surfaces together to emit all heat supplied. Starting too
low is worse: next to 4 K, the tangent of radiation nearly vanishes. If the matrix cannot be told from a singular one, because a small heated part is much hotter than the rest, the iteration
starts again where the weakest radiating surface alone would emit all heat. Far above the solution, where radiation dominates, a step
multiplies the temperature by about 3/4. Close to it, each error is proportional to the square of the previous one. In between, a step can be too long. Let $\phi(t)$ be the minimised function along the
step, with $0 \le t \le 1$. $\phi''$ is a convex function of $t$, and Newton's method chooses the step such that $\phi'(0) = -\phi''(0)$. The step is halved until its end $s$ satisfies
$\phi'(s) \le \phi''(0)/2$. Convexity then gives $\phi(s) \le \phi(0) - s\,\phi''(0)/3$, so every step brings $\phi$ closer to its minimum, the solution.
As $\phi$ only decreases, the iterates stay in a bounded region, where $\phi''$ is bounded too. As long as the tangent also stays away from a singular matrix, $s$ cannot become arbitrarily small, and the iteration converges. A part
held by radiation alone must therefore not come close to 0 K. Once a step changes the temperature by less than
10⁻⁴ of its value, it is not checked, because Newton's method then converges by itself and rounding could decide the check.

Weak radiation may be all that fixes the temperature of a part. Then rounding errors matter, and they follow the distance of the temperatures from the value that counts as zero. This value is therefore the
middle of the current iterate. It cannot suit separate parts with very different temperatures: of two copper strips 0.02 mm thick with $\varepsilon = 0.02$ at one end only, at 301.5 K and 3000 K, the colder one is wrong by up to about 0.1 K, depending on the mesh. With a
thickness of 1 mm, it is less than 10⁻⁴ K. Solve such parts separately.

If more heat is removed than the surroundings can supply, there is no steady state. The equations, continued to negative temperatures with $|T|\,T^3$ in place of $T^4$, still have a solution, which
is reported as an error.

### Linear response

A small change of the loads changes the solution in proportion. With the tangent $\mathbf J$ at the solution, a change $\delta T_\infty$ of the surroundings, and a change
$\delta \mathbf f$ of the other loads, the change of temperature follows from

$$ (\mathbf K + \mathbf J)\, \delta \mathbf T = \delta \mathbf f + \int_{\Gamma_r} 4\,\varepsilon\sigma\, T_\infty^3\, \delta T_\infty\, \mathbf N \,dA . $$

This is the exact derivative of the discrete solution. Responses to several changes add up, but only as long as the temperature changes little compared with its absolute value.

### Compared with a film coefficient

Replacing radiation by the constant film coefficient $4\varepsilon\sigma T_\infty^3$, about 5.7 W/(m² K) for a black surface at
20 °C, is common. At 20 °C ambient, it underestimates the flux by about 5 % at 10 K above ambient, 10 % at 20 K and 22 % at 50 K. The coefficient itself is comparable to
natural convection in air, so radiation is not negligible for painted or anodized housings.

**Limit.** Surfaces that see each other at different temperatures, such as the inside of a lens barrel, exchange radiation directly. A
solution does not contain this exchange. Only the [view factors](surface-radiation.md) for it are available, from Rust. Two close, parallel faces can be modelled as an interface with
$h_c = 4\sigma \bar T^3 / (1/\varepsilon_1 + 1/\varepsilon_2 - 1)$.

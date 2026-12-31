# Time integration

The system $\mathbf C \dot{\mathbf T} + \mathbf K \mathbf T = \mathbf f$ is stiff: small elements react within microseconds, while a housing warms up
over hours. Explicit methods would need steps as short as the fastest element, so only implicit methods are considered.

## Choice of method

| Method | Order | Damps the fastest modes | Linear solves per step |
|---|---|---|---|
| Backward Euler | 1 | yes | 1 |
| Crank–Nicolson | 2 | no | 1 |
| BDF2 | 2 | yes | 1, needs a starting procedure |
| TR-BDF2 | 2 | yes | 2 with the same matrix |

**Crank–Nicolson** hardly damps the fastest modes; it flips their sign at each step. After a sudden change this appears as ringing. The established cure is to
begin with a few backward Euler steps, which goes back to Rannacher {{#cite rannacher1984finite}} and was analysed further by Giles and Carter
{{#cite giles2006convergence}}. The start has to be repeated after every jump in the load.

**TR-BDF2** takes a trapezoidal stage followed by a second-order backward difference stage within one step. It is second order, damps fast modes strongly,
needs no history, and contains an error estimate {{#cite hosea1996analysis}}. It belongs to the diagonally implicit Runge–Kutta methods, whose
strongly stable members for stiff systems were studied by Alexander {{#cite alexander1977diagonally}}.

TR-BDF2 is the default, and backward Euler serves as a simple, robust reference.

## TR-BDF2 for the heat equation

With $\gamma = 2 - \sqrt 2$, $d = \gamma/2$, $w = \sqrt 2/4$ and $\mathbf r = \mathbf f - \mathbf K \mathbf T$, one step of size $\Delta t$ is

$$ (\mathbf C + d\,\Delta t\,\mathbf K)\, \mathbf T_\gamma = \mathbf C \mathbf T_n + d\,\Delta t\,(\mathbf r_n + \mathbf f_\gamma) $$

$$ (\mathbf C + d\,\Delta t\,\mathbf K)\, \mathbf T_{n+1} = \mathbf C \mathbf T_n + w\,\Delta t\,(\mathbf r_n + \mathbf r_\gamma) + d\,\Delta t\,\mathbf f_{n+1} $$

Both stages share one matrix, so a single factorization serves the whole step and all later steps of equal size. The error estimate should be passed
through the same matrix once more, because the raw estimate greatly exaggerates the error of stiff components {{#cite hosea1996analysis}}:

$$ (\mathbf C + d\,\Delta t\,\mathbf K)\, \mathbf E = \Delta t \left( \tfrac{4w-1}{3}\, \mathbf r_n - \tfrac13\, \mathbf r_\gamma + \tfrac{2d}{3}\, \mathbf r_{n+1} \right) . $$

Time-dependent prescribed temperatures enter through both $\mathbf K$ and $\mathbf C$: free nodes receive heat from the warming of their prescribed neighbours.
Both stages use the prescribed values at their own times, which keeps the second order.

## Heat over time

The last stage writes a step as $\mathbf C (\mathbf T_{n+1} - \mathbf T_n) = \Delta t\, (w\, \mathbf r_n + w\, \mathbf r_\gamma + d\, \mathbf r_{n+1})$. The same weights applied to the
heat flows through surfaces and from sources therefore give heat amounts that match the heat stored up to rounding. At a node with a prescribed temperature,
the equation does not hold by itself; the difference between its two sides is the heat supplied there.

If a prescribed temperature jumps, its nodes take the new value at once and the others keep theirs. The heat for this is
$\sum_a \Delta T_a \int \rho c_p N_a\, dV$ over the nodes $a$ that jump. It belongs to the finite size of the elements and vanishes as the mesh is refined.

## Step size

A warm-up curve passes from seconds to hours, so a fixed step wastes most of its effort. Step sizes follow from the error estimate; filter-based
controllers make the sequence smoother {{#cite soderlind2003digital}}. With a direct solver each new step size costs a factorization. Steps are therefore
taken from a ladder of factors of two and changed only when it pays off. Load jumps must coincide with the start of a step.

## Steps can also be too small

With a consistent capacity matrix, very small steps after a sudden temperature change give temperatures slightly outside the physical range near the
surface. The effect has long been known and depends on how the capacity matrix is formed {{#cite rank1983importance}}. The semi-discrete problem with
consistent mass cannot satisfy a maximum principle at all {{#cite thomee2008existence}}. For linear elements, sufficient lower bounds on the step are known
{{#cite li2013maximum}}. In one dimension with backward Euler,

$$ \Delta t \ge \frac{\rho c_p\, \ell^2}{6 k} $$

with element size $\ell$. Minimum steps for quadratic elements have also been derived {{#cite cui2016timestep}}. The overshoot is local and decays. Refining the
mesh at the surface, or replacing the jump by a short ramp or a film condition, removes it.

Lumping the capacity matrix by row sums avoids the problem for Tet4 but is **wrong for Tet10**: the integral of a corner shape function over the element is
$-V/20$, so corners would receive negative heat capacity. Mass-lumped quadratic tetrahedra need additional nodes {{#cite geevers2018new}}. Diagonal scaling
{{#cite hinton1976note}} gives positive values but loses accuracy. Tet10 therefore always uses the consistent matrix.

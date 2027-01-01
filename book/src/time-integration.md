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

## Radiation in a time step

With radiation, $\mathbf r$ also contains the flux $\mathbf q(\mathbf T)$ from the surroundings, and each stage has to solve

$$ \mathbf A \mathbf T - s\, \mathbf q(\mathbf T) = \mathbf b, \qquad \mathbf A = \mathbf C + s\,\mathbf K, \quad s = d\,\Delta t . $$

These are again the equations for the minimum of a convex function, so [Newton's method with step control](heat-conduction.md#radiation-to-the-surroundings) finds the only solution. In one step the temperature, and with it the
tangent, changes little. A factorization is therefore used for many stages and steps, as long as each solution with it reduces the error at least tenfold and passes the same step control, and is then replaced by the one at the current temperature. The iteration
continues until only rounding is left, so that the heat balance below holds as without radiation. The error estimate uses the factorization at hand.

The overshoot of TR-BDF2 in [long steps](#long-steps-after-a-sudden-change) is worse with radiation: a body at 3000 K in surroundings of 4 K would get a negative absolute temperature, which is reported as an error. Automatic steps are
short enough while it cools quickly, and a step whose result is below 0 K by no more than ten times the tolerance is repeated with a shorter one. Backward Euler has no overshoot.

## Heat capacity that depends on temperature

The heat capacity per volume of a region can be a table over temperature, linear in between. The heat in the body is then the integral of the enthalpy $H(T) = \int c \,dT$, and every stage solves

$$ \int_\Omega N_i \left[ H(T) - H(T_n) \right] dV + d\,\Delta t\, \mathbf K(\mathbf T)\, \mathbf T = \text{known terms.} $$

With $\mathbf C(\mathbf T)\, \Delta\mathbf T$ in place of the enthalpy, heat would be lost or gained wherever $c$ varies within a step. The same problem is known from water in soil, whose storage varies with the pressure: only the form with the difference of the stored quantity conserves it exactly {{#cite celia1990general}}.
The integral of a table between two temperatures is calculated exactly at the same 4 or 14 points per element as for a constant $c$, so the [balance](#heat-over-time) of stored and supplied heat does not depend on the step size. In a test where all nodes leave a peak of 3000 times the usual heat capacity in a single step, it holds within 10⁻¹³.

Each stage takes [Newton's method with GMRES](heat-conduction.md#conductivity-that-depends-on-temperature), as for a variable conductivity. The factorization of an earlier step serves as the preconditioner until it no longer leads to a solution.
The iteration ends when the properties no longer change and GMRES has reduced the residual to 10⁻¹⁰ of the largest one of the stage, both after the preconditioner. The first condition alone is not enough: where $c$ and $k$ are constant over a range of temperatures, they do not notice a step of any length within it. If no part of a step helps with a new one either,
automatic steps become shorter, and a calculation with given steps ends with an error.

**Latent heat** is a peak of $c$ over the melting range, whose integral is the latent heat per volume. The front is then spread over the cells within this range. In a slab whose surface is 50 K above the melting temperature, with a peak that is 1 K wide and cells of 1/30 of the melted depth,
the heat absorbed was 1.3 % above that of the similarity solution for a sharp front. No step can miss a peak, because the enthalpy contains it even if the step passes it.

**The tables must cover every stage**, not only the end of a step. In long steps after a sudden change, the first stage of TR-BDF2 overshoots, and can leave a table although the solution does not. Shorter steps, automatic ones or backward Euler help.
Next to a surface that suddenly gets hot or cold, temperatures can also [overshoot because of the mesh](#steps-can-also-be-too-small), whatever the steps. Within quadratic elements, whose shape functions are partly negative, this begins with the jump itself: a wall that jumped from 300 K to 400 K
gave 287.6 K at an integration point, 12 % of the jump below the lowest temperature. So let tables reach beyond both ends of a jump by at least this share.
Only a very small excess counts as inside, 0.025 % of the absolute temperature or 0.1 K at 400 K: with automatic steps, a body that approaches the temperature of its surroundings passes it by a small part of the tolerance.

## Heat over time

The last stage writes a step as $\mathbf C (\mathbf T_{n+1} - \mathbf T_n) = \Delta t\, (w\, \mathbf r_n + w\, \mathbf r_\gamma + d\, \mathbf r_{n+1})$. The same weights applied to the
heat flows through surfaces and from sources therefore give heat amounts that match the heat stored up to rounding. At a node with a prescribed temperature,
the equation does not hold by itself; the difference between its two sides is the heat supplied there.

If a prescribed temperature jumps, its nodes take the new value at once and the others keep theirs. The heat for this is
$\sum_a \Delta T_a \int \bar c\, N_a\, dV$ over the nodes $a$ that jump, where $\bar c = \Delta H / \Delta T$ is the mean heat capacity per volume between the two temperatures at a point. It belongs to the finite size of the elements and vanishes as the mesh is refined.

The heat stored is computed from the temperatures alone. Its difference from the heat that entered shows how much rounding has changed the solution. To
keep this small, the calculation uses temperatures relative to the mean initial temperature, weighted with the heat capacity: with radiation or tables, this reference follows the temperature. With absolute values, rounding errors of $\mathbf K \mathbf T$ would act
as heat sources in thin layers with large conductance. In an insulated copper bar with layers of 0.5 µm that warms by 10 K in 1000 steps of one day, the remaining
error is 2·10⁻⁵ of the warming with TR-BDF2 and 7·10⁻⁴ with backward Euler, and the difference shows the same values.
A thin part behind a joint with zero conductance warms on its own. Its error is then small compared with the heat in the whole body, so the difference
hides it: such a layer of 1 µm showed 1.5·10⁻³ of its warming after 10⁶ s.

## Long steps after a sudden change

An exact solution approaches its new steady state from one side. In one step, a mode that decays as $e^{-\lambda t}$ is multiplied with TR-BDF2 by

$$ R(y) = \frac{1 - (\sqrt 2 - 1)\, y}{(1 + d\,y)^2}, \qquad y = \lambda\, \Delta t . $$

This is negative for $y > 1 + \sqrt 2 \approx 2.4$ and has its minimum $-(\sqrt 2 - 1)/2 \approx -0.21$ at $y = 4 + 3\sqrt 2 \approx 8.2$. A step much longer than the time constant
$1/\lambda$ of a body can therefore overshoot. For a body of nearly uniform temperature it is up to 21 % of the jump. Inside a body whose surface temperature jumps it
can be more, for example 28 % at the centre of a ball. A block at 400 K that cools in surroundings of 300 K reaches 279 K after one
step of 8.2 time constants, then 304 K and 299 K. The deviation shrinks at least by a factor of 4.8 in each step, so the steady state is not affected.

To follow the transition, take several steps per time constant after each jump. If only the later state matters, backward Euler is the safe choice for long steps: its factor
$1/(1 + y)$ is always positive.

## Step size

A warm-up curve passes from seconds to hours, so a fixed step wastes most of its effort. Automatic steps follow from the error estimate $\mathbf E$ of TR-BDF2.
Prescribed temperatures have no error, so its equation is solved for the free nodes only. The largest $|E_a|$ of all nodes must stay below a tolerance in kelvin;
otherwise the step is repeated with a smaller size.

For one mode, $\dot T = -\lambda T$, the estimate starts as $\tfrac{\gamma (1 - \gamma)}{6}\, (\lambda \Delta t)^3\, T \approx 0.04\, (\lambda \Delta t)^3\, T$, like the true error of the step, and is never below it for longer
steps. The errors of all steps add up, though. They number about $\varepsilon^{-1/3}$ for a tolerance $\varepsilon$, so the error of the result follows $\varepsilon^{2/3}$: a tolerance smaller by a
factor of 1000 needs 10 times as many steps and reduces the error 100 times. The way to judge a result is to repeat it with a smaller tolerance.

**Within a peak of the heat capacity**, a large error of the heat is a small one of the temperature. It stays in the body, though, and when the body leaves the peak, its temperature is wrong by the error of the heat divided by the lower $c$ there.
For the latent heat of water over 1 K, this is 300 times as much. So for each element, $\int c\, |E|\, dV / \int c_0\, dV$ must stay below the tolerance as well, where $c_0$ is the heat capacity without its peaks: wherever $c$ has lower values on both sides, the larger of the
two lowest ones. This is our own addition. In a test with a source that varies in time, a body that melts on the way then ends with the same error as one with constant $c$, 0.06 K for a tolerance of 0.1 K. Without it, the error was 1.7 K.
Where a front moves through a body, this takes more steps without a visible gain: 1.4 to 1.8 times as many for a peak that is 1 K wide, and 2 to 3 times for narrower ones. So do not make a peak much narrower than the result needs.
Low values count wherever they are in the table, also at temperatures that do not occur, so leave out parts of a table that are far from the problem.

If $c$ falls for good, as in metals that cool to a few kelvin, the same happens to an error more slowly. It grows by the ratio of the heat capacities, and the tolerance does not contain this: with a 50-fold fall and a tolerance of 0.1 K, the error reached 4 K.

With a direct solver each new step size costs a factorization. Steps are therefore the length of their interval divided by a power of two, and start at multiples of
themselves. The ends of intervals, where loads may jump and results are needed, are then met exactly, and matrices can be used again. The aim is half the tolerance, which
avoids most repetitions. Filter-based controllers make the sequence of steps smoother {{#cite soderlind2003digital}}, but would need more factorizations.

After a jump, the first step is estimated from the change of the heat flows at every node: a node with the rate $\lambda = K_{aa}/C_{aa}$ that starts to change by $\Delta r_a / C_{aa}$ is treated
as a mode of its own in the formula above. Nodes that move by less than the tolerance, $\Delta r_a / K_{aa}$, are ignored.

Loads are read only at the start, at 0.586 and at the end of a step, so a pulse between these times would go unnoticed. The course of a table is known: a step contains at
most one of its times, whose kink then shows in the estimate. The course of a function is not known. If it changes only for a while, place ends of intervals around the change, or use a
table. A smaller tolerance does not reveal a missed pulse.

The estimate does not see a jump of a *prescribed* temperature inside an interval either. The consistent capacity matrix passes such a jump on to the neighbouring nodes at once, whatever
the step size, which would falsify the result. Automatic steps therefore search functions for jumps by bisection and report them as errors. The search can miss a jump that is small compared
with the curvature of the function in the same step, and one that is reversed within the step. Jumps belong at the ends of intervals.

Every new length of an interval brings at least one new step size. Irregular output times therefore cost factorizations.

## Steps can also be too small

With a consistent capacity matrix, very small steps after a sudden temperature change give temperatures slightly outside the physical range near the
surface. The effect has long been known and depends on how the capacity matrix is formed {{#cite rank1983importance}}. The semi-discrete problem with
consistent mass cannot satisfy a maximum principle at all {{#cite thomee2008existence}}. For linear elements, sufficient lower bounds on the step are known
{{#cite li2013maximum}}. In one dimension with backward Euler,

$$ \Delta t \ge \frac{\rho c_p\, \ell^2}{6 k} $$

with element size $\ell$. Minimum steps for quadratic elements have also been derived {{#cite cui2016timestep}}. The overshoot is local and decays. With
given steps, it disappears if the mesh at the surface is fine enough for this condition. Automatic steps become shorter with the elements, so that refining the mesh does not help there. A ramp instead of the jump helps if it is long compared with the time
$\rho c_p \ell^2 / k$ of the first elements, and so does a moderate film coefficient.

In a body near 0 K, the overshoot can lead below absolute zero, which is reported as an error, with and without radiation. For example, a body at 4 K whose surface jumps to 300 K needs equal steps that satisfy the condition, or a slower change.

Lumping the capacity matrix by row sums avoids the problem for Tet4 but is **wrong for Tet10**: the integral of a corner shape function over the element is
$-V/20$, so corners would receive negative heat capacity. Mass-lumped quadratic tetrahedra need additional nodes {{#cite geevers2018new}}. Diagonal scaling
{{#cite hinton1976note}} gives positive values but loses accuracy. Tet10 therefore always uses the consistent matrix.

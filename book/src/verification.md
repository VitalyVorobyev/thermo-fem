# Verification method

*Verification* asks whether the equations are solved correctly; *validation* asks whether they describe reality. This
project claims verification only. Material data, film coefficients and interface conductances usually dominate the error
of a real prediction, and only measurements can settle those.

## Order of accuracy

The most demanding test of a finite element code is its observed order of accuracy, and the general way to measure it
is the method of manufactured solutions {{#cite salari2000code}} {{#cite roache2002code}}:

1. Choose a smooth function as the solution. It need not be physically realistic.
2. Insert it into the equations to obtain the sources and boundary data that produce it.
3. Solve on successively finer meshes and compare.

With errors $E_1$ and $E_2$ on meshes whose element sizes differ by the factor $r$, the observed order is

$$ p = \frac{\log (E_1 / E_2)}{\log r} . $$

Any coding mistake that affects the order of accuracy shows up. A small error alone proves little: a wrong boundary term
can stay small on a coarse mesh but will not vanish with refinement. The method needs smooth solutions, because
singularities reduce the order on their own {{#cite salari2000code}}. It has been applied to elastostatics in a commercial
finite element solver as well {{#cite aycock2020method}}.

Expected orders for smooth solutions:

| Element | $T$, $\mathbf u$ in $L^2$ | Gradient, flux, stress |
|---|---|---|
| Tet4 | 2 | 1 |
| Tet10 | 3 | 2 |

## Patch tests

In a patch test, an irregular group of elements must reproduce a constant gradient or strain exactly. It goes back to
Irons {{#cite irons1972experience}}. Passing it is necessary for convergence, and together with a stability check also
sufficient {{#cite taylor1986patch}}.

Thermo-elasticity has its own version. A free, homogeneous body with a *linear* temperature field
$\Delta T = \mathbf c \cdot \mathbf x$ stays free of stress and deforms by

$$ \mathbf u = \alpha \left( (\mathbf c \cdot \mathbf x)\,\mathbf x - \tfrac12 |\mathbf x|^2\, \mathbf c \right) . $$

This displacement is quadratic, so Tet10 must reproduce it to rounding error. The test catches most mistakes in thermal
loads, supports and node ordering at once.

## Benchmarks without exact solutions

For published [benchmarks](benchmarks.md) the target is a number with limited digits. When only a sequence of meshes is
available, the grid convergence index gives a uniform way to report the remaining discretization error
{{#cite roache1994perspective}}. It estimates the error of one calculation and does not test the code.

## Comparison with CalculiX

Both programs solve the same mesh, and nodal values are compared one by one. Agreement is measured relative to the
largest displacement, or to the temperature *range*: dividing by absolute temperature would make every thermal result
look good. The comparison shows that the assembled problem is the same; the tests above show that it is right.

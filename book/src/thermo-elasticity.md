# Thermo-elasticity

## Discrete problem

With the strain-displacement matrix $\mathbf B$ and the elasticity matrix $\mathbf D$, the
[weak form](governing-equations.md#linear-thermo-elasticity) becomes $\mathbf K \mathbf u = \mathbf f$ with

$$ \mathbf K = \int_\Omega \mathbf B^T \mathbf D \mathbf B \,dV, \qquad
\mathbf f_{th} = \int_\Omega \mathbf B^T \mathbf D\, \boldsymbol\alpha\, (T - T_{ref}) \,dV , $$

plus the usual terms for body force and traction. Orthotropic elasticity and expansion are given in material axes and rotated to global axes.

$T_{ref}$ is the temperature at which the assembly is free of stress, often that of curing or assembly. It can differ between
materials, for example when an adhesive cures at a raised temperature.

## Interpolation of the thermal strain

Quadratic displacement gives linear strain, but a quadratic temperature field gives a quadratic thermal strain. The displacement cannot follow the
quadratic part, which remains as stress that oscillates within each element. Such inconsistent interpolation of coupled strain fields is a known source of
self-equilibrating stress oscillations {{#cite prathap1987field}}, and thermal stress is a case of it {{#cite prathap1995consistent}}.

Two treatments are in use:

- **Quadratic temperature at the four stiffness points.** The displacement keeps its full order of accuracy. Stress is meaningful at these points and when
  extrapolated linearly from them, but not when evaluated directly at the nodes.
- **Linear temperature from the corner nodes.** Stress is smoother on regular meshes, but the mid-edge temperatures are ignored. This biases the expansion
  wherever the temperature profile is curved, and displacement loses one order of accuracy.

Displacement matters most for optical alignment, so the design uses the first treatment. In a numerical experiment with a strongly curved temperature
profile, the second overestimated the expansion by 3 %, against 0.06 % for the first.

CalculiX offers both, as element types `C3D10` and `C3D10T`. We confirmed the difference by changing only the mid-edge temperatures of a model:
the displacement changed with `C3D10` and stayed identical with `C3D10T`. Comparisons with `thermo-fem` need `C3D10`.

## Supports

A static problem has a unique solution only if the supports prevent all six rigid-body motions. Exactly six constraints, arranged as 3-2-1, do this
without resisting thermal expansion: all three directions at one point, two at a second, and one at a third. A free body with a uniform or linear temperature
change then stays [free of stress](verification.md#patch-tests).

Additional constraints model real over-constraint, such as a housing screwed to a rigid plate, and create real stress. Displacement and stress close to a
point support are not meaningful, because the exact solution is singular there.

## Stress recovery

Finite element stress is discontinuous between elements and most accurate at certain interior points. Extrapolating from these and averaging at nodes gives
a smooth field. Zienkiewicz and Zhu fit a polynomial to the stress samples of all elements around a node, and found up to two additional orders of accuracy for
quadratic elements in one and two dimensions {{#cite zienkiewicz1992superconvergent}}.

At the interface of two bonded materials, displacement and traction are continuous, but the in-plane stress jumps. Averaging across the interface gives a
value that belongs to neither side. Recovery for interface problems therefore treats each side separately {{#cite guo2018gradient}}, or keeps only the
continuous normal component {{#cite cai2009recovery}}. The design follows the first approach: an interface node has one stress value per material.

# Governing equations

The library solves two linear or mildly nonlinear problems in sequence: heat conduction for the temperature
$T$, then elasticity for the displacement $\mathbf u$ with thermal strain as the load.

## Heat conduction

Energy balance with Fourier's law on a body $\Omega$:

$$
\rho c_p \frac{\partial T}{\partial t} - \nabla \cdot (\mathbf k \nabla T) = Q .
$$

$\mathbf k$ is a symmetric positive definite conductivity tensor, diagonal in the material axes. On each part of the
boundary with outward normal $\mathbf n$, one of these conditions holds, with heat flow counted positive into the body:

| Condition | Equation |
|---|---|
| Prescribed temperature | $T = \bar T$ |
| Prescribed flux | $\mathbf n \cdot \mathbf k \nabla T = \bar q$ |
| Convection | $\mathbf n \cdot \mathbf k \nabla T = h\,(T_\infty - T)$ |
| Radiation to ambient | $\mathbf n \cdot \mathbf k \nabla T = \varepsilon \sigma\,(T_\infty^4 - T^4)$ |

Boundaries without a condition are insulated. Temperatures are absolute.

Multiplying by a test function $w$ that vanishes where temperature is prescribed, and integrating by parts, gives the
weak form: find $T$ such that for all $w$

$$
\int_\Omega w\,\rho c_p \dot T \,dV + \int_\Omega \nabla w \cdot \mathbf k \nabla T \,dV + \int_{\Gamma_h} w\,h\,T \,dA
= \int_\Omega w\,Q \,dV + \int_{\Gamma_q} w\,\bar q \,dA + \int_{\Gamma_h} w\,h\,T_\infty \,dA .
$$

## Linear thermo-elasticity

Static equilibrium with body force $\mathbf b$, small strain, and a stress that depends on the strain left after free
thermal expansion:

$$
\nabla \cdot \boldsymbol\sigma + \mathbf b = 0, \qquad
\boldsymbol\sigma = \mathbf C : (\boldsymbol\varepsilon - \boldsymbol\varepsilon^{th}), \qquad
\boldsymbol\varepsilon = \tfrac12 (\nabla \mathbf u + \nabla \mathbf u^T), \qquad
\boldsymbol\varepsilon^{th} = \boldsymbol\alpha\,(T - T_0) .
$$

$T_0$ is the temperature at which the assembled part is free of stress. With $\boldsymbol\alpha$ as a table over temperature, the strain has [two terms](thermo-elasticity.md#properties-that-depend-on-temperature). The weak form is: find $\mathbf u$ such
that for all admissible $\mathbf v$

$$
\int_\Omega \boldsymbol\varepsilon(\mathbf v) : \mathbf C : \boldsymbol\varepsilon(\mathbf u) \,dV
= \int_\Omega \boldsymbol\varepsilon(\mathbf v) : \mathbf C : \boldsymbol\varepsilon^{th} \,dV
+ \int_\Omega \mathbf v \cdot \mathbf b \,dV + \int_{\Gamma_t} \mathbf v \cdot \bar{\mathbf t} \,dA .
$$

## Why one-way coupling

Mechanical work heats the body, and deformation changes the conduction geometry. In a precision assembly, strains are
around $10^{-4}$ and changes are slow, so both effects are far smaller than the uncertainty of film coefficients and
material data. Temperature is therefore computed first and applied as a load.

The exception is an interface whose conductance depends on contact pressure or gap. The library treats conductance
as given data.

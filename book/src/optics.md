# From displacements to optics

Structural-thermal-optical performance (STOP) analysis passes temperatures and displacements to an optical model. The
standard reference for the methods is the book by Doyle, Genberg and Michels {{#cite doyle2012integrated}}. This page
explains what such an analysis needs from a finite element library. Polynomial fits, optical path differences and
lens-design file formats belong to downstream tools.

## Surface deformation

A deformed optical surface is described by a rigid-body motion plus a remaining shape error. Rigid-body motion
affects pointing and image position; the elastic remainder affects image quality {{#cite genberg2002making}}. The remainder
is usually fitted with Zernike polynomials or interpolated to a regular grid. Known pitfalls:

- **Sag is not axial displacement.** On a curved surface $z = s(r)$, nodes also move radially under thermal load, which
  must be taken into account {{#cite doyle2005optical}}. To first order, $\Delta s = u_z - (\partial s / \partial r)\, u_r$.
- **Remove rigid motion first.** Decentre and in-plane rotation cannot be represented by a sag change and need to be
  passed on separately {{#cite doyle2005optical}}.
- **Zernike polynomials are orthogonal only on a full circle with continuous data.** With holes, other apertures or
  discrete nodes, coefficients must come from a least-squares fit of all terms together, weighted by area
  {{#cite genberg2002orthogonality}}.
- **Low-order fits can miss most of the error.** In a published lightweight mirror, 66 terms captured only 4 to 5 % of the RMS
  error {{#cite doyle2005optical}}. Always report the residual.

Fits need area weights, because nodes are denser where the mesh is finer. The natural weight of a node is the integral of its
shape function over the surface. On flat six-node triangles with straight edges, this is zero for corners and a third of the area for mid-edge nodes.
Such weights are sufficient for the mean and for a rigid-body fit. Fits of higher order should sample the surface at quadrature
points instead.

## Refractive elements

A temperature change alters the refractive index along each ray, giving
$\mathrm{OPD} = \int (dn/dT)\, \Delta T\, ds$. Temperatures along the ray should be interpolated with the element's
shape functions; nearest-node lookup or averaging gives irregular fields {{#cite genberg2002making}}. Stress-induced index
changes need the full stress tensor inside the element.

## What a result must provide

1. Nodal temperature and displacement in double precision, with the reference temperature.
2. Named surfaces as lists of element faces, not only of nodes.
3. Position, displacement, temperature and normal at any point of a face, by shape functions.
4. Temperature and stress at any point in the volume.

## Mounting

A kinematic support removes exactly the six rigid-body motions, so a body that expands uniformly stays free of stress.
Kinematic couplings in practice are discussed by Hale and Slocum {{#cite hale2001optimal}}. In a model, a 3-2-1 support does
the same: three translations at one point, two at a second, one at a third. Fixing three nodes completely gives nine
constraints and adds stress that the real part does not have.

## Elastomer bonds

Lenses and mirrors are often held by a ring of silicone whose thickness is chosen so that its high expansion makes up for
the difference between optic and cell. The simplest estimate, usually credited to Bayar {{#cite bayar1981lens}}, is

$$ h = r_o \frac{\alpha_c - \alpha_o}{\alpha_b - \alpha_c} $$

for an optic of radius $r_o$ and expansion coefficients of cell, optic and bond. It assumes that the bond can deform
freely along the other directions. A thin, nearly incompressible bond cannot, so the real athermal thickness is smaller;
later formulas include Poisson's ratio and the aspect ratio of the bond {{#cite monti2007athermal}}. In a published mirror mount,
the finite element result was 1.30 mm {{#cite doyle2002athermal}}, whereas the simple formula gives about 3.95 mm for the same data.

The stiffness of a thin bond follows the constrained modulus

$$ M = \frac{(1-\nu) E}{(1+\nu)(1-2\nu)} , $$

which grows about tenfold with each further 9 in $\nu = 0.49, 0.499, \dots$. Poisson's ratio should therefore be computed
from measured Young's modulus and bulk modulus $B$, $\nu = \tfrac12 - E/(6B)$, and not rounded
{{#cite michels2002finite}}. The element formulation this requires is discussed under
[Nearly incompressible materials](incompressibility.md).

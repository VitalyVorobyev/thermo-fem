# Benchmarks

Problem definitions used to test the library. The NAFEMS cases come from *The Standard NAFEMS Benchmarks*, TNSB Rev. 3 (1990), which
we know only through the vendor documentation linked in each case. Results of `thermo-fem` appear here once a case is part of the
automated tests.

## Exact solutions

### Freely expanding block

A block of 100 × 20 × 20 mm with one corner at the origin has the temperature $T = T_0 + g\,x$, and supports that only
prevent rigid motion. It stays free of stress and deforms by

$$ \mathbf u = \alpha g \left( \tfrac12 (x^2 - y^2 - z^2),\; x y,\; x z \right) . $$

With $g$ = 200 K/m and $\alpha$ = 23·10⁻⁶ 1/K, CalculiX reproduces this on a Tet10 mesh to a relative accuracy of
4·10⁻⁸ in displacement and 8·10⁻⁷ in temperature, the resolution of its single-precision output. `thermo-fem` calculates the temperature and then the displacement, with errors of 2·10⁻¹² in displacement and
10⁻¹² of $E \alpha\, \Delta T$ in stress.

### Hollow cylinder with radial heat flow

Inner radius $a$ at $T_a$, outer radius $b$ at $T_b$, $\Delta T = T_a - T_b$, no net axial force. Far from the ends,
$T = T_b + \Delta T \ln(b/r) / \ln(b/a)$ and

$$ \sigma_\theta = \frac{E \alpha \Delta T}{2(1-\nu) \ln(b/a)} \left[ 1 - \ln\frac br - \frac{a^2}{b^2 - a^2} \left( 1 + \frac{b^2}{r^2} \right) \ln\frac ba \right] . $$

Thermal stresses of this kind are treated by Hetnarski and Eslami {{#cite hetnarski2019thermal}}. For $b = 2a$ and
$\nu = 0.3$, $\sigma_\theta$ is $-0.8743\, E\alpha\Delta T$ at the inner and $+0.5543\, E\alpha\Delta T$ at the outer surface. The case
covers conduction, coupling and stress in one problem. With 12 cells of Tet10 through the wall, the largest error of $\sigma_\theta$ at the stress points of `thermo-fem` is 0.27 % of $E \alpha\, \Delta T$, a quarter of that with 6 cells.

### Pressurized thick cylinder

Internal pressure $p$, plane strain:

$$ u_r = \frac{(1+\nu)\, p\, a^2}{E (b^2 - a^2)} \left[ (1 - 2\nu)\, r + \frac{b^2}{r} \right] . $$

As $\nu \to \tfrac12$ the displacement stays finite, and the stresses $\sigma_r, \sigma_\theta$ do not depend on $\nu$ at all. An element
that locks gives a displacement close to zero instead.

### Bimetallic strip

Timoshenko's curvature of a strip of two bonded layers {{#cite timoshenko1925analysis}}, with thickness ratio $m = t_1/t_2$, stiffness
ratio $n = E_1/E_2$ and total thickness $h$:

$$ \kappa = \frac{6 (\alpha_2 - \alpha_1) \Delta T\, (1+m)^2}{h \left[ 3(1+m)^2 + (1 + m n) \left( m^2 + \frac{1}{m n} \right) \right]} . $$

This is beam theory. A three-dimensional strip has the same curvature at mid-length if both layers have the *same* Poisson's
ratio. Different ratios change it by an amount that grows with width, and preventing lateral strain multiplies it by $1 + \nu$. The ends
bend differently over about one thickness, so curvature, not tip deflection, is the quantity to compare. `thermo-fem` agrees with the formula to 10⁻⁶, also with the factor $1 + \nu$.

### Cantilever

An exact plane elasticity solution exists, but only for parabolic shear traction at the ends and a matching displacement at the root. Ignoring
this is a known source of confusion {{#cite augarde2008use}}. A fully clamped root is a different problem with singular corners. Convergence rates need
the exact boundary data; a slender clamped beam can be compared with beam theory to about one percent.

### Bodies without supports

A bar of length $L$ that a traction $P$ pulls at $x = 0$ accelerates with $P / (\rho L)$. [Inertia](thermo-elasticity.md#inertia-relief) balances the traction, and the stress falls linearly, $\sigma_{xx} = P\,(1 - x/L)$. With the mean motion of the mass taken out, the displacement along the axis of a bar with $\nu = 0$ is

$$ u_x = \frac{P}{E} \left( x - \frac{x^2}{2L} - \frac{L}{3} \right) . $$

Quadratic elements contain this solution and give it to 10⁻¹³, and to 4·10⁻¹¹ with $\nu$ = 0.4999 and elements for nearly incompressible materials. A ring that is driven by shear traction at its inner or outer edge has curved elements. Displacement converges with order 3.0, stress with 1.9 and the angular acceleration with 4.0.

### View factors

[View factors](surface-radiation.md) between surfaces, on meshes of both element types. Plates have between 2 and 32 triangles per side, and circles are polygons with 24 sides. The closed forms are entries of a catalogue {{#cite howell2010catalog}}. The values marked with * come from a separate
program that cuts shadows out of polygons, confirmed by ray casting.

| Case | Expected | Largest error |
|---|---|---|
| Opposed squares at a distance of one side (C-11) | 0.19982 | 7e-8 |
| Squares with a common edge at a right angle (C-14) | 0.20004 | 2e-8 |
| Coaxial discs with radii 1 and 1.5, distance 1 (C-41) | 0.61980 | 7e-6 |
| Concentric spheres, from each to both (C-135) | 1, $A_1/A_2$, $1 - A_1/A_2$ | 4.3e-5 |
| Opposed squares, with a square of half the side at 3/4 of the distance | 0.11562 | 2.2e-6 |
| Discs with radii 1 and 1.5, with a smaller disc between them | 0.32790 | 2.8e-4 |
| Rings around a cylinder that joins them (C-53) | 0.20359 | 4.2e-4 |
| Plates with a slit between them, a tenth of their side wide * | 0.02642 | 3.6e-6 |
| Box that stands on a plate, seen from a second plate * | 0.08132 | 5.5e-6 |
| Plates at a fifth of their side, with a spacer of 0.5 and 0.9 of their side that touches both or cuts into both * | 0.36131, 0.02161 | 1.1e-5 |
| Side of a chip of 0.01 x 0.01 x 0.003 beside a taller part, to a coarse floor, from ray casting | 0.36966 | 1e-4 |
| Plates at 1/10 and 1/50 of their side, with a shield between them that leaves 0.03 open at the edges, from ray casting | 0.03047, 0.08193 | 7.7e-4 |
| Ten pairs of walls in an L-shaped room * | 0 to 0.32900 | 2.5e-6 |

The discs with a smaller one between them and the rings differ mostly by their shape: the disc is 0.01 thick, and circles are polygons. In closed rooms, the factors of every single face and its covered share add up to 1 within 6.4e-4. This includes 10 000 faces, a chip of 0.01 on a floor of one cell, and eight thin fins between such walls.

### Exchange between surfaces

[Radiation between surfaces](surface-radiation.md) with conduction in the parts, for emissivities from 0.02 to 1 and temperatures from 4 K to 1500 K. The expected values follow from Hottel's network of resistances or, with openings and more than two surfaces, from separate programs.

| Case | Largest error |
|---|---|
| Heat between plates at a small distance, with their conduction | 5e-5 |
| Heat between concentric spheres, whose facets are scaled to the area of the sphere | 4.5e-4 |
| The same with the facets inside the sphere, 128 curved triangles each, and conduction in both shells | 3.6e-3 |
| Heat through one and two radiation shields between concentric spheres | 1e-4 |
| Heat from a cubic cavity with black or grey walls to the surroundings, 8 x 8 cells per side | 7e-4 |
| All seven heat flows in a grey room with a box that casts shadows | 2e-5 of the largest |
| Order in time of bodies, a shield and an open cup that cool down, against their differential equations | 2.0 to 2.1 |
| Order of convergence of the temperature, both element types, against a manufactured solution | 2.0 to 2.3 |

If all surfaces have the same temperature, they exchange nothing, within rounding. The linear response agrees with differences of two solutions.

## Thermal NAFEMS cases

For these three cases we also give the exact value, which allows a stricter test than the rounded target.

| Case | Quantity | Published target | Exact |
|---|---|---|---|
| [T2](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t2.htm) | Temperature at the radiating end | 927 K | 927.008 K |
| [T3](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t3.htm) | Temperature at x = 0.08 m, t = 32 s | 36.60 °C | 36.603 °C |
| [T4](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t4.htm) | Temperature at point E | 18.3 °C | 18.254 °C |

**T2, radiation.** A bar of 0.1 m, k = 55.6 W/(m K), has 1000 K at one end and radiates to 300 K at the other with $\varepsilon$ = 0.98 and
$\sigma$ = 5.67·10⁻⁸ W/(m² K⁴). Its sides are insulated. The temperature is linear along the bar, so every mesh is exact: `thermo-fem` agrees with the exact value to all digits given, after four
Newton steps.

**T3, transient.** A bar of 0.1 m with k = 35 W/(m K), c = 440.5 J/(kg K), ρ = 7200 kg/m³ starts at 0 °C. The end at x = 0 stays at
0 °C, the other follows 100 sin(πt/40) °C. Its sides are insulated. With TR-BDF2, `thermo-fem` gives 36.70 °C with 40 cells of Tet4 along the
bar and 64 steps, and 36.50 °C with 10 cells of Tet10 and 32 steps.

**T4, convection.** A rectangle of 0.6 × 1.0 m, k = 52 W/(m K). The bottom is at 100 °C and the left side is insulated. The right and top sides lose heat to
0 °C with h = 750 W/(m² K). Point E lies on the right side, 0.2 m above the bottom. The boundary condition jumps at the lower right corner, so the
mesh needs grading towards it. As a slab with one layer of cells, `thermo-fem` gives 18.257 °C with Tet10 and 18.291 °C with Tet4 on the finer of two graded meshes.

T1 is not in this list: despite its letter, it is a plane-stress thermal stress problem.

## Comparison with CalculiX

### Two bonded materials with a heat source

A block of 80 × 50 × 12 mm with one corner at the origin consists of aluminium for $x$ < 30 mm, with $k$ = 167 W/(m K), and a circuit board beyond.
The board conducts 20, 5 and 0.4 W/(m K) along its material axes (0.8, 0.6, 0), (−0.6, 0.8, 0) and $z$, and produces 6·10⁵ W/m³, 18 W in total. Three
surfaces exchange heat by convection and the others are insulated:

| Surface | $h$ in W/(m² K) | $T_\infty$ in K | Heat removed in W |
|---|---|---|---|
| $x$ = 0 | 2500 | 288.15 | 16.351 |
| $z$ = 12 mm, board only | 12 | 308.15 | 0.907 |
| $y$ = 50 mm, both materials | 40 | 298.15 | 0.742 |

No temperature is prescribed: convection alone fixes the level. On a mesh of 1630 Tet10 elements, CalculiX gives temperatures from 298.706 K at
(0, 50, 12) mm to 375.848 K at (80, 0, 0) mm. The material axes are turned against the block, so a transposed orientation would change the result by 45 % of this range.

`thermo-fem` differs by at most 2.2·10⁻⁵ of the range. This comes from the integration of convection: CalculiX uses three points per element face, which is not exact for the
film matrix. The difference decreases with refinement.

### Warm-up of an assembly

A module of 14 × 18 × 4 mm and an aluminium upright of 10 × 30 × 24 mm stand on a steel base of 40 × 30 × 8 mm. All parts are bonded and start at 295.15 K.

| Part | $k$ in W/(m K) | $\rho$ in kg/m³ | $c_p$ in J/(kg K) | Load |
|---|---|---|---|---|
| Base | 15 | 8000 | 500 | Convection below, 150 W/(m² K) to 290.15 K |
| Upright | 167 | 2700 | 900 | Flux on its outer face, rising to 5000 W/m² during the first 60 s; convection on its inner and top face, 25 W/(m² K) to 298.15 K |
| Module | 2 | 1850 | 1000 | Source of 10⁷ W/m³, and 3·10⁶ W/m³ after 600 s |

The other surfaces are insulated. The slowest change has a time constant of 293 s. On a mesh of 1537 Tet10 elements,
`thermo-fem` with TR-BDF2 and 64 steps between outputs differs from CalculiX by these fractions of the temperature range at the same time:

| Time in s | 5 | 20 | 60 | 200 | 600 | 800 | 2400 |
|---|---|---|---|---|---|---|---|
| Temperature range in K | 23.2 | 48.4 | 60.6 | 65.9 | 65.7 | 18.7 | 17.6 |
| Largest difference in 10⁻⁵ | 84 | 4.8 | 1.7 | 1.7 | 2.9 | 2.6 | 5.5 |

CalculiX integrates in time with backward Euler. To remove most of its error, the reference is extrapolated from two runs with 280 and 560 increments; at most 6·10⁻⁵ remains, which is
most of the difference at 2400 s. The difference at 5 s comes from the heat capacity, which CalculiX integrates with four points per element. This matters while the temperature changes
steeply inside single elements. An independent calculation that differs only in this rule gives
81·10⁻⁵, and 38·10⁻⁵ with 2492 elements.

### Module on a joint with finite conductance

A module of 18 × 16 × 10 mm with $k$ = 50 W/(m K) is pressed on a base of 40 × 30 × 8 mm with $k$ = 15 W/(m K). The joint has 2000 W/(m² K). One end of the base is held at 293.15 K. The module receives
10⁶ W/m³ and 2·10⁴ W/m² on one side, 6.08 W in total, and everything else is insulated.

CalculiX represents the joint by a layer of 0.1 mm with $k$ = 0.2 W/(m K), and `thermo-fem` by the conductance between two faces. On a mesh of 2043 Tet10 elements including the layer, the temperature
range is 55.5 K. The two models differ by at most 1.2·10⁻⁴ of it. The thickness of the layer accounts for 2·10⁻⁵, as models with layers two and four times as thick show; the
rest decreases with smaller elements. With the layer in both programs, 3·10⁻⁷ remains.

### Module on a radiating panel

A module of 20 × 16 × 12 mm with $k$ = 0.8 W/(m K) releases 1.6·10⁶ W/m³, 6.144 W in total, on a panel with $k$ = 167 W/(m K). No temperature is prescribed. The heat leaves only here:

| Surface | $\varepsilon$ | Surroundings in K | Heat radiated in W | Convection |
|---|---|---|---|---|
| Lower face of the panel | 0.85 | 80 | 4.028 | none |
| Top of the module | 0.9 | 293.15 | 0.824 | 12 W/(m² K) to 298.15 K, 0.738 W |
| Two sides of the module | 0.6 | 320 | 0.555 | none |

Temperatures range from 430.6 to 503.5 K on a mesh of 2681 Tet10 elements. `thermo-fem` differs from CalculiX by at most 5.5·10⁻⁵ of this range. The difference comes from the
integration of radiation and convection, for which CalculiX uses three points per face: an independent calculation with this rule agrees with CalculiX to 2.2·10⁻⁷. CalculiX by default
stops its iteration at corrections of 1 % of the total change, so the reference uses stricter limits.

### Chip under a lid

A chip of 10 × 8 × 4 mm releases 2.24 W on a board with $k$ = 1 W/(m K), under a steel lid. The chip ($\varepsilon$ = 0.8), the board (0.9) and the inside of the lid (0.3) exchange [radiation](surface-radiation.md) in the closed space between them. The bottom of the board and the top of the lid have convection of 30 W/(m² K) to 300 K.
The radiation carries 0.196 W away from the chip, of which the lid takes 0.156 W. Without it, temperatures would change by up to 9 % of their range.

`thermo-fem` differs from CalculiX by at most 8.4·10⁻⁴ of the range. This comes from the approximate view factors and radiosities of CalculiX: a separate program with exact ones agrees with `thermo-fem` to 6·10⁻⁷ at seven points, and with those of CalculiX it agrees with CalculiX to 1.3·10⁻⁷.

### Module that passes from sun to shadow

A ceramic module of 20 × 16 × 10 mm with $k$ = 4 W/(m K) releases 4.8 W on an aluminium panel of 60 × 40 × 3 mm. All parts start at 293.15 K. The lower face of the panel, $\varepsilon$ = 0.85, radiates to
surroundings that warm up from 280 K to 400 K within 300 s, stay hot until 1000 s, and then jump to 80 K. The top of the module radiates to 280 K with $\varepsilon$ = 0.9 and has convection of 12 W/(m² K) to 298.15 K.

The table compares automatic steps with a tolerance of 10⁻⁵ K with CalculiX, on a mesh of 962 elements (Tet10). Deviations are fractions of the temperature range at the same time.

| Time in s | Range in K | Largest deviation |
|---|---|---|
| 60 | 10.9 | 1.5·10⁻⁴ |
| 300 | 8.8 | 6.3·10⁻⁵ |
| 1000 | 9.4 | 8.0·10⁻⁵ |
| 1060 | 14.1 | 8.4·10⁻⁵ |
| 2000 | 14.6 | 3.1·10⁻⁵ |

The largest part comes from the integration of the heat capacity in CalculiX, which uses four points per element. An independent calculation with the rules of CalculiX agrees with it to 5·10⁻⁶. The tolerance applies to each step: with 10⁻³ K, the errors
of 149 steps add up to a deviation of 3.7·10⁻⁴ at 1000 s.

### Circuit board glued to a housing

An aluminium housing of 60 × 40 mm has two rails. A circuit board 1.6 mm thick is glued to them with 0.8 mm of epoxy, overhangs by 6 mm and carries a ceramic chip. The board is orthotropic in conductivity, elasticity and expansion, with its
axes turned by 36.87° in its plane. It is free of stress at 120 °C, the epoxy at 80 °C and the other parts at 20 °C. The housing stands on 3-2-1 supports, one of them oblique.

In the first case, the chip releases 1.5 W, one end of the housing is held at 20 °C and three surfaces have convection. The second case has other temperatures and adds a pressure on the chip, a traction on the end of the board, a force at its corner, gravity,
a volume force and a displaced support. The table compares with CalculiX on the same mesh of 5245 nodes (Tet10).

| Case | Largest difference in temperature | Largest difference in displacement |
|---|---|---|
| Operation | 1.1·10⁻⁵ of 33 K | 1.6·10⁻⁷ of 78 µm |
| Handling | 7.6·10⁻⁶ of 12 K | 5.9·10⁻⁸ of 105 µm |

The difference in temperature comes from the integration of films in CalculiX, which uses three points per face.

### Free bracket

An aluminium bracket with a steel boss is pushed at two faces and a corner, and nothing holds it. CalculiX cannot balance loads by inertia, so a separate program calculates the acceleration and passes the forces of inertia to CalculiX as nodal loads.
On a mesh of 2454 nodes (Tet10), the largest difference in displacement is 5.4·10⁻⁸ of 8.6 µm. The mass and the accelerations agree with their closed forms within 10⁻⁹.

### Carrier on a joint that gives way

A copper block heats a ceramic carrier, which is glued to an aluminium plate. The joint has $k_n$ = 10¹² N/m³, $k_t$ = 4·10¹¹ N/m³ and a conductance of 5000 W/(m² K), and the materials expand differently. In CalculiX, the [joint](joints.md) is a contact that also pulls. The sides move
against each other by up to 3.1 µm, and the largest displacement is 14.3 µm. `thermo-fem` differs by 4.9·10⁻⁷ of the temperature range of 32 K and by 4.1·10⁻⁸ of the largest displacement, which is the precision of the output of CalculiX.

## Mechanical NAFEMS cases

Both use E = 210 GPa and ν = 0.3.

**[LE10](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-le10.htm), thick plate under pressure.** A quarter of an elliptic plate 0.6 m thick,
between the ellipses $(x/2)^2 + y^2 = 1$ and $(x/3.25)^2 + (y/2.75)^2 = 1$ (metres). A pressure of 1 MPa acts on the upper face. The cut faces have
symmetry conditions. On the outer curved face $u_x = u_y = 0$, and $u_z = 0$ only along its middle line.

Target: $\sigma_{yy} = -5.38$ MPa at (2, 0) on the upper face. Some documentation prints the target without its sign. The line support is singular,
so results next to it do not converge. On two Tet10 meshes, `thermo-fem` gives −5.51 and −5.37 MPa.

**[LE11](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-le11.htm), solid cylinder, taper and sphere under temperature.** A quarter of a body of
revolution with the meridian section below, $\alpha$ = 2.3·10⁻⁴ 1/K and the temperature $\sqrt{x^2 + y^2} + z$ °C (coordinates in metres).

| Side | Points (r, z) in m |
|---|---|
| Inner | arc of radius 1 from (1, 0) to (0.7071, 0.7071), then vertical to (0.7071, 1.79) |
| Outer | arc of radius 1.4 from (1.4, 0) to (1.2124, 0.7), straight to (1.0, 1.39), vertical to (1.0, 1.79) |

Symmetry conditions hold on the cut faces, and $u_z = 0$ on the bottom **and** the top face. Target: $\sigma_{zz} = -105$ MPa at (1, 0).

The temperature must be prescribed at all nodes: it does not satisfy the heat equation without sources. On two Tet10 meshes that are finer towards the inner edge, `thermo-fem` gives −103.7 and −105.5 MPa. Further refinement leads to about −105.7 MPa, 0.7 % from the rounded target.

Stress at a point of the surface is extrapolated linearly from the four points of each element there, and averaged over these elements.

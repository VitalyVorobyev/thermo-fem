# Radiation between surfaces

Surfaces that face each other across empty space exchange heat by radiation. How much of it goes from one face to another depends on the geometry, which the *view factor* describes, and on the emissivities, because every face also reflects. Both are part of a solution for heat conduction, from Rust and with [problem files](usage.md#radiation-between-surfaces).

## View factors

The view factor $F_{ij}$ is the share of the radiation from face $i$ that arrives at face $j$ without being reflected before. If the faces are opaque and radiate the same in all directions,

$$
A_i F_{ij} = \int_{A_i} \int_{A_j} \frac{\cos\theta_i \cos\theta_j}{\pi r^2} \, V \, dA_j \, dA_i ,
$$

where $r$ is the distance between two points, $\theta$ the angle between their connection and the normal of the face, and $V$ is 1 if the points see each other and 0 otherwise. Two properties follow:

- $A_i F_{ij} = A_j F_{ji}$. The library calculates this product once for each pair, so it is the same from both sides.
- In an enclosure without an opening, $\sum_j F_{ij} = 1$, except where another part stands on face $i$. From there, nothing can be seen, so the covered share of the face is missing in the sum. Calculated factors satisfy this only approximately. The largest difference is reported and not corrected, because it is the only measure of the error that is always available.

Small errors of these sums can matter. In an example of a room, sums between 0.97 and 1.01 caused errors of the heat flux between 13 % and 376 % {{#cite taylor1993uncertainty}}.

Each face counts as flat. A curved one is replaced by four flat triangles between its six nodes. The parts of a triangle behind the plane of the other one are cut off first.

## Without anything between

If two polygons see each other completely, Stokes's theorem turns the integral over the areas into one along the edges {{#cite walton2002calculation}}:

$$
A_i F_{ij} = \frac{1}{2\pi} \oint \oint \ln r \; d\mathbf{x}_i \cdot d\mathbf{x}_j .
$$

There is a closed form, but it is hard to evaluate reliably {{#cite schroder1993form}}. The library integrates along one edge in closed form, and along the other one numerically. The first integral is a smooth function, except near the ends of its edge and near the point where both lines
meet. Next to these points, the second edge is divided again and again, so that faces with a common edge or corner cause no difficulty. Integrating over the areas instead is so inaccurate for faces with a common edge that the authors of another program advise against it {{#cite shapiro1983facet}}.

Far apart, at more than twice the sum of their radii, the integral over the areas converges quickly. There, 7 × 7 points are used, and 3 × 3 from four times this sum.

## Shadows

All outer faces of the mesh can block the view, whether they exchange radiation or not. A tree of boxes finds those that reach into the space between two triangles. If there are none, nothing is hidden.

Area that is covered by another part sees nothing. It is cut out first: where other faces lie in the plane of a triangle, and along the lines where they pass through it, the triangle is divided, so that every piece is covered completely or not at all. A triangle with more than 32 uncovered pieces keeps the points of the whole triangle, and those on covered area count as seeing nothing. Where faces of two parts lie in the same plane and look the same way, as those of an insert that is flush with a plate, the common area counts for only one of them: the one whose surface is listed first in `ViewFactors::new`, and in an enclosure the one whose name comes first in the alphabet. If their emissivities or temperatures differ, make the plate with an opening for the insert instead, so that the choice does not matter.

If something is between two triangles, the library determines how much of one triangle can be seen from some points of the other one. From a point, a blocking triangle hides what is behind it, within the three planes through the point and its edges. It does so from both sides. These shadows are cut out of the triangle one after the other, which leaves
convex polygons. The share of the radiation that arrives at such a polygon from a small area with the normal $\mathbf{n}$ has a closed form, with the angle $\beta_k$ at which edge $k$ is seen and the normal $\mathbf{e}_k$ of the plane through the edge and the point:

$$
F = \frac{1}{2\pi} \sum_k \beta_k \, \mathbf{n} \cdot \mathbf{e}_k .
$$

In a comparison, cutting shadows with 25 points was more accurate than testing 10 000 single rays {{#cite walton2002calculation}}.

The visible share is calculated with 7 points on each of the two triangles. Two things show how large its error is: the difference between both directions, and the difference from a rule with fewer points. The first alone is not enough. If the
arrangement is its own mirror image, both directions have the same error. As long as the error is above $10^{-5}$ of the smaller area, the parts of the triangles with the largest errors are divided into four.

From a large triangle next to a tiny one, the few places that matter are hard to find. This shows too, because the points then also miss the known value without shadows. So after a few divisions, the result from one triangle is enough if the other one is known to be
inaccurate. A mean of both can be wrong by a factor of two: this was the case for a chip of 1 % of the size of a coarse floor.

If the 7 points see almost everything or almost nothing, six more next to the corners and edges of the triangle look for a shadow or a gap that they missed. The triangle is divided if one of these points sees ten times the small share, or misses it. This is done for pairs with a factor above 0.1 %.

Dividing stops at 400 parts. Thin fins between large faces can need more. What then remains uncertain is added up for every face and available as `largest_uncertainty`.

If many faces are between two small triangles, whose factor is below 1 % without them, three points on each are checked first. If these see nothing of the other triangle, the pair counts as hidden. This can miss a narrow gap. Gaps and shadows of less than about 1 % of the size of a face can also be missed at its edges, for example between two walls that meet at a corner, past a body that almost fills it. In an enclosure with an opening, this is only reported if the factors of a face add up to more than 1.02. Smaller faces help there.

## Exchange

The surfaces are opaque and grey: they absorb the same share $\varepsilon$ of all radiation that they also emit, and reflect the rest equally in all directions. In the method of radiosities, which goes back to Oppenheim's network {{#cite oppenheim1956radiation}}, the irradiation $G_i$ and the radiosity $J_i$, which leaves a
face, are constant on every face. With the mean emission $E_i = \frac{1}{A_i} \int \sigma T^4 \,dA$ and $S_{ij} = A_i F_{ij}$,

$$
J_i = \varepsilon_i E_i + (1 - \varepsilon_i)\, G_i , \qquad A_i G_i = \sum_j S_{ij} J_j + S_{i\infty} E_\infty .
$$

In an *open* enclosure, $S_{i\infty} = A_i - \sum_j S_{ij}$ is the view of the surroundings with $E_\infty = \sigma T_\infty^4$, and at least zero. In a *closed* one, it must be zero, and what is missing in the calculated sum counts as radiation that returns to the face itself. The covered area does not take part: in these equations, $A_i$ is only the rest of the face, which emits like the mean of the whole face. The net heat that leaves the face is

$$
Q_i = \sum_j S_{ij}\, (J_i - J_j) + S_{i\infty}\, (J_i - E_\infty) .
$$

These differences make two properties exact that matter more than small errors of the factors {{#cite taylor1995uncertainty}}: surfaces of equal temperature exchange nothing, and what one face loses, others gain. With $\mathbf z = \sqrt{1 - \varepsilon}\, \mathbf G$ as unknowns, the equations for the
radiosities are symmetric and positive definite. Their dense matrix is factorized once.

Within a face, the emission follows the temperature at every point, while the irradiation is constant. The heat flux into the body is

$$
q = \varepsilon_i\, (E_i - \sigma T^4) - Q_i / A_i .
$$

Its integral over the face is exactly $-Q_i$. The constant irradiation has an error proportional to the size of the faces, which cancels on average. The temperature therefore converges with order 2, also for quadratic elements, whose order without radiation between surfaces is 3.

## Solution

The exchange couples all faces with each other. So its derivative is a dense matrix, and it is not symmetric, because $\mathbf Q$ depends on $T^4$. It never becomes part of the sparse matrix. Newton's method uses the exact derivative all the same, in the way of a
[conductivity that depends on temperature](heat-conduction.md#conductivity-that-depends-on-temperature): GMRES only needs its product with a vector, and the factorized symmetric part, conduction and the emission $4 \varepsilon \sigma T^3$, serves as the preconditioner.

The simpler way, to keep the irradiation or the flux of the step before, has "significant convergence problems" in steady problems according to the authors of another program {{#cite glass2010coyote}}. Where radiation alone holds a part, such as a radiation shield, each step then reduces the error only a little.

The problem is not equivalent to a minimisation, as it is for radiation to surroundings, and not even monotone {{#cite tiihonen1997nonlocal}}. So no proof guarantees that the iteration converges. Every step must reduce the residual, otherwise it is shortened. From a start that is far too cold, a step can be a hundred times too long. It is then also tried
along $T^4$, in which the exchange is linear. With that, up to 20 shields, emissivities down to $10^{-4}$ and walls at 4 K took 5 or 6 steps in our tests. If the iteration fails, this is an error.

A part needs no other connection to a known temperature than a view of one: of the surroundings, or of a surface on a part that has it. But parts that send less than 0.1 % of their radiation to the surroundings, with no face that sends more than 2 %, are reported as an error, because the view factors are not accurate enough for such a small difference. The same limits decide whether two parts see each other. Just above this limit, the error of the heat loss can still be as large as the loss itself, so calculate the view factors and judge `to_surroundings` by the largest deficit of a similar closed enclosure.

The [linear response](heat-conduction.md#linear-response) uses the same derivative.

## Use

In problem files, an enclosure has [a section of its own](usage.md#radiation-between-surfaces). From Rust:

```rust,ignore
use thermo_fem::enclosure::Enclosure;

// Closed: the surfaces only see each other.
model.enclosures.insert("housing".into(), Enclosure::closed([("lid_inside", 0.1), ("chip", 0.9), ("walls", 0.1)]));
// Open: the rest of the view are surroundings, whose temperature the loads give under the name of the enclosure.
model.enclosures.insert("fins".into(), Enclosure::open([("fin_sides", 0.85), ("base", 0.85)]));
loads.surroundings.insert("fins".into(), Value::Uniform(293.15));
```

All surfaces that see each other belong to the same enclosure. A surface can belong to one enclosure only, and then not also radiate to surroundings. It can have convection too. The heat flow of every surface is in `heat.radiation`.

If radiation escapes from an enclosure that is declared as closed, this is an error. An opening to which every face sends less than 2 % of what its whole area would radiate is not noticed. Its radiation then returns to the faces, as if the opening were a perfect mirror. In every enclosure, factors of a face that add up to more than 1.02 are an error, because the calculation failed there. Smaller faces help.

The view factors alone are available as well:

```rust,ignore
use thermo_fem::enclosure::ViewFactors;

let factors = ViewFactors::new(&mesh, &["lid", "chip", "walls"])?;
let share = factors.between("chip", "lid");
let covered = factors.covered("lid");
let error = factors.largest_deficit(); // without an opening
let uncertain = factors.largest_uncertainty();
```

Time and memory grow with the square of the number of faces. A box in a room, 10 000 faces together, takes 15 to 20 s on an Apple M4 Pro, and the factors need 0.4 GB. Curved faces take up to 16 times as long, because each one counts as four. Many shadows take longer as well: eight thin fins in a room with 780 faces need as long as the 10 000 faces above, or longer. More than 30 000 faces are refused.

Emissivities below 1 add another dense matrix, twice as large as the factors.

- Emissivities do not depend on temperature, wavelength or direction. Mirrors and windows cannot be described.
- The irradiation is constant on each face. Small hot parts close to a wall need faces there that are smaller than their distance. Below a part with a narrow gap to a wall, the faces of the wall should end at the edge of the part: on a plate with an emissivity of 0.3 under such a box, faces of half the plate's width gave 8 % too much heat loss, those of an eighth 3 %, and faces that end at the edge 0.8 %. Parts in contact do not have this error.
- Curved faces exchange radiation as flat triangles between their nodes, with their smaller area. For spheres of 128, 512 and 2048 such triangles, the heat flow was 4.9 %, 1.3 % and 0.3 % too small.
- The surfaces must be at the outside of the parts. Faces between two parts, for example at a joint, have no empty space in front of them.
- The covered area is exact for the flat triangles, also where parts cut into each other, as those of a shaft in a bore do.
- Parts only cover each other if they touch. Wherever two faces are less than about $10^{-10}$ of the size of the enclosure apart, they count as in contact, because such gaps can come from rounding. With coordinates of fewer digits, faces that should touch can have real gaps in places, and their radiation is calculated as for any other gap. If a wider gap remains, the faces on both sides must belong to the surfaces. Otherwise, the radiation into the gap counts as leaving the enclosure.
- Radiation that arrives at a face outside of the given surfaces counts as leaving the enclosure, just like radiation through an opening.

The [benchmarks](benchmarks.md#view-factors) compare the factors and the exchange with exact values.

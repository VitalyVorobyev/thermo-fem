# Radiation between surfaces

Surfaces that face each other across empty space exchange heat by radiation. How much of it goes from one face to another depends only on the geometry, which the *view factor* describes. It is available [from Rust](#use).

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

Otherwise, the library determines how much of one triangle can be seen from some points of the other one. From a point, a blocking triangle hides what is behind it, within the three planes through the point and its edges. It does so from both sides, so that where one part stands on another, the covered area sees nothing. These shadows are cut out of the triangle one after the other, which leaves
convex polygons. The share of the radiation that arrives at such a polygon from a small area with the normal $\mathbf{n}$ has a closed form, with the angle $\beta_k$ at which edge $k$ is seen and the normal $\mathbf{e}_k$ of the plane through the edge and the point:

$$
F = \frac{1}{2\pi} \sum_k \beta_k \, \mathbf{n} \cdot \mathbf{e}_k .
$$

In a comparison, cutting shadows with 25 points was more accurate than testing 10 000 single rays {{#cite walton2002calculation}}.

The visible share is calculated with 7 points on each of the two triangles. Two things show how large its error is: the difference between both directions, and the difference from a rule with fewer points. The first alone is not enough. If the
arrangement is its own mirror image, both directions have the same error. As long as the error is above $10^{-5}$ of the smaller area, the parts of the triangles with the largest errors are divided into four.

From a large triangle next to a tiny one, the few places that matter are hard to find. This shows too, because the points then also miss the known value without shadows. So after a few divisions, the result from one triangle is enough if the other one is known to be
inaccurate. A mean of both can be wrong by a factor of two: this was the case for a chip of 1 % of the size of a coarse floor.

If all 7 points see everything or nothing, six more next to the corners and edges of the triangle look for a shadow or a gap that they missed, and the triangle is divided if they find one. This is done for pairs with a factor above 0.1 %.

Dividing stops at 400 parts. Thin fins between large faces can need more. What then remains uncertain is added up for every face and available as `largest_uncertainty`.

If many faces are between two small triangles, whose factor is below 1 % without them, three points on each are checked first. If these see nothing of the other triangle, the pair counts as hidden. This can miss a narrow gap. Gaps and shadows of less than about 1 % of the size of a face can also be missed at its edges, for example between two walls that meet at a corner, past a body that almost fills it. Nothing reports this in an enclosure with an opening. Smaller faces help there.

## Use

```rust,ignore
use thermo_fem::enclosure::ViewFactors;

let factors = ViewFactors::new(&mesh, &["lid", "chip", "walls"])?;
let share = factors.between("chip", "lid");
let covered = factors.covered("lid");
let error = factors.largest_deficit(); // without an opening
let uncertain = factors.largest_uncertainty();
```

Time and memory grow with the square of the number of faces. A box in a room, 10 000 faces together, takes 15 to 20 s on an Apple M4 Pro, and the factors need 0.4 GB. Curved faces take up to 16 times as long, because each one counts as four. Many shadows take longer as well: eight thin fins in a room with 780 faces need about as long as the 10 000 faces above. More than 30 000 faces are refused.

- The surfaces must be at the outside of the parts. Faces between two parts, for example at a joint, have no empty space in front of them.
- The covered area is exact where flat faces lie on each other. Where parts cut into each other, as the flat triangles of a shaft in a bore do, points decide, and it is accurate to about 1 % of the faces concerned.
- Parts only cover each other if they touch. If a gap remains, even one of a nanometre, the faces on both sides must belong to the surfaces. Otherwise, the radiation into the gap counts as leaving the enclosure.
- Radiation that arrives at a face outside of the given surfaces counts as leaving the enclosure, just like radiation through an opening.

The [benchmarks](benchmarks.md#view-factors) compare the factors with exact values.

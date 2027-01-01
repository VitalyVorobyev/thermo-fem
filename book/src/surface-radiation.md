# Radiation between surfaces

Surfaces that face each other across empty space exchange heat by radiation. How much of it goes from one face to another depends only on the geometry, which the *view factor* describes. It is available [from Rust](#use).

## View factors

The view factor $F_{ij}$ is the share of the radiation from face $i$ that arrives at face $j$ without being reflected before. If the faces are opaque and radiate the same in all directions,

$$
A_i F_{ij} = \int_{A_i} \int_{A_j} \frac{\cos\theta_i \cos\theta_j}{\pi r^2} \, V \, dA_j \, dA_i ,
$$

where $r$ is the distance between two points, $\theta$ the angle between their connection and the normal of the face, and $V$ is 1 if the points see each other and 0 otherwise. Two properties follow:

- $A_i F_{ij} = A_j F_{ji}$. The library calculates this product once for each pair, so it is the same from both sides.
- In an enclosure without an opening, $\sum_j F_{ij} = 1$. Calculated factors satisfy this only approximately. The largest difference is reported and not corrected, because it is the only measure of the error that is always available.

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

All outer faces of the mesh can block the view, whether they exchange radiation or not. A tree of boxes finds those that reach into the space between two triangles. If there are none, the value above is exact.

Otherwise, the library determines how much of one triangle can be seen from some points of the other one. From a point, a blocking triangle hides what is behind it, within the three planes through the point and its edges. It does so from both sides, so that where one part stands on another, the covered area sees nothing. These shadows are cut out of the triangle one after the other, which leaves
convex polygons. The share of the radiation that arrives at such a polygon from a small area with the normal $\mathbf{n}$ has a closed form, with the angle $\beta_k$ at which edge $k$ is seen and the normal $\mathbf{e}_k$ of the plane through the edge and the point:

$$
F = \frac{1}{2\pi} \sum_k \beta_k \, \mathbf{n} \cdot \mathbf{e}_k .
$$

So only the integral over the points is approximate. In a comparison, cutting shadows with 25 points was more accurate than testing 10 000 single rays {{#cite walton2002calculation}}.

The visible share is calculated with 7 points on each of the two triangles. Two estimates of the error decide whether both are divided into four, up to three times: the difference between both directions, and the one from a rule with fewer points. The first alone is not enough. If the
arrangement is its own mirror image, both directions have the same error.

If many faces are between two small triangles, whose factor is below 1 % without them, three points on each are checked first. If these see nothing of the other triangle, the pair counts as hidden. This can miss a narrow gap.

## Use

```rust,ignore
use thermo_fem::enclosure::ViewFactors;

let factors = ViewFactors::new(&mesh, &["lid", "chip", "walls"])?;
let share = factors.between("chip", "lid");
let error = factors.largest_deficit(); // without an opening
```

Time and memory grow with the square of the number of faces. A box in a room, 10 000 faces together, takes 13 s on an Apple M4 Pro, and the factors need 0.4 GB. Curved faces take up to 16 times as long, because each one counts as four. More than 30 000 faces are refused.

- The surfaces must be at the outside of the parts. Faces between two parts, for example at a joint, have no empty space in front of them.
- Radiation that arrives at a face outside of the given surfaces counts as leaving the enclosure, just like radiation through an opening.

The [benchmarks](benchmarks.md#view-factors) compare the factors with exact values.

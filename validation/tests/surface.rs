//! Fields on named surfaces against exact integrals, exact surfaces and rigid motions.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::{BTreeSet, HashMap};
use std::f64::consts::PI;

use thermo_fem::elastic::{ElasticLoads, ElasticModel, Elastostatics, Support};
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, Expansion};
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::surface::{RigidFit, SurfaceError, SurfacePoint, SurfaceSample, SurfaceView};
use thermo_fem::thermal::{ConductionModel, SteadyConduction, ThermalLoads, Value};
use validation::elasticity::{
    IDENTITY, Material, SIZE, Tensor, Vector, apply, body_axes, cross, difference, dot, largest, length,
    manufactured, named, scaled, sum, transposed,
};
use validation::meshes::{
    Degree, add_faces, add_part, ball, block, cored_octant, distorted_grid, divide, elliptic_plate, graded,
    grid, hollow_cylinder, mapped,
};

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];
const CELLS: [usize; 3] = [4, 3, 3];
const FACES: [&str; 6] = ["x0", "x1", "y0", "y1", "z0", "z1"];
/// Relative error of exact integrals and interpolations: nothing is solved, so only round-off remains.
const ROUND_OFF: f64 = 1e-12;
/// Allowed difference between the observed and the theoretical order of convergence.
const ORDER_TOLERANCE: f64 = 0.15;
/// Corners, middles of edges, other points on edges, and interior points without symmetry.
const POINTS: [[f64; 2]; 10] = [
    [0.0, 0.0],
    [1.0, 0.0],
    [0.0, 1.0],
    [0.5, 0.0],
    [0.5, 0.5],
    [0.25, 0.75],
    [0.0, 0.2],
    [0.15, 0.6],
    [0.62, 0.11],
    [0.3, 0.25],
];
/// Reference coordinates of the nodes of a triangle: corners, and the middles of the edges 0-1, 1-2 and 0-2.
const NODES: [[f64; 2]; 6] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]];

fn view<'m>(mesh: &'m Mesh, surface: &str) -> SurfaceView<'m> {
    SurfaceView::new(mesh, surface).expect("surface with two sides")
}

/// The same points in every facet of a surface.
fn points(mesh: &Mesh, surface: &str, xi: &[[f64; 2]]) -> Vec<SurfacePoint> {
    let facets = mesh.surface(surface).expect("surface").facets().len();
    (0..facets).flat_map(|facet| xi.iter().map(move |&xi| SurfacePoint { facet, xi })).collect()
}

fn at_nodes<T>(mesh: &Mesh, field: impl Fn(Vector) -> T) -> Vec<T> {
    mesh.nodes().iter().map(|&x| field(x)).collect()
}

#[track_caller]
fn assert_close(found: f64, expected: f64, tolerance: f64, case: &str) {
    assert!((found - expected).abs() <= tolerance, "{case}: {found:e} instead of {expected:e}");
}

#[track_caller]
fn assert_vector(found: Vector, expected: Vector, tolerance: f64, case: &str) {
    let error = length(difference(found, expected));
    assert!(error <= tolerance, "{case}: {found:?} instead of {expected:?}, error {error:e}");
}

/// Checks the order of convergence of the last pair of errors on meshes whose elements shrink by a factor of 2.
#[track_caller]
fn assert_order(errors: &[f64], order: f64, case: &str) {
    let orders: Vec<_> = errors.windows(2).map(|e| (e[0] / e[1]).log2()).collect();
    let short: Vec<_> = errors.iter().map(|e| format!("{e:.2e}")).collect();
    println!("{case}: errors {}, orders {orders:.3?}", short.join(", "));
    let observed = orders[orders.len() - 1];
    assert!((observed - order).abs() <= ORDER_TOLERANCE, "{case}: orders {orders:.3?} instead of {order}");
}

/// Oblique place of a body, so that no surface is at right angles to an axis and no component stays zero.
#[derive(Debug, Clone, Copy)]
struct Place {
    axes: Tensor,
    origin: Vector,
}

impl Place {
    fn oblique() -> Self {
        Self { axes: body_axes(), origin: [0.3, -0.2, 0.5] }
    }

    fn global(&self, x: Vector) -> Vector {
        sum([self.origin, apply(self.axes, x)])
    }

    fn local(&self, x: Vector) -> Vector {
        apply(transposed(self.axes), difference(x, self.origin))
    }

    fn vector(&self, v: Vector) -> Vector {
        apply(self.axes, v)
    }

    fn mesh(&self, mut data: MeshData) -> Mesh {
        data.nodes.iter_mut().for_each(|x| *x = self.global(*x));
        Mesh::new(data).expect("valid mesh")
    }
}

// Nodal weights.

/// One tetrahedron with the origin and the points `a`, `b` and `c` on the axes as corners. The surface `face` lies in the plane z = 0, with the body
/// above it.
fn tetrahedron(degree: Degree, [a, b, c]: Vector) -> MeshData {
    let mut nodes = vec![[0.0; 3], [a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]];
    let (elements, face) = match degree {
        Degree::Linear => (Elements::Tet4(vec![[0, 1, 2, 3]]), Triangles::Tri3(vec![[0, 1, 2]])),
        Degree::Quadratic => {
            for [i, j] in [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]] {
                nodes.push(scaled(0.5, sum([nodes[i], nodes[j]])));
            }
            let all = std::array::from_fn(|n| n);
            (Elements::Tet10(vec![all]), Triangles::Tri6(vec![[0, 1, 2, 4, 5, 6]]))
        }
    };
    MeshData {
        node_tags: (1..=nodes.len() as u64).collect(),
        nodes,
        elements,
        element_tags: vec![1],
        regions: vec![("body".to_owned(), vec![0])],
        surfaces: vec![("face".to_owned(), face)],
        node_sets: Vec::new(),
    }
}

/// Weights of the nodes of a single triangle, by hand. With barycentric coordinates and `∫ λ₀^p λ₁^q λ₂^r dA = 2 A p! q! r! / (p + q + r + 2)!`:
///
/// - Three nodes: `∫ λ dA = A / 3`.
/// - Six nodes, straight edges: `∫ λ (2 λ - 1) dA = 0` at the corners and `∫ 4 λ_a λ_b dA = A / 3` at the middles.
/// - Six nodes in a plane, and the middle of edge 1-2 moved by `d (a, b, 0)`, which makes this edge a parabola. Then `x = a (ξ + 4 d ξ η)` and `y = b
///   (η + 4 d ξ η)`, and the determinant is `a b (1 + 4 d (ξ + η)) = a b (1 + 4 d (1 - λ₀))`. Its products with the shape functions have degree 3:
///
/// ```text
/// corner 0:      -d / 15   a b       corners 1, 2:     d / 30  a b
/// middle of 1-2:  (1/6 + 8 d / 15) a b       other middles:  (1/6 + 2 d / 5) a b
/// ```
///
/// The sum is the area `(1/2 + 4 d / 3) a b`. This detects a determinant that is taken as constant, and a corner has a negative weight.
#[test]
fn weights_of_a_single_triangle() {
    let [a, b] = [0.03, 0.05];
    let d = 0.1;
    let straight = [0.0, 0.0, 0.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0];
    let middle = 1.0 / 6.0 + 0.4 * d;
    let curved = [-d / 15.0, d / 30.0, d / 30.0, middle, 1.0 / 6.0 + 8.0 * d / 15.0, middle];
    for (case, degree, moved, expected) in [
        ("three nodes", Degree::Linear, 0.0, &[1.0 / 6.0; 3][..]),
        ("six nodes", Degree::Quadratic, 0.0, &straight),
        ("curved edge", Degree::Quadratic, d, &curved),
    ] {
        let mut data = tetrahedron(degree, [a, b, 0.04]);
        if moved != 0.0 {
            data.nodes[5] = sum([data.nodes[5], [moved * a, moved * b, 0.0]]);
        }
        let mesh = Place::oblique().mesh(data);
        let weights = view(&mesh, "face").nodal_weights();
        let nodes: &[usize] = if degree == Degree::Linear { &[0, 1, 2] } else { &[0, 1, 2, 4, 5, 6] };
        assert_eq!(weights.iter().map(|w| w.0).collect::<Vec<_>>(), nodes, "{case}");
        for (&(node, weight), &share) in weights.iter().zip(expected) {
            assert_close(weight, share * a * b, ROUND_OFF * a * b, &format!("{case}: node {node}"));
        }
        let area: f64 = weights.iter().map(|w| w.1).sum();
        assert_close(area, (0.5 + 4.0 * moved / 3.0) * a * b, ROUND_OFF * a * b, case);
    }
}

/// Polynomial in the coordinates `s` and `t` from 0 to 1 along two sides of a rectangle that the elements contain, and its mean: that of `s^p t^q` is
/// `1 / ((p + 1) (q + 1))`.
fn rectangle_field(degree: Degree, [s, t]: [f64; 2]) -> f64 {
    let linear = 1.0 + 2.0 * s - 3.0 * t;
    if degree == Degree::Linear { linear } else { linear + 4.0 * s * t + 5.0 * s * s - 6.0 * t * t }
}

fn rectangle_mean(degree: Degree) -> f64 {
    let linear = 1.0 + 1.0 - 1.5;
    if degree == Degree::Linear { linear } else { linear + 1.0 + 5.0 / 3.0 - 2.0 }
}

/// Distorted meshes of an oblique block. The weights of all nodes of a face, and only of these, give its area, its centre, and the mean of every
/// field that the elements contain. An assembly that loses or exchanges nodes of a facet changes the moments, although the sum may stay right.
#[test]
fn weights_integrate_fields_on_flat_faces() {
    let place = Place::oblique();
    for degree in DEGREES {
        let data = block(degree, SIZE, CELLS, 0.15);
        let mesh = place.mesh(data.clone());
        for (face, name) in FACES.into_iter().enumerate() {
            let case = format!("{degree:?}, {name}");
            let axis = face / 2;
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let height = if face % 2 == 0 { 0.0 } else { SIZE[axis] };
            let area = SIZE[u] * SIZE[v];
            let on_face: Vec<_> = (0..data.nodes.len()).filter(|&n| data.nodes[n][axis] == height).collect();

            let side = view(&mesh, name);
            let weights = side.nodal_weights();
            assert_eq!(weights.iter().map(|w| w.0).collect::<Vec<_>>(), on_face, "{case}: nodes");
            assert_close(weights.iter().map(|w| w.1).sum(), area, ROUND_OFF * area, &case);
            let mut centre = scaled(0.5, SIZE);
            centre[axis] = height;
            let moment = sum(weights.iter().map(|&(n, w)| scaled(w / area, mesh.nodes()[n])));
            assert_vector(moment, place.global(centre), ROUND_OFF, &format!("{case}: centre"));

            let field: Vec<_> = data
                .nodes
                .iter()
                .map(|x| rectangle_field(degree, [x[u] / SIZE[u], x[v] / SIZE[v]]))
                .collect();
            let mean = weights.iter().map(|&(n, w)| w * field[n]).sum::<f64>() / area;
            let scale = ROUND_OFF * field.iter().fold(0.0, |max: f64, f| max.max(f.abs()));
            assert_close(mean, rectangle_mean(degree), scale, &format!("{case}: weighted mean"));
            let mean = side.mean(&field).expect("finite values");
            assert_close(mean, rectangle_mean(degree), scale, &format!("{case}: mean"));
        }
    }
}

/// On the unit sphere, `∫ exp(z) dA = 2π ∫ exp(z) dz = 4π sinh 1`. The weights apply the rule that is exact for fields of the degree of the elements.
/// An error of the next degree is odd for six-node triangles: it has opposite signs in the two triangles on both sides of an edge, which are nearly
/// mirror images in a refined mesh. So both orders are even: 2 and 4.
///
/// On every mesh, the sum of the weights is the area of the triangles, and the mean is the weighted sum over the area.
#[test]
fn weights_on_a_sphere_converge() {
    for (degree, order) in [(Degree::Linear, 2.0), (Degree::Quadratic, 4.0)] {
        let errors: Vec<_> = (1..=4)
            .map(|level| {
                let mesh = Mesh::new(ball(degree, level)).expect("valid mesh");
                let side = view(&mesh, "sphere");
                let weights = side.nodal_weights();
                let area = mesh.area(mesh.surface("sphere").expect("surface"));
                let case = format!("{degree:?}, level {level}");
                assert_close(weights.iter().map(|w| w.1).sum(), area, ROUND_OFF * area, &case);
                let integral: f64 = weights.iter().map(|&(n, w)| w * mesh.nodes()[n][2].exp()).sum();
                let mean = side.mean(&at_nodes(&mesh, |x| x[2].exp())).expect("finite values");
                assert_close(mean, integral / area, ROUND_OFF * mean, &case);
                (integral / (4.0 * PI * 1.0_f64.sinh()) - 1.0).abs()
            })
            .collect();
        assert_order(&errors, order, &format!("{degree:?}, integral over a sphere"));
    }
}

// Samples.

/// Differences of 1e-6 K at 300 K. The nodal values are rounded by up to half of the spacing of numbers there, 5.7e-14 K, and the
/// result once more. A sum of the absolute temperatures over the 3200 facets would add far more.
#[test]
fn means_keep_small_differences() {
    const SPACING: f64 = 256.0 * f64::EPSILON;
    let mesh = Mesh::new(block(Degree::Linear, [1.0, 1.0, 0.1], [40, 40, 1], 0.15)).expect("valid mesh");
    let top = view(&mesh, "z1");
    assert_eq!(top.mean(&at_nodes(&mesh, |_| 300.1)).expect("finite values"), 300.1);
    let mean = top.mean(&at_nodes(&mesh, |x| 300.1 + 1e-6 * x[0])).expect("finite values");
    assert_close(mean, 300.1 + 0.5e-6, 1.5 * SPACING, "small differences");
}

/// Mean over the area of a quantity at the samples.
fn mean_of(samples: &[SurfaceSample], value: impl Fn(&SurfaceSample) -> f64) -> f64 {
    let area: f64 = samples.iter().map(|s| s.area).sum();
    samples.iter().map(|s| s.area * value(s)).sum::<f64>() / area
}

/// All polynomials up to degree 5 on the faces of an oblique, distorted block. In coordinates from 0 to 1 along the sides, the mean of `s^p t^q` is
/// `1 / ((p + 1) (q + 1))`. There are seven samples in each facet, and position and normal are those of their points.
#[test]
fn samples_integrate_degree_five_on_flat_faces() {
    let place = Place::oblique();
    for degree in DEGREES {
        let mesh = place.mesh(block(degree, SIZE, CELLS, 0.15));
        for (face, name) in FACES.into_iter().enumerate() {
            let case = format!("{degree:?}, {name}");
            let axis = face / 2;
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let side = view(&mesh, name);
            let samples = side.samples();
            let mut count = vec![0; mesh.surface(name).expect("surface").facets().len()];
            let normal = place.vector(scaled([-1.0, 1.0][face % 2], IDENTITY[axis]));
            for sample in &samples {
                count[sample.point.facet] += 1;
                assert!(sample.area > 0.0, "{case}: {sample:?}");
                assert_vector(sample.normal, normal, ROUND_OFF, &case);
                let position = side.position(sample.point).expect("point of a facet");
                assert_vector(position, sample.position, ROUND_OFF, &case);
            }
            assert!(count.iter().all(|&n| n == 7), "{case}: {count:?} samples");
            let area = SIZE[u] * SIZE[v];
            assert_close(samples.iter().map(|s| s.area).sum(), area, ROUND_OFF * area, &case);
            for (p, q) in (0..=5).flat_map(|p| (0..=5 - p).map(move |q| (p, q))) {
                let mean = mean_of(&samples, |s| {
                    let x = place.local(s.position);
                    (x[u] / SIZE[u]).powi(p) * (x[v] / SIZE[v]).powi(q)
                });
                let exact = 1.0 / f64::from((p + 1) * (q + 1));
                assert_close(mean, exact, ROUND_OFF, &format!("{case}: s^{p} t^{q}"));
            }
        }
    }
}

/// Divergence theorem `V = ⅓ ∮ x·n dA` over all faces of a body. The integrand times the area factor is `x · (∂x/∂ξ × ∂x/∂η)` with degree 4, so the
/// samples give the volume of curved elements exactly, and that of the region comes from an integral over the volume. `∮ n dA` is zero.
///
/// The inner face of the cylinder shows that the normal points out of the body and not away from the axis.
#[test]
fn samples_and_normals_enclose_the_volume() {
    let bodies = [
        ("ball", "ball", ball(Degree::Quadratic, 2), vec!["sphere"]),
        ("polyhedron", "ball", ball(Degree::Linear, 2), vec!["sphere"]),
        (
            "cylinder",
            "body",
            hollow_cylinder(Degree::Quadratic, [0.5, 1.5], 0.4, [2, 4, 1]),
            vec!["inner", "outer", "x0", "y0", "bottom", "top"],
        ),
    ];
    for (case, region, data, surfaces) in bodies {
        // The origin lies outside, so that every face contributes.
        let shift = [2.0, -3.0, 1.0];
        let mesh = Place { axes: IDENTITY, origin: shift }.mesh(data);
        let (mut volume, mut area_vector, mut area) = (0.0, [0.0; 3], 0.0);
        for name in surfaces {
            for sample in view(&mesh, name).samples() {
                volume += sample.area * dot(sample.position, sample.normal) / 3.0;
                area_vector = sum([area_vector, scaled(sample.area, sample.normal)]);
                area += sample.area;
                assert_close(length(sample.normal), 1.0, ROUND_OFF, case);
                let [x, y, _] = difference(sample.position, shift);
                let outwards = (x * sample.normal[0] + y * sample.normal[1]) / x.hypot(y);
                match name {
                    "inner" => assert!(outwards < 0.0, "{case}: {sample:?}"),
                    "outer" => assert!(outwards > 0.0, "{case}: {sample:?}"),
                    _ => {}
                }
            }
        }
        // Larger terms than the volume cancel because of the shift.
        let scale = ROUND_OFF * area * length(shift);
        let exact = mesh.volume(mesh.region(region).expect("region"));
        assert_close(volume, exact, scale, case);
        assert_vector(area_vector, [0.0; 3], ROUND_OFF * area, case);
    }
}

/// Area, enclosed volume and normals of the unit sphere. The mean radius of the facets has an error of order 2 for three nodes and 4 for six nodes on
/// the sphere (see `ball_volume_and_area_converge`), and area and volume follow it. The normal leans away from the radius by the slope of the radius
/// along the facet, a first derivative, which has one order less: 1 and 3. Other surfaces have order 2 with six nodes, see
/// [`points_on_a_curved_surface_converge`]. All normals point out of the ball.
#[test]
fn samples_on_a_sphere_converge() {
    for (degree, size_order, normal_order) in [(Degree::Linear, 2.0, 1.0), (Degree::Quadratic, 4.0, 3.0)] {
        let errors: Vec<[f64; 3]> = (1..=4)
            .map(|level| {
                let mesh = Mesh::new(ball(degree, level)).expect("valid mesh");
                let samples = view(&mesh, "sphere").samples();
                let area: f64 = samples.iter().map(|s| s.area).sum();
                let volume: f64 = samples.iter().map(|s| s.area * dot(s.position, s.normal) / 3.0).sum();
                let normal = mean_of(&samples, |s| {
                    assert!(dot(s.position, s.normal) > 0.0, "{degree:?}: {s:?}");
                    let exact = scaled(1.0 / length(s.position), s.position);
                    length(difference(s.normal, exact)).powi(2)
                });
                [(area / (4.0 * PI) - 1.0).abs(), (volume / (4.0 * PI / 3.0) - 1.0).abs(), normal.sqrt()]
            })
            .collect();
        for (i, (quantity, order)) in
            [("area", size_order), ("volume", size_order), ("normal", normal_order)].into_iter().enumerate()
        {
            let errors: Vec<_> = errors.iter().map(|e| e[i]).collect();
            assert_order(&errors, order, &format!("{degree:?}, {quantity} of a sphere"));
        }
    }
}

// Points.

/// Vector field that the elements contain, with different numbers in every component.
fn contained(degree: Degree, x: Vector) -> Vector {
    let linear = sum([[0.7, -0.4, 0.2], apply([[3.0, -2.0, 1.0], [0.5, 4.0, -6.0], [-1.0, 2.5, 5.0]], x)]);
    if degree == Degree::Linear {
        return linear;
    }
    let [x, y, z] = x;
    let quadratic = [x * x - 3.0 * y * z, 2.0 * x * y + z * z, 4.0 * x * z - 5.0 * y * y];
    sum([linear, quadratic])
}

/// At arbitrary points of every face of a distorted block, a field that the elements contain has its exact value at the position given for the point,
/// and the position lies in the plane of the face. The value of the position in the coordinates of the facet is checked too: `x₀ + ξ (x₁ - x₀) + η
/// (x₂ - x₀)` with straight edges. A position and a field that are both evaluated at a wrong point would otherwise agree.
#[test]
fn points_have_the_exact_value_of_contained_fields() {
    let place = Place::oblique();
    for degree in DEGREES {
        let mesh = place.mesh(block(degree, SIZE, CELLS, 0.15));
        let vectors = at_nodes(&mesh, |x| contained(degree, x));
        let values: Vec<_> = vectors.iter().map(|v| v[1]).collect();
        let scale = ROUND_OFF * largest(vectors.iter().copied());
        for (face, name) in FACES.into_iter().enumerate() {
            let side = view(&mesh, name);
            let facets = mesh.surface(name).expect("surface").facets();
            let axis = face / 2;
            let height = if face % 2 == 0 { 0.0 } else { SIZE[axis] };
            let normal = place.vector(scaled([-1.0, 1.0][face % 2], IDENTITY[axis]));
            for point in points(&mesh, name, &POINTS) {
                let case = format!("{degree:?}, {name}, {point:?}");
                let x = side.position(point).expect("point of a facet");
                assert_close(place.local(x)[axis], height, ROUND_OFF, &case);
                let corners: Vec<_> =
                    mesh.face_nodes(facets[point.facet].face).take(3).map(|n| mesh.nodes()[n]).collect();
                let along = [1, 2].map(|c| difference(corners[c], corners[0]));
                let expected =
                    sum([corners[0], scaled(point.xi[0], along[0]), scaled(point.xi[1], along[1])]);
                assert_vector(x, expected, ROUND_OFF, &case);
                assert_vector(side.normal(point).expect("point of a facet"), normal, ROUND_OFF, &case);
                let exact = contained(degree, x);
                let vector = side.vector(&vectors, point).expect("finite values");
                assert_vector(vector, exact, scale, &case);
                let value = side.value(&values, point).expect("finite values");
                assert_close(value, exact[1], scale, &case);
            }
        }
    }
}

/// Values without any relation between neighbouring nodes.
fn rough(mesh: &Mesh) -> Vec<f64> {
    (0..mesh.nodes().len()).map(|n| (37.0 * n as f64 + 1.0).sin()).collect()
}

/// Positions and values at the nodes are those of the nodes, in the order of `Mesh::face_nodes`. Both facets at an edge give the same position and
/// value along it, with any field. The edges of the facets on a sphere are curved, and every edge belongs to two facets.
#[test]
fn points_agree_with_nodes_and_across_edges() {
    for degree in DEGREES {
        let mesh = Mesh::new(ball(degree, 2)).expect("valid mesh");
        let side = view(&mesh, "sphere");
        let values = rough(&mesh);
        let facets = mesh.surface("sphere").expect("surface").facets();
        let mut edges: HashMap<[usize; 2], Vec<(Vector, f64)>> = HashMap::new();
        for (facet, sides) in facets.iter().enumerate() {
            let at = |xi: [f64; 2]| {
                let point = SurfacePoint { facet, xi };
                let position = side.position(point).expect("point of a facet");
                (position, side.value(&values, point).expect("finite values"))
            };
            let nodes: Vec<_> = mesh.face_nodes(sides.face).collect();
            for (&node, xi) in nodes.iter().zip(NODES) {
                let (position, value) = at(xi);
                let case = format!("{degree:?}, facet {facet}, node {node}");
                assert_vector(position, mesh.nodes()[node], ROUND_OFF, &case);
                assert_close(value, values[node], ROUND_OFF, &case);
            }
            for [a, b] in [[0, 1], [1, 2], [2, 0]] {
                // From the node with the smaller number to the other one.
                let [a, b] = if nodes[a] < nodes[b] { [a, b] } else { [b, a] };
                let along = |t: f64| [0, 1].map(|d| (1.0 - t) * NODES[a][d] + t * NODES[b][d]);
                edges
                    .entry([nodes[a], nodes[b]])
                    .or_default()
                    .extend([0.125, 0.5, 0.75].map(|t| at(along(t))));
            }
        }
        for (edge, found) in edges {
            let case = format!("{degree:?}, edge {edge:?}");
            assert_eq!(found.len(), 6, "{case}: two facets with three points each");
            for (a, b) in found[..3].iter().zip(&found[3..]) {
                assert_vector(a.0, b.0, ROUND_OFF, &case);
                assert_close(a.1, b.1, ROUND_OFF, &case);
            }
        }
    }
}

/// Wavy top of a block: `z = H + s(x, y)` with `s = S sin(a x + φ) sin(b y + ψ)`.
mod wavy {
    use super::{Degree, MeshData, Vector, length, mapped, scaled};

    const HEIGHT: f64 = 0.02;
    const AMPLITUDE: f64 = 0.004;
    const WAVE: [f64; 2] = [28.0, 21.0];
    const PHASE: [f64; 2] = [0.5, -0.4];

    fn waves(x: [f64; 2]) -> [(f64, f64); 2] {
        [0, 1].map(|d| (WAVE[d] * x[d] + PHASE[d]).sin_cos())
    }

    /// Height of the surface above the point (x, y).
    pub fn height(x: [f64; 2]) -> f64 {
        let [(p, _), (q, _)] = waves(x);
        HEIGHT + AMPLITUDE * p * q
    }

    /// Unit normal `(-∂s/∂x, -∂s/∂y, 1) / √(1 + |∇s|²)`.
    pub fn normal(x: [f64; 2]) -> Vector {
        let [(p, dp), (q, dq)] = waves(x);
        let normal = [-AMPLITUDE * WAVE[0] * dp * q, -AMPLITUDE * WAVE[1] * p * dq, 1.0];
        scaled(1.0 / length(normal), normal)
    }

    /// Mesh with `cells` along x and y over 0.1 by 0.1 m. The columns of nodes stay vertical, so that x and y are linear on every facet of `z1`.
    pub fn mesh(degree: Degree, cells: usize) -> MeshData {
        let planes: Vec<_> = (0..=cells).map(|i| 0.1 * i as f64 / cells as f64).collect();
        let names = ["x0", "x1", "y0", "y1", "z0", "z1"];
        mapped(degree, [&planes, &planes, &[0.0, HEIGHT]], names, |[x, y, z]| {
            [x, y, z / HEIGHT * height([x, y])]
        })
    }
}

/// Position, normal and fields on a curved surface that the elements do not contain. Over (x, y), a facet interpolates the height and the fields with
/// polynomials of degree p = 1 or 2, so their errors have order p + 1. The normal contains first derivatives of the height and has order p. Nothing
/// makes the cubic terms cancel, unlike on a sphere. A normal of the plane through the corners, or positions without the middle nodes, would have
/// orders 1 and 2 with quadratic elements.
#[test]
fn points_on_a_curved_surface_converge() {
    let temperature =
        |x: Vector| 300.0 + 40.0 * (22.0 * x[0] + 0.3).sin() * (17.0 * x[1] - 0.6).cos() + 900.0 * x[2];
    for (degree, order) in [(Degree::Linear, 2.0), (Degree::Quadratic, 3.0)] {
        let errors: Vec<[f64; 4]> = [4, 8, 16]
            .into_iter()
            .map(|cells| {
                let mesh = Mesh::new(wavy::mesh(degree, cells)).expect("valid mesh");
                let side = view(&mesh, "z1");
                let values = at_nodes(&mesh, temperature);
                let vectors = at_nodes(&mesh, manufactured::displacement);
                // Interior points, because some errors vanish at nodes and on edges.
                let points = points(&mesh, "z1", &POINTS[7..]);
                let mut squares = [0.0; 4];
                for &point in &points {
                    let [x, y, z] = side.position(point).expect("point of a facet");
                    let exact = [x, y, wavy::height([x, y])];
                    let normal = side.normal(point).expect("point of a facet");
                    let value = side.value(&values, point).expect("finite values");
                    let vector = side.vector(&vectors, point).expect("finite values");
                    for (sum, error) in squares.iter_mut().zip([
                        z - exact[2],
                        length(difference(normal, wavy::normal([x, y]))),
                        value - temperature(exact),
                        length(difference(vector, manufactured::displacement(exact))),
                    ]) {
                        *sum += error * error / points.len() as f64;
                    }
                }
                squares.map(f64::sqrt)
            })
            .collect();
        for (i, (quantity, order)) in
            [("position", order), ("normal", order - 1.0), ("value", order), ("vector", order)]
                .into_iter()
                .enumerate()
        {
            let errors: Vec<_> = errors.iter().map(|e| e[i]).collect();
            assert_order(&errors, order, &format!("{degree:?}, {quantity} on a curved surface"));
        }
    }
}

// Closest points.

/// Mesh of one element with the given corners and middles of the edges 0-1, 1-2 and 0-2 of its surface `face`. The last corner is the apex.
fn single(degree: Degree, corners: [Vector; 4], middles: [Vector; 3]) -> Mesh {
    let mut data = tetrahedron(degree, [1.0, 1.0, 1.0]);
    data.nodes[..4].copy_from_slice(&corners);
    if degree == Degree::Quadratic {
        data.nodes[4..7].copy_from_slice(&middles);
        for i in 0..3 {
            data.nodes[7 + i] = scaled(0.5, sum([corners[i], corners[3]]));
        }
    }
    Mesh::new(data).expect("valid mesh")
}

fn foot(side: &SurfaceView, position: Vector) -> Vector {
    let point = side.closest(position).expect("finite distance");
    side.position(point).expect("point of a facet")
}

/// The feet follow from the construction, because a triangle is convex: a position above the inside, one out from an edge at a right angle, or one in the
/// angle between the outward normals of two edges. Acute, right and obtuse triangles, also thin ones.
#[test]
fn closest_points_of_flat_faces() {
    let place = Place::oblique();
    for third in [[0.0, 0.02], [0.01, 0.02], [-0.02, 0.015], [0.05, 0.01], [0.012, 3e-5], [0.04, 3e-6]] {
        let corners: [[f64; 2]; 3] = [[0.0, 0.0], [0.03, 0.0], third];
        let middle = |i: usize, j: usize| [0, 1].map(|k| 0.5 * (corners[i][k] + corners[j][k]));
        let out = |i: usize| {
            let [[x, y], [u, v]] = [corners[i], corners[(i + 1) % 3]];
            let length = (u - x).hypot(v - y);
            [(v - y) / length, (x - u) / length]
        };
        // Twice the area divided by the longest edge.
        let edge = |i: usize| {
            (corners[i][0] - corners[(i + 1) % 3][0]).hypot(corners[i][1] - corners[(i + 1) % 3][1])
        };
        let lowest = 0.03 * third[1] / edge(0).max(edge(1)).max(edge(2));
        let plus = |a: [f64; 2], t: f64, b: [f64; 2]| [a[0] + t * b[0], a[1] + t * b[1]];
        for degree in [Degree::Linear, Degree::Quadratic] {
            let global = |[x, y]: [f64; 2], z: f64| place.global([x, y, z]);
            let apex = global(plus(third, 0.5, [-third[0], -third[1]]), 0.02);
            let mesh = single(
                degree,
                [global(corners[0], 0.0), global(corners[1], 0.0), global(third, 0.0), apex],
                [global(middle(0, 1), 0.0), global(middle(1, 2), 0.0), global(middle(0, 2), 0.0)],
            );
            let side = view(&mesh, "face");
            let mut cases = Vec::new();
            for height in [0.0, 1e-4, -0.02, 0.3, -40.0] {
                for [a, b] in POINTS {
                    let inside = [a * corners[1][0] + b * third[0], b * third[1]];
                    cases.push((inside, inside, height));
                }
                for i in 0..3 {
                    for beyond in [1e-5, 0.02, 5.0] {
                        for part in [0.1, 0.5, 0.85] {
                            let [a, b] = [corners[i], corners[(i + 1) % 3]];
                            let on_edge = [0, 1].map(|k| (1.0 - part) * a[k] + part * b[k]);
                            cases.push((plus(on_edge, beyond, out(i)), on_edge, height));
                        }
                        let corner = plus(plus(corners[i], beyond, out(i)), 0.4 * beyond, out((i + 2) % 3));
                        cases.push((corner, corners[i], height));
                    }
                }
            }
            for (at, expected, height) in cases {
                let position = global(at, height);
                let expected = global(expected, 0.0);
                // Nodes and positions are rounded. The tilt of a triangle by this is its ratio to the height of the triangle, and moves the foot by the
                // distance times the tilt.
                let rounding = |x: Vector| f64::EPSILON * length(x);
                let distance = length(difference(position, expected));
                let tolerance =
                    16.0 * (rounding(position) + rounding(place.origin) * (1.0 + distance / lowest));
                let case = format!("{degree:?}, {third:?}, {at:?}, height {height}");
                assert_vector(foot(&side, position), expected, tolerance, &case);
            }
        }
    }
    let mesh = Mesh::new(tetrahedron(Degree::Linear, [1.0; 3])).expect("valid mesh");
    for position in [[f64::NAN, 0.0, 0.0], [0.0, f64::INFINITY, 0.0], [0.0, 0.0, 1e200]] {
        assert!(view(&mesh, "face").closest(position).is_err(), "{position:?}");
    }
}

/// Above the deepest line of the trough `z = c (x - a)²`, which six-node triangles contain exactly, the foot is on this line up to the radius of curvature
/// `1 / (2 c)`, and below it at any distance.
#[test]
fn closest_points_of_a_trough() {
    const A: f64 = 0.37;
    for c in [0.3, 0.05] {
        let on = |x: f64, y: f64| [x, y, c * (x - A) * (x - A)];
        let mesh = single(
            Degree::Quadratic,
            [on(0.0, 0.0), on(1.0, 0.0), on(0.0, 1.0), [0.3, 0.3, 1.0]],
            [on(0.5, 0.0), on(0.5, 0.5), on(0.0, 0.5)],
        );
        let side = view(&mesh, "face");
        let radius = 0.5 / c;
        let above = (1..=99).map(|i| f64::from(i) * 0.01 * radius);
        let below = (0..600).map(|i| -1e-3 * 1.0233_f64.powi(i));
        for height in above.chain(below) {
            for y in [0.05, 0.4] {
                let found = foot(&side, [A, y, height]);
                // Rounding in the position is magnified near the centre of curvature.
                let tolerance = 1e-14 * (1.0 + height.abs()) / (1.0 - height / radius).min(1.0);
                assert_vector(found, [A, y, 0.0], tolerance, &format!("c = {c}, height {height}"));
            }
        }
    }
}

/// Strongly curved facets, on which the distance has several minima. No point of a raster is closer, and every point found can be evaluated.
#[test]
fn closest_points_of_strongly_curved_facets() {
    // Evenly spread numbers between 0 and 1: multiples of irrational numbers without their integer part.
    let spread =
        |i: usize, k: usize| (i as f64 * [0.754877, 0.569840, 0.245122, 0.819173, 0.671044][k]).fract();
    let raster: Vec<[f64; 2]> =
        (0..=40).flat_map(|i| (0..=40 - i).map(move |j| [i as f64 / 40.0, j as f64 / 40.0])).collect();
    let corners = [[0.0; 3], [1.0, 0.0, 0.0], [0.473763, 0.629150, 0.0], [0.4, 0.3, 1.2]];
    for facet in 1..=40 {
        let moved = |k: usize, [x, y, z]: Vector| {
            let shift = |i: usize| spread(3 * facet + k, i) - 0.5;
            [x + 0.1 * shift(0), y + 0.1 * shift(1), z + 0.4 * shift(2)]
        };
        let middle = |i: usize, j: usize| scaled(0.5, sum([corners[i], corners[j]]));
        let middles = [moved(0, middle(0, 1)), moved(1, middle(1, 2)), moved(2, middle(0, 2))];
        let mesh = single(Degree::Quadratic, corners, middles);
        let side = view(&mesh, "face");
        let positions = points(&mesh, "face", &raster);
        let positions: Vec<_> =
            positions.iter().map(|&p| side.position(p).expect("point of a facet")).collect();
        for i in 1..=100 {
            let scale = [0.3, 2.0, 20.0][i % 3];
            let position = std::array::from_fn(|k| [0.5, 0.2, 0.0][k] + scale * (spread(i, k) - 0.5));
            let found = length(difference(foot(&side, position), position));
            let nearest = positions.iter().map(|&x| length(difference(x, position))).fold(f64::MAX, f64::min);
            assert!(
                found <= nearest + 1e-14 * scale,
                "{middles:?}, {position:?}: {found} instead of {nearest}"
            );
        }
    }
}

/// Feet on edges of facets that are so strongly curved that the distance is not convex across the edge. The expected positions come from a search
/// with 40 digits in a separate program.
#[test]
fn closest_points_on_edges_of_strongly_curved_facets() {
    for (position, third, middles, expected) in [
        (
            [0.49462191320406357, -0.5710275423774573, -1.0223855624388687],
            [0.28243598672946324, 0.6419077312651087, 0.0],
            [
                [0.4953839651070687, 0.024632959472210426, 0.09557216527492945],
                [0.6308683865453092, 0.3222518727490432, 0.06061750977639651],
                [0.1574920655531707, 0.3222512775515097, -0.06563464085359015],
            ],
            [0.4666937543481582, 0.024551769096100594, 0.0952571588684497],
        ),
        (
            [2.1380087487295967, 3.6305345315206443, 5.329192796954485],
            [0.5965024944298933, 0.8960497723206498, 0.0],
            [
                [0.4837002159942152, 0.10363539846476653, -0.11406862271945832],
                [0.7922640375343029, 0.5403118421099424, 0.06357117914321757],
                [0.3398960787357978, 0.346986508504862, 0.2341363166447459],
            ],
            [0.5647668440096776, 0.8047556657054578, 0.06243069763324831],
        ),
    ] {
        let mesh = single(Degree::Quadratic, [[0.0; 3], [1.0, 0.0, 0.0], third, [0.5, 0.35, 1.5]], middles);
        assert_vector(foot(&view(&mesh, "face"), position), expected, 1e-12, &format!("{position:?}"));
    }
}

/// Positions around a curved surface whose feet lie on edges between facets and at its border. Each can be evaluated, and it is the foot on the sphere up to the
/// difference between the sphere and the facets.
#[test]
fn closest_points_on_edges_can_be_evaluated() {
    let mesh = Mesh::new(cored_octant(Degree::Quadratic, 3)).expect("valid mesh");
    let side = view(&mesh, "outer");
    for facet in 0..mesh.surface("outer").expect("surface").facets().len() {
        for i in 0..=30 {
            let t = f64::from(i) / 30.0;
            for xi in [[t, 1.0 - t], [t, 0.0], [0.0, t]] {
                let on_edge = side.position(SurfacePoint { facet, xi }).expect("point of a facet");
                for factor in [0.9, 0.999, 1.0, 1.001, 1.1, 3.0] {
                    for aside in [0.0, 1e-9, -1e-3] {
                        let position = sum([scaled(factor, on_edge), [aside, -aside, aside]]);
                        let found = length(difference(foot(&side, position), position));
                        assert!(found <= length(difference(on_edge, position)) + 1e-15, "{position:?}");
                    }
                }
            }
        }
    }
}

/// Every point of a curved surface is closest to itself, and after a move along the normal, the surface is not farther away than this move.
/// No other point of a fine raster is closer, wherever the position is.
#[test]
fn closest_points_of_a_curved_surface() {
    for degree in [Degree::Linear, Degree::Quadratic] {
        let mesh = Mesh::new(wavy::mesh(degree, 4)).expect("valid mesh");
        let side = view(&mesh, "z1");
        let raster: Vec<[f64; 2]> =
            (0..=20).flat_map(|i| (0..=20 - i).map(move |j| [i as f64 / 20.0, j as f64 / 20.0])).collect();
        let raster = points(&mesh, "z1", &raster);
        let raster: Vec<Vector> =
            raster.iter().map(|&p| side.position(p).expect("point of a facet")).collect();
        let size =
            raster.iter().flat_map(|a| raster.iter().map(|b| length(difference(*a, *b)))).fold(0.0, f64::max);
        for point in points(&mesh, "z1", &POINTS) {
            let position = side.position(point).expect("point of a facet");
            let found = side.position(side.closest(position).expect("finite")).expect("point of a facet");
            assert_vector(found, position, 1e-14 * size, &format!("{degree:?}, on the surface"));
            let normal = side.normal(point).expect("point of a facet");
            for distance in [-0.4 * size, -1e-3 * size, 1e-3 * size, 0.1 * size, 2.0 * size] {
                let position = sum([position, normal.map(|n| distance * n)]);
                let foot = side.position(side.closest(position).expect("finite")).expect("point of a facet");
                let found = length(difference(foot, position));
                let nearest =
                    raster.iter().map(|&x| length(difference(x, position))).fold(f64::MAX, f64::min);
                assert!(
                    found <= nearest + 1e-12 * size,
                    "{degree:?}, {position:?}: {found} instead of {nearest}"
                );
                assert!(found <= distance.abs() * (1.0 + 1e-12), "{degree:?}: {found} instead of {distance}");
            }
        }
    }
}

/// The weights give the same values as the evaluation, and add up to 1.
#[test]
fn weights_of_points_are_those_of_their_values() {
    let mesh = Mesh::new(wavy::mesh(Degree::Quadratic, 2)).expect("valid mesh");
    let side = view(&mesh, "z1");
    let values = at_nodes(&mesh, |x| 300.0 + 1e3 * x[0] - 2e3 * x[1] * x[2]);
    for point in points(&mesh, "z1", &POINTS) {
        let weights = side.weights(point).expect("point of a facet");
        assert_close(weights.iter().map(|w| w.1).sum(), 1.0, 1e-15, "sum");
        let value = weights.iter().map(|&(node, weight)| weight * values[node]).sum();
        assert_close(value, side.value(&values, point).expect("finite values"), 1e-12, "value");
    }
}

// Surfaces inside the body.

/// Coordinate across the x axis of the joint between `lower` and `upper`.
const JOINT: f64 = 0.05;
const SECTION: [f64; 2] = [0.05, 0.04];

/// Distorted bar whose regions are listed in the given order.
fn bar(degree: Degree, names: [&str; 2]) -> MeshData {
    let across = [0.0, 0.02, JOINT, 0.07, 0.12];
    let planes: [&[f64]; 3] = [&across, &[0.0, 0.02, 0.035, SECTION[0]], &[0.0, 0.015, SECTION[1]]];
    let mesh = distorted_grid(degree, planes, 0.15, &[JOINT]);
    let mut mesh = divide(mesh, ["lower", "upper"], "joint", |x| x[0] > JOINT);
    mesh.regions.sort_by_key(|(name, _)| names.iter().position(|n| n == name));
    mesh
}

/// Nodal values from a function of the region and the position. Elements of two regions share nodes only if the mesh is not split.
fn by_region(mesh: &Mesh, field: impl Fn(&str, Vector) -> Vector) -> Vec<Vector> {
    let mut values = vec![[f64::NAN; 3]; mesh.nodes().len()];
    for region in mesh.regions() {
        for &n in region.elements().iter().flat_map(|&e| mesh.elements().nodes(e)) {
            values[n] = field(region.name(), mesh.nodes()[n]);
        }
    }
    values
}

/// A flat joint, with the regions listed in both orders. The first side belongs to the region listed first, and its normal points out of it. The
/// other side has the opposite normal, and the same point is the same place on both. Where the mesh is split, each side has the nodes and the field
/// of its own region; otherwise both share them.
///
/// The fields of the two parts differ by a large jump, so that an exchange or a mean of the sides is visible.
#[test]
fn sides_of_a_joint_have_opposite_normals_and_their_own_values() {
    let area = SECTION[0] * SECTION[1];
    for degree in DEGREES {
        for names in [["lower", "upper"], ["upper", "lower"]] {
            for split in [false, true] {
                let mesh = Mesh::new(bar(degree, names)).expect("valid mesh");
                let mesh = if split { mesh.split(&["joint"]).expect("internal surface") } else { mesh };
                let exact = |region: &str, x: Vector| {
                    let jump = if split && region == "upper" { [50.0, -70.0, 90.0] } else { [0.0; 3] };
                    sum([contained(degree, x), jump])
                };
                let vectors = by_region(&mesh, exact);
                let values: Vec<_> = vectors.iter().map(|v| v[2]).collect();
                let first = view(&mesh, "joint");
                let second = first.opposite().expect("no part lies on the boundary");
                let sides = [&first, &second];
                let scale = ROUND_OFF * largest(vectors.iter().copied());
                let case = format!("{degree:?}, {names:?}, split {split}");
                for point in points(&mesh, "joint", &POINTS) {
                    let positions = sides.map(|side| side.position(point).expect("point of a facet"));
                    assert_vector(positions[0], positions[1], ROUND_OFF, &format!("{case}: same place"));
                    for (side, region) in sides.into_iter().zip(names) {
                        let case = format!("{case}, {region}, {point:?}");
                        let normal = [if region == "lower" { 1.0 } else { -1.0 }, 0.0, 0.0];
                        let found = side.normal(point).expect("point of a facet");
                        assert_vector(found, normal, ROUND_OFF, &case);
                        let expected = exact(region, positions[0]);
                        let found = side.vector(&vectors, point).expect("finite values");
                        assert_vector(found, expected, scale, &case);
                        let found = side.value(&values, point).expect("finite values");
                        assert_close(found, expected[2], scale, &case);
                    }
                }
                let centre = [JOINT, 0.5 * SECTION[0], 0.5 * SECTION[1]];
                for (side, region) in sides.into_iter().zip(names) {
                    let case = format!("{case}, {region}");
                    let samples = side.samples();
                    assert_close(samples.iter().map(|s| s.area).sum(), area, ROUND_OFF * area, &case);
                    let normal = sum(samples.iter().map(|s| scaled(s.area / area, s.normal)));
                    let expected = [if region == "lower" { 1.0 } else { -1.0 }, 0.0, 0.0];
                    assert_vector(normal, expected, ROUND_OFF, &case);

                    let elements = mesh.region(region).expect("region").elements();
                    let own: BTreeSet<_> =
                        elements.iter().flat_map(|&e| mesh.elements().nodes(e)).copied().collect();
                    let on_joint: Vec<_> = own.into_iter().filter(|&n| mesh.nodes()[n][0] == JOINT).collect();
                    let weights = side.nodal_weights();
                    assert_eq!(weights.iter().map(|w| w.0).collect::<Vec<_>>(), on_joint, "{case}: nodes");
                    let moment = sum(weights.iter().map(|&(n, w)| scaled(w / area, mesh.nodes()[n])));
                    assert_vector(moment, centre, ROUND_OFF, &case);

                    // A rigid motion of this part alone, and no value at all on the other one.
                    let motion = Motion::example();
                    let displacement =
                        by_region(
                            &mesh,
                            |r, x| {
                                if split && r != region { [f64::NAN; 3] } else { motion.at(x) }
                            },
                        );
                    let fit = side.rigid_fit(&displacement).expect("finite values on this side");
                    assert_rigid(&fit, &motion, centre, 1.0, &case);
                    let first: Vec<_> = displacement.iter().map(|u| u[0]).collect();
                    let mean = side.mean(&first).expect("finite values on this side");
                    assert_close(mean, motion.at(centre)[0], ROUND_OFF * motion.size(), &case);
                }
                let shared =
                    first.nodal_weights().iter().zip(second.nodal_weights()).all(|(a, b)| a.0 == b.0);
                assert_eq!(shared, !split, "{case}: shared nodes");
            }
        }
    }
}

/// A curved joint around a core: the middle nodes of the two sides have to match, too. The normal points away from the centre on the side of the
/// core, which is listed first, and the other side of the other side is the first one again.
#[test]
fn sides_of_a_curved_joint_match() {
    for degree in DEGREES {
        let mesh = Mesh::new(cored_octant(degree, 6)).expect("valid mesh");
        let mesh = mesh.split(&["joint"]).expect("internal surface");
        let values: Vec<_> =
            by_region(&mesh, |region, x| [x[0] + if region == "core" { 7.0 } else { -5.0 }, 0.0, 0.0])
                .iter()
                .map(|v| v[0])
                .collect();
        let core = view(&mesh, "joint");
        let shell = core.opposite().expect("no part lies on the boundary");
        let core_again = shell.opposite().expect("no part lies on the boundary");
        for point in points(&mesh, "joint", &POINTS) {
            let case = format!("{degree:?}, {point:?}");
            let x = core.position(point).expect("point of a facet");
            let normal = core.normal(point).expect("point of a facet");
            assert!(dot(normal, x) > 0.0, "{case}: normal {normal:?} at {x:?}");
            assert_vector(shell.position(point).expect("point of a facet"), x, ROUND_OFF, &case);
            let opposite = shell.normal(point).expect("point of a facet");
            assert_vector(opposite, scaled(-1.0, normal), ROUND_OFF, &case);
            // Curved elements contain the position itself, and with it every linear field. Its largest value is 8.
            for (side, constant) in [(&core, 7.0), (&shell, -5.0), (&core_again, 7.0)] {
                let value = side.value(&values, point).expect("finite values");
                assert_close(value, x[0] + constant, 8.0 * ROUND_OFF, &case);
            }
            assert_eq!(core_again.normal(point), core.normal(point), "{case}");
        }
        let samples = [&core, &shell].map(|side| side.samples());
        assert_eq!(samples[0].len(), samples[1].len());
        let areas = samples.map(|s| s.iter().map(|s| s.area).sum::<f64>());
        assert_close(areas[0], areas[1], ROUND_OFF * areas[0], "areas of both sides");
    }
}

/// A surface on the boundary has no other side, and neither has one of which only a part lies there. Every facet still has the normal out of its own
/// element.
#[test]
fn surfaces_on_the_boundary_have_no_opposite() {
    for degree in DEGREES {
        let mut data = bar(degree, ["lower", "upper"]);
        add_faces(&mut data, "both", |x| x[0] == 0.0 || x[0] == JOINT);
        let mesh = Mesh::new(data).expect("valid mesh");
        for name in FACES {
            assert!(view(&mesh, name).opposite().is_none(), "{degree:?}, {name}");
        }
        assert!(view(&mesh, "joint").opposite().is_some(), "{degree:?}");
        let both = view(&mesh, "both");
        assert!(both.opposite().is_none(), "{degree:?}");
        let mut areas = [0.0; 2];
        for sample in both.samples() {
            let inside = sample.position[0] > 0.5 * JOINT;
            let normal = [if inside { 1.0 } else { -1.0 }, 0.0, 0.0];
            assert_vector(sample.normal, normal, ROUND_OFF, &format!("{degree:?}, {sample:?}"));
            areas[usize::from(inside)] += sample.area;
        }
        let area = SECTION[0] * SECTION[1];
        areas.iter().for_each(|&a| assert_close(a, area, ROUND_OFF * area, "both parts"));
    }
}

/// A surface has two sides if no region lies on both of them. The two joints of a part in the middle of three are one surface around this part if it
/// is listed first. If it is listed between the others, it lies behind one joint and in front of the other. A cut through a single region has no
/// sides at all.
#[test]
fn surfaces_need_different_regions_on_their_sides() {
    let planes: [&[f64]; 3] = [&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[0.0, 1.0], &[0.0, 1.0]];
    for degree in DEGREES {
        let mut data = grid(degree, planes);
        add_faces(&mut data, "joints", |x| x[0] == 2.0 || x[0] == 4.0);
        let single = Mesh::new(data.clone()).expect("valid mesh");
        let error = SurfaceView::new(&single, "joints").err();
        assert_eq!(error, Some(SurfaceError::NoSides("joints".into())), "{degree:?}: one region");

        // The elements come in layers of six along x.
        let part = |from: usize| (6 * from..6 * (from + 2)).collect::<Vec<_>>();
        let with_regions = |regions: [(&str, usize); 3]| {
            let mut data = data.clone();
            data.regions = regions.map(|(name, from)| (name.to_owned(), part(from))).to_vec();
            Mesh::new(data).expect("valid mesh")
        };
        let between = with_regions([("left", 0), ("middle", 2), ("right", 4)]);
        let error = SurfaceView::new(&between, "joints").err();
        assert_eq!(error, Some(SurfaceError::NoSides("joints".into())), "{degree:?}: in order");

        let around = with_regions([("middle", 2), ("left", 0), ("right", 4)]);
        let middle = view(&around, "joints");
        let others = middle.opposite().expect("no part lies on the boundary");
        for (side, sign) in [(middle, 1.0), (others, -1.0)] {
            for sample in side.samples() {
                let normal = [sign * (sample.position[0] - 3.0), 0.0, 0.0];
                assert_vector(sample.normal, normal, ROUND_OFF, &format!("{degree:?}, {sample:?}"));
            }
        }
    }
}

// Rigid motions.

/// Small rigid motion `t + ω × (x - c)`.
#[derive(Debug, Clone, Copy)]
struct Motion {
    centre: Vector,
    translation: Vector,
    rotation: Vector,
}

impl Motion {
    /// All components differ, and the centre lies outside of the bodies.
    fn example() -> Self {
        Self { centre: [0.2, -0.1, 0.3], translation: [3e-5, -1e-5, 2e-5], rotation: [2e-4, -1e-4, 3e-4] }
    }

    fn at(&self, x: Vector) -> Vector {
        sum([self.translation, cross(self.rotation, difference(x, self.centre))])
    }

    /// Scale of the displacement of a body of about 1 m.
    fn size(&self) -> f64 {
        length(self.translation) + length(self.rotation)
    }
}

/// Checks the fit of a motion without deformation on a surface of about the given size in m.
#[track_caller]
fn assert_rigid(fit: &RigidFit, motion: &Motion, centroid: Vector, size: f64, case: &str) {
    let scale = ROUND_OFF * motion.size();
    assert_vector(fit.centroid, centroid, ROUND_OFF * size.max(1.0), &format!("{case}: centroid"));
    assert_vector(fit.translation, motion.at(centroid), scale, &format!("{case}: translation"));
    assert_vector(fit.rotation, motion.rotation, scale / size, &format!("{case}: rotation"));
    assert!(fit.residual <= scale, "{case}: {:e} m left", fit.residual);
}

/// A rigid motion is linear, so all elements contain it, also if they are curved, and nothing is left. The translation is that of the centroid and
/// not of the origin or the centre of rotation. The residual is tested to round-off: the difference of two mean squares would leave its square root,
/// about 1e-8 of the displacement.
#[test]
fn rigid_motions_are_found_exactly() {
    let motion = Motion::example();
    let place = Place::oblique();
    for degree in DEGREES {
        let mesh = place.mesh(block(degree, SIZE, CELLS, 0.15));
        let displacement = at_nodes(&mesh, |x| motion.at(x));
        for (face, name) in FACES.into_iter().enumerate() {
            let mut centre = scaled(0.5, SIZE);
            centre[face / 2] = if face % 2 == 0 { 0.0 } else { SIZE[face / 2] };
            let fit = view(&mesh, name).rigid_fit(&displacement).expect("finite values");
            assert_rigid(&fit, &motion, place.global(centre), 0.05, &format!("{degree:?}, {name}"));
        }

        let mesh = place.mesh(tetrahedron(degree, [0.03, 0.05, 0.04]));
        let fit = view(&mesh, "face").rigid_fit(&at_nodes(&mesh, |x| motion.at(x))).expect("finite values");
        assert_rigid(
            &fit,
            &motion,
            place.global([0.01, 0.05 / 3.0, 0.0]),
            0.03,
            &format!("{degree:?}, one facet"),
        );

        let bodies = [
            (hollow_cylinder(degree, [0.05, 0.1], 0.04, [2, 4, 2]), ["inner", "outer"], 0.05),
            (elliptic_plate(degree, [2, 4, 2], 3.0), ["inner", "outer"], 1.0),
            (cored_octant(degree, 6), ["joint", "outer"], 0.5),
        ];
        for (data, surfaces, size) in bodies {
            let mesh = place.mesh(data);
            for name in surfaces {
                let side = view(&mesh, name);
                let samples = side.samples();
                let centroid = [0, 1, 2].map(|d| mean_of(&samples, |s| s.position[d]));
                let fit = side.rigid_fit(&at_nodes(&mesh, |x| motion.at(x))).expect("finite values");
                assert_rigid(&fit, &motion, centroid, size, &format!("{degree:?}, {name}, size {size} m"));
            }
        }
    }
}

/// Fit of a field that is no rigid motion, on a right triangle with the legs a and b and the area A. X and Y are the distances from the right angle
/// along the legs, and n is the normal,
///
/// ```text
/// u = t₀ + ω₀ × (x - c) + κ X² n + g Y e₁ .
/// ```
///
/// Means over the triangle follow from `<(X/a)^p (Y/b)^q> = 2 p! q! / (p + q + 2)!`, and covariances from these:
///
/// ```text
/// <X²> = a²/6,   cov(X, X) = a²/18,   cov(X, Y) = -a b/36,   cov(Y, Y) = b²/18,
/// cov(X², X) = a³/10 - a³/18 = 2 a³/45,   cov(X², Y) = a² b/30 - a² b/18 = -a² b/45,   var(X²) = a⁴/15 - a⁴/36 .
/// ```
///
/// - The plane `p X + q Y` closest to `X²` has `p = 4a/5` and `q = 0`, which solves both normal equations. `var - p cov(X², X) = a⁴/300` is left. A
///   fit that ignores `cov(X, Y)` would find `q = -2 a²/(5 b)`. Along n, `ω × r` is `ω₁ Y - ω₂ X`, so `ω₂ = -κ p`.
/// - In the plane, the best rotation is `ω₃ = <r × u>₃ / <r²> = -g b²/(a² + b²)`, and `g² (b²/18) a²/(a² + b²)` is left.
/// - The centroid moves by `κ a²/6` along n and by `g b/3` along e₁.
///
/// The elements contain the field, so the result is the same with one facet and with many of different sizes.
#[test]
fn deformation_of_a_triangle_is_fitted_exactly() {
    let [a, b] = [0.03, 0.05];
    let (kappa, g) = (0.4, 2e-4);
    let start = Motion::example();
    let quadratic = Degree::Quadratic;
    // The legs of the second triangle start at the corner (a, 0) of a rectangle, and its diagonal joins (0, 0) and (a, b). Its planes have the same
    // spacing in both directions, so that the diagonals of the cells lie on that of the rectangle.
    let planes = [a, b].map(|size| graded(size, 5, 6.0));
    let mut rectangle = grid(quadratic, [&planes[0], &planes[1], &[0.0, 0.01]]);
    add_part(&mut rectangle, "z1", "face", |x| x[0] / a > x[1] / b);
    // Corner at the right angle, and the axes e₁, e₂ and n = e₁ × e₂ as columns.
    let bodies = [
        ("one facet", tetrahedron(quadratic, [a, b, 0.04]), [0.0; 3], IDENTITY),
        ("25 facets", rectangle, [a, 0.0, 0.01], [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
    ];
    for (case, data, corner, axes) in bodies {
        let place = Place::oblique();
        let mesh = place.mesh(data);
        let global = |v: Vector| place.vector(apply(axes, v));
        let centroid = sum([place.global(corner), global([a / 3.0, b / 3.0, 0.0])]);
        let motion = Motion { centre: centroid, ..start };
        let displacement = at_nodes(&mesh, |x| {
            let [x1, x2, _] = apply(transposed(axes), difference(place.local(x), corner));
            sum([motion.at(x), global([g * x2, 0.0, kappa * x1 * x1])])
        });
        let fit = view(&mesh, "face").rigid_fit(&displacement).expect("finite values");

        let square = a * a + b * b;
        let translation = sum([start.translation, global([g * b / 3.0, 0.0, kappa * a * a / 6.0])]);
        let rotation = sum([start.rotation, global([0.0, -0.8 * kappa * a, -g * b * b / square])]);
        let residual = ((kappa * a * a).powi(2) / 300.0 + (g * a * b).powi(2) / (18.0 * square)).sqrt();
        println!("{case}: {fit:?}, expected residual {residual:e}");
        let scale = ROUND_OFF * largest(displacement);
        assert_vector(fit.centroid, centroid, ROUND_OFF, &format!("{case}: centroid"));
        assert_vector(fit.translation, translation, scale, &format!("{case}: translation"));
        assert_vector(fit.rotation, rotation, scale / a, &format!("{case}: rotation"));
        assert_close(fit.residual, residual, scale, &format!("{case}: residual"));
    }
}

/// The displacement `M x` on the whole unit sphere. Its mean `<x_i x_j>` is `δ_ij / 3`, so the fitted rotation is that of the skew part of M, and
/// nothing of the symmetric part S. What is left is `<|S x|²> = tr(S²) / 3`. This tests all components of the rotation about a surface with an extent
/// along every axis.
///
/// The triangles have the symmetry of the octahedron, so their `<x_i x_j>` is also a multiple of `δ_ij` and the rotation is exact on every mesh. The
/// residual follows the mean radius, with order 2 and 4.
#[test]
fn deformation_of_a_sphere_is_fitted() {
    let skew: Vector = [2e-4, -1e-4, 3e-4];
    let symmetric = [[3e-4, 1e-4, -2e-4], [1e-4, -5e-4, 4e-4], [-2e-4, 4e-4, 1e-4]];
    let strain = (symmetric.iter().map(|&row| dot(row, row)).sum::<f64>() / 3.0).sqrt();
    for (degree, order) in [(Degree::Linear, 2.0), (Degree::Quadratic, 4.0)] {
        let errors: Vec<_> = (1..=4)
            .map(|level| {
                let case = format!("{degree:?}, level {level}");
                let mesh = Mesh::new(ball(degree, level)).expect("valid mesh");
                let displacement = at_nodes(&mesh, |x| sum([cross(skew, x), apply(symmetric, x)]));
                let fit = view(&mesh, "sphere").rigid_fit(&displacement).expect("finite values");
                let scale = ROUND_OFF * largest(displacement);
                assert_vector(fit.centroid, [0.0; 3], ROUND_OFF, &format!("{case}: centroid"));
                assert_vector(fit.translation, [0.0; 3], scale, &format!("{case}: translation"));
                assert_vector(fit.rotation, skew, scale, &format!("{case}: rotation"));
                (fit.residual / strain - 1.0).abs()
            })
            .collect();
        assert_order(&errors, order, &format!("{degree:?}, residual on a sphere"));
    }
}

/// What characterizes the closest rigid motion to any displacement: the rest `d = u - t - ω × (x - c)` has no mean and no mean moment `(x - c) × d`.
/// The mean of its square is that of the residual. The displacement is without any relation between neighbouring nodes, and the surfaces are curved,
/// without symmetry. All integrals are sums over the samples.
#[test]
fn rest_of_a_fit_has_no_mean_and_no_moment() {
    for (case, data, name) in [
        ("octant", cored_octant(Degree::Quadratic, 6), "outer"),
        ("polyhedron", cored_octant(Degree::Linear, 6), "joint"),
        ("ellipse", elliptic_plate(Degree::Quadratic, [2, 4, 2], 3.0), "outer"),
        ("wavy top", wavy::mesh(Degree::Quadratic, 4), "z1"),
    ] {
        let mesh = Place::oblique().mesh(data);
        let values = rough(&mesh);
        let count = values.len();
        let displacement: Vec<Vector> =
            (0..count).map(|n| [values[n], values[(n + 7) % count], values[(n + 31) % count]]).collect();
        let side = view(&mesh, name);
        let fit = side.rigid_fit(&displacement).expect("finite values");
        let samples = side.samples();
        let mean = |value: &dyn Fn(&SurfaceSample) -> Vector| {
            [0, 1, 2].map(|d| mean_of(&samples, |sample| value(sample)[d]))
        };
        let motion = Motion { centre: fit.centroid, translation: fit.translation, rotation: fit.rotation };
        let rest = |s: &SurfaceSample| {
            let u = side.vector(&displacement, s.point).expect("finite values");
            difference(u, motion.at(s.position))
        };
        let arm = |s: &SurfaceSample| difference(s.position, fit.centroid);
        let size = mean_of(&samples, |s| dot(arm(s), arm(s))).sqrt();
        // The values are at most 1.
        let scale = ROUND_OFF;
        assert_vector(mean(&|s| s.position), fit.centroid, scale, &format!("{case}: centroid"));
        assert_vector(mean(&rest), [0.0; 3], scale, &format!("{case}: mean"));
        assert_vector(mean(&|s| cross(arm(s), rest(s))), [0.0; 3], scale * size, &format!("{case}: moment"));
        let residual = mean_of(&samples, |s| dot(rest(s), rest(s))).sqrt();
        assert_close(fit.residual, residual, scale, &format!("{case}: residual"));
    }
}

/// A body of size L = 0.1 m at a distance D of 27 km from the origin, with the displacement of the same body at the origin. Coordinates are then
/// rounded by up to `ε D / 2`, which is `δ = ε D / L` = 6e-11 of the size, and the results can differ by a few δ of the displacement. Moments about
/// the origin would be `(D / L)²` larger than those about the centroid, and lose `ε (D / L)²` = 1.6e-5.
///
/// The displacement contains a part that is no rigid motion, so that the residual does not vanish.
#[test]
fn fits_do_not_depend_on_the_origin() {
    for degree in DEGREES {
        for (name, data) in [
            ("z1", block(degree, SIZE, CELLS, 0.15)),
            ("outer", hollow_cylinder(degree, [0.05, 0.1], 0.04, [2, 4, 2])),
        ] {
            let near = Mesh::new(data.clone()).expect("valid mesh");
            let displacement =
                at_nodes(&near, |x| sum([Motion::example().at(x), manufactured::displacement(x)]));
            let expected = view(&near, name).rigid_fit(&displacement).expect("finite values");
            assert!(expected.residual > 1e-6, "a deformation is left: {expected:?}");
            for shift in [[0.7, -0.4, 0.9], [1e4, -2e4, 1.5e4]] {
                let far = Place { axes: IDENTITY, origin: shift }.mesh(data.clone());
                let fit = view(&far, name).rigid_fit(&displacement).expect("finite values");
                let case = format!("{degree:?}, {name}, shift {shift:?}");
                let rounding = f64::EPSILON * length(shift);
                let scale = ROUND_OFF.max(10.0 * rounding / 0.1) * largest(displacement.iter().copied());
                let centroid = sum([expected.centroid, shift]);
                assert_vector(fit.centroid, centroid, 10.0 * rounding, &case);
                assert_vector(fit.translation, expected.translation, scale, &case);
                assert_vector(fit.rotation, expected.rotation, scale / 0.1, &case);
                assert_close(fit.residual, expected.residual, scale, &case);
            }
        }
    }
}

// A warped mounting face.

/// Closest rigid motion to displacements `u` at points `x` with weights, given as (weight, x, u), by the same definition as that of the library but
/// in a separate program. `ω` solves `Σ w (r² I - r rᵀ) ω = Σ w r × u` with `r = x - c`, here with Cramer's rule.
fn fit_points(points: &[(f64, Vector, Vector)]) -> RigidFit {
    let total: f64 = points.iter().map(|p| p.0).sum();
    let mean = |value: &dyn Fn(Vector, Vector) -> Vector| {
        sum(points.iter().map(|&(w, x, u)| scaled(w / total, value(x, u))))
    };
    let centroid = mean(&|x, _| x);
    let translation = mean(&|_, u| u);
    let arm = |x| difference(x, centroid);
    let moment = mean(&|x, u| cross(arm(x), u));
    let [a, b, c] = [0, 1, 2].map(|i| {
        mean(&|x, _| {
            let r = arm(x);
            difference(scaled(dot(r, r), IDENTITY[i]), scaled(r[i], r))
        })
    });
    let determinant = dot(a, cross(b, c));
    let rotation = [cross(b, c), cross(c, a), cross(a, b)].map(|row| dot(row, moment) / determinant);
    let rest = mean(&|x, u| {
        let d = difference(u, sum([translation, cross(rotation, arm(x))]));
        [dot(d, d), 0.0, 0.0]
    });
    RigidFit { centroid, translation, rotation, residual: rest[0].sqrt() }
}

/// Displacement of the point `x` that moves with a fit.
fn moved(fit: &RigidFit, x: Vector) -> Vector {
    sum([fit.translation, cross(fit.rotation, difference(x, fit.centroid))])
}

/// Steel bracket of 100 x 40 x 10 mm that carries a heat source of 10 W on `pad`, the outer half of its top. The wall holds the end x = 0 at 293.15 K
/// without any motion, and the bottom is cooled by convection. The bracket grows along x and bends, because the top is warmer than the bottom, so
/// that the pad stretches and curves.
///
/// Returns the mesh, and the displacement at the nodes from conduction and elasticity.
fn warped_bracket(pad_planes: &[f64], across: &[f64]) -> (Mesh, Vec<Vector>) {
    const WALL: f64 = 293.15;
    const PAD: f64 = 0.05;
    let mut along: Vec<_> = (0..12).map(|i| PAD * f64::from(i) / 12.0).collect();
    along.extend(pad_planes.iter().map(|x| PAD + x));
    let mut data = grid(Degree::Quadratic, [&along, across, &[0.0, 0.005, 0.01]]);
    add_part(&mut data, "z1", "pad", |x| x[0] > PAD);
    let mesh = Mesh::new(data).expect("valid mesh");

    let conduction = ConductionModel {
        conductivities: named([("body", Conductivity::isotropic(16.0).expect("positive"))]),
        film_coefficients: named([("z0", 200.0)]),
        prescribed: ["x0".to_owned()].into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: named([("x0", Value::Uniform(WALL))]),
        ambient: named([("z0", Value::Uniform(WALL))]),
        fluxes: named([("pad", Value::Uniform(10.0 / (0.05 * 0.04)))]),
        ..Default::default()
    };
    let conduction = SteadyConduction::new(&mesh, &conduction, &SparseCholesky).expect("valid model");
    let temperature = conduction.solve(&loads).expect("valid loads").values;
    drop(conduction);

    let model = ElasticModel {
        elasticities: named([("body", Material::isotropic(195e9, 0.29).elasticity())]),
        expansions: named([("body", Expansion::isotropic(16e-6).expect("finite"))]),
        stress_free_temperatures: named([("body", WALL)]),
        supports: named([("x0", Support::fixed())]),
        ..Default::default()
    };
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let loads = ElasticLoads { temperature: Some(&temperature), ..Default::default() };
    let displacement = problem.solve(&loads).expect("valid loads").values;
    drop(problem);
    (mesh, displacement)
}

/// The rigid motion of a warped mounting face does not depend on where the mesh is fine. The pad of [`warped_bracket`] has equal elements in one
/// mesh, and in the other ones that grow by a factor of 10 from the corner at the middle of the bracket to the opposite one.
///
/// The limit of 1 % refers to the length of each fitted vector: the difference of the translations of the centroid relative to the translation, and
/// that of the rotations relative to the rotation. The residual has to agree to 1 % of itself. The bracket is symmetric about the plane y = 20 mm, so
/// the displacement along y and the rotations about x and z are zero. The meshes are not symmetric, and the same limit holds for what remains of
/// them.
///
/// For comparison, a fit in which every node of the face counts the same, evaluated at the same centroid. Its points crowd where the mesh is fine,
/// and the curvature and stretching of the pad then appear as translation and rotation. This must exceed the limit: otherwise the case would not show
/// whether the weights are right.
#[test]
fn rigid_motion_of_a_warped_face_does_not_depend_on_the_mesh() {
    const LIMIT: f64 = 0.01;
    let uniform = warped_bracket(&graded(0.05, 12, 1.0), &graded(0.04, 12, 1.0));
    let refined = warped_bracket(&graded(0.05, 12, 10.0), &graded(0.04, 12, 10.0));
    let [weighted, unweighted] = [true, false].map(|is_weighted| {
        [&uniform, &refined].map(|(mesh, displacement)| {
            let pad = view(mesh, "pad");
            let fit = pad.rigid_fit(displacement).expect("finite values");
            if is_weighted {
                let samples: Vec<_> = pad
                    .samples()
                    .iter()
                    .map(|s| (s.area, s.position, pad.vector(displacement, s.point).expect("finite values")))
                    .collect();
                let expected = fit_points(&samples);
                let scale = ROUND_OFF * length(expected.translation);
                assert_vector(fit.centroid, [0.075, 0.02, 0.01], ROUND_OFF, "centroid");
                assert_vector(fit.translation, expected.translation, scale, "translation");
                assert_vector(fit.rotation, expected.rotation, scale / 0.05, "rotation");
                assert_close(fit.residual, expected.residual, scale, "residual");
                return fit;
            }
            let nodes = pad.nodal_weights();
            let nodes: Vec<_> = nodes.iter().map(|&(n, _)| (1.0, mesh.nodes()[n], displacement[n])).collect();
            let all = fit_points(&nodes);
            RigidFit { translation: moved(&all, fit.centroid), centroid: fit.centroid, ..all }
        })
    });
    for fit in &weighted {
        let twist = fit.rotation[0].hypot(fit.rotation[2]) / length(fit.rotation);
        let sideways = fit.translation[1].abs() / length(fit.translation);
        assert!(twist < LIMIT && sideways < LIMIT, "no symmetry: {fit:?}");
    }
    let relative = |[a, b]: [Vector; 2]| length(difference(a, b)) / length(a);
    let compare = |fits: [RigidFit; 2], case: &str| {
        let translation = relative(fits.map(|f| f.translation));
        let rotation = relative(fits.map(|f| f.rotation));
        let residual = (fits[1].residual / fits[0].residual - 1.0).abs();
        println!("{case}: differences {translation:.1e}, {rotation:.1e} and {residual:.1e} of {:?}", fits[0]);
        [translation, rotation, residual]
    };
    let weighted = compare(weighted, "weighted by area");
    assert!(weighted.iter().all(|&d| d < LIMIT), "{weighted:?}");
    let [translation, rotation, _] = compare(unweighted, "all nodes the same");
    assert!(translation > LIMIT && rotation > LIMIT, "{translation:e}, {rotation:e}");
}

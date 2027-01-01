//! Reference elements, quadrature and geometry against exact values.
//!
//! No system is solved here, so exactly representable results are limited by round-off alone and the
//! tolerance is tighter than the 1e-10 used for patch tests.

use std::array::from_fn;

use thermo_fem::element::quadrature::{QuadratureRule, TET_1, TET_4, TET_14, TRI_1, TRI_3, TRI_7};
use thermo_fem::element::{
    GeometryError, ReferenceElement, TET4_FACES, TET10_FACES, Tet4, Tet10, Tri3, Tri6, map_surface,
    map_volume,
};

/// Round-off in a sum over the points of one rule.
const QUADRATURE: f64 = 1e-14;
/// Round-off accumulated over shape functions, Jacobian and inverse.
const ROUND_OFF: f64 = 1e-12;

/// Mid-edge nodes in the order of `docs/CONVENTIONS.md`; a triangle uses the first three.
const EDGES: [(usize, usize); 6] = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)];
/// Corners of the faces in internal order, from `docs/CONVENTIONS.md`.
const FACE_CORNERS: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];

const MM: f64 = 1e-3;
/// Corners with edges from node 0 of (4, 1, 0), (1, 3, 1) and (-1, 2, 5) mm, unequal and skewed.
const SKEWED: [[f64; 3]; 4] = [
    [10.0 * MM, -20.0 * MM, 5.0 * MM],
    [14.0 * MM, -19.0 * MM, 5.0 * MM],
    [11.0 * MM, -17.0 * MM, 6.0 * MM],
    [9.0 * MM, -18.0 * MM, 10.0 * MM],
];
/// 6V = (4, 1, 0) × (1, 3, 1) · (-1, 2, 5) = (1, -4, 11) · (-1, 2, 5) = 46 mm³.
const SKEWED_6V: f64 = 46.0 * MM * MM * MM;

const UNIT: [[f64; 3]; 4] = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
const CENTROID: [f64; 3] = [0.25; 3];
const STRAIGHT: [[f64; 3]; 6] = [[0.0; 3]; 6];

#[track_caller]
fn assert_close(actual: f64, expected: f64, scale: f64, tolerance: f64) {
    // Written so that NaN fails.
    assert!(
        (actual - expected).abs() <= tolerance * scale,
        "{actual:e} is not {expected:e} (scale {scale:e})"
    );
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    from_fn(|k| a[k] - b[k])
}

/// Σ N_i v_i
fn interpolate<const N: usize>(n: [f64; N], v: &[[f64; 3]; N]) -> [f64; 3] {
    from_fn(|k| n.iter().zip(v).map(|(n, v)| n * v[k]).sum())
}

/// Exponents of all monomials in `D` variables of total degree `degree`.
fn monomials<const D: usize>(degree: usize) -> Vec<[usize; D]> {
    let base = degree + 1;
    (0..base.pow(D as u32))
        .map(|code| from_fn(|k| code / base.pow(k as u32) % base))
        .filter(|e: &[usize; D]| e.iter().sum::<usize>() == degree)
        .collect()
}

fn evaluate<const D: usize>(exponents: [usize; D], xi: [f64; D]) -> f64 {
    xi.iter().zip(exponents).map(|(x, e)| x.powi(e as i32)).product()
}

/// Asymmetric interior points, so that permuted coordinates or nodes cannot cancel.
fn samples<const D: usize>() -> [[f64; D]; 4] {
    [[0.1, 0.2, 0.3], [0.55, 0.05, 0.15], [0.05, 0.7, 0.1], [0.2, 0.15, 0.6]].map(|p| from_fn(|k| p[k]))
}

/// Corners at the origin and the unit vectors, then edge midpoints in the order of `EDGES`.
fn expected_nodes<const D: usize, const N: usize>() -> [[f64; D]; N] {
    let corner = |i: usize| -> [f64; D] { from_fn(|k| f64::from(u8::from(i == k + 1))) };
    from_fn(|i| {
        let (a, b) = if i <= D { (i, i) } else { EDGES[i - D - 1] };
        from_fn(|k| 0.5 * (corner(a)[k] + corner(b)[k]))
    })
}

/// Tet10 with mid-edge nodes displaced from the edge midpoints.
fn tet10(corners: &[[f64; 3]; 4], displacements: &[[f64; 3]; 6]) -> [[f64; 3]; 10] {
    from_fn(|i| {
        if i < 4 {
            return corners[i];
        }
        let (a, b) = EDGES[i - 4];
        from_fn(|k| 0.5 * (corners[a][k] + corners[b][k]) + displacements[i - 4][k])
    })
}

fn rejected_determinant<E: ReferenceElement<3, N>, const N: usize>(x: &[[f64; 3]; N], xi: [f64; 3]) -> f64 {
    match map_volume::<E, N>(x, xi) {
        Err(GeometryError::NonPositiveJacobian { determinant }) => determinant,
        Err(error) => panic!("another error: {error}"),
        Ok(map) => panic!("accepted determinant {:e}", map.determinant),
    }
}

/// ∫ ξ^a η^b ζ^c over the unit simplex of dimension D is a! b! c! / (a + b + c + D)!.
#[test]
fn rules_integrate_exactly_their_stated_degree() {
    fn check<const D: usize>(rule: QuadratureRule<D>) {
        let factorial = |n: usize| (1..=n).map(|i| i as f64).product::<f64>();
        let relative_error = |e: [usize; D]| {
            let exact =
                e.iter().map(|&n| factorial(n)).product::<f64>() / factorial(e.iter().sum::<usize>() + D);
            let sum: f64 = rule.points.iter().map(|p| p.weight * evaluate(e, p.xi)).sum();
            (sum / exact - 1.0).abs()
        };
        for e in (0..=rule.degree).flat_map(monomials) {
            let error = relative_error(e);
            assert!(error <= QUADRATURE, "{} points, monomial {e:?}: {error:e}", rule.points.len());
        }
        // The stated degree is sharp. The error of a rule that is not exact is of the order of a percent.
        let worst = monomials(rule.degree + 1).into_iter().map(relative_error).fold(0.0, f64::max);
        assert!(worst > 1e-3, "{} points integrate degree {} too", rule.points.len(), rule.degree + 1);
    }
    [TRI_1, TRI_3, TRI_7].into_iter().for_each(check);
    [TET_1, TET_4, TET_14].into_iter().for_each(check);
}

/// Negative weights can make a mass matrix indefinite; points on the boundary or outside sample
/// other elements' material. Exactness alone allows both.
#[test]
fn rules_have_positive_weights_and_interior_points() {
    fn check<const D: usize>((rule, count): (QuadratureRule<D>, usize)) {
        assert_eq!(rule.points.len(), count);
        for p in rule.points {
            assert!(p.weight > 0.0, "{p:?}");
            assert!(p.xi.iter().all(|&x| x > 0.0) && p.xi.iter().sum::<f64>() < 1.0, "{p:?}");
        }
    }
    [(TRI_1, 1), (TRI_3, 3), (TRI_7, 7)].into_iter().for_each(check);
    [(TET_1, 1), (TET_4, 4), (TET_14, 14)].into_iter().for_each(check);
}

/// Fixes the node order and the position of each node.
#[test]
fn shape_functions_interpolate_at_the_conventional_nodes() {
    fn check<E: ReferenceElement<D, N>, const D: usize, const N: usize>() {
        let nodes = expected_nodes::<D, N>();
        assert_eq!(E::NODES, nodes);
        for (j, xi) in nodes.into_iter().enumerate() {
            for (i, value) in E::values(xi).into_iter().enumerate() {
                assert_close(value, f64::from(u8::from(i == j)), 1.0, ROUND_OFF);
            }
        }
    }
    check::<Tri3, 2, 3>();
    check::<Tri6, 2, 6>();
    check::<Tet4, 3, 4>();
    check::<Tet10, 3, 10>();
}

/// Σ N_i p(ξ_i) = p(ξ) for all monomials up to the element's degree. The constant is the partition of
/// unity. Interpolation at the nodes does not imply this: N_i² interpolates too.
#[test]
fn shape_functions_reproduce_polynomials_of_their_degree() {
    fn check<E: ReferenceElement<D, N>, const D: usize, const N: usize>(degree: usize) {
        for e in (0..=degree).flat_map(monomials::<D>) {
            for xi in samples() {
                let nodes = expected_nodes::<D, N>();
                let sum = E::values(xi).iter().zip(nodes).map(|(n, node)| n * evaluate(e, node)).sum();
                assert_close(sum, evaluate(e, xi), 1.0, ROUND_OFF);
            }
        }
    }
    check::<Tri3, 2, 3>(1);
    check::<Tri6, 2, 6>(2);
    check::<Tet4, 3, 4>(1);
    check::<Tet10, 3, 10>(2);
}

/// Central differences have no truncation error for polynomials up to degree two, so a large step is
/// used and only round-off remains.
#[test]
fn shape_gradients_are_derivatives_of_the_values() {
    fn check<E: ReferenceElement<D, N>, const D: usize, const N: usize>() {
        const STEP: f64 = 0.125;
        for xi in samples::<D>() {
            let gradients = E::gradients(xi);
            for k in 0..D {
                let shifted = |step: f64| E::values(from_fn(|m| if m == k { xi[m] + step } else { xi[m] }));
                let (plus, minus) = (shifted(STEP), shifted(-STEP));
                for i in 0..N {
                    assert_close(gradients[i][k], (plus[i] - minus[i]) / (2.0 * STEP), 1.0, ROUND_OFF);
                }
                // A constant field has no gradient. Zero values with zero gradients are consistent too.
                assert_close(gradients.iter().map(|g| g[k]).sum(), 0.0, 1.0, ROUND_OFF);
                assert!(gradients.iter().any(|g| g[k].abs() > 0.1));
            }
        }
    }
    check::<Tri3, 2, 3>();
    check::<Tri6, 2, 6>();
    check::<Tet4, 3, 4>();
    check::<Tet10, 3, 10>();
}

/// Mid-edge nodes follow from the corners, the Tri6 order 0-1, 1-2, 0-2 and the tetrahedron's edge table.
#[test]
fn face_tables_follow_the_conventions() {
    assert_eq!(TET4_FACES, FACE_CORNERS);
    let mid_node = |a: usize, b: usize| {
        4 + EDGES.iter().position(|&edge| edge == (a.min(b), a.max(b))).expect("every corner pair is an edge")
    };
    assert_eq!(
        TET10_FACES,
        FACE_CORNERS.map(|[a, b, c]| [a, b, c, mid_node(a, b), mid_node(b, c), mid_node(a, c)])
    );
}

/// For a flat face a, b, c opposite to corner d, the area vector n is fixed by three conditions:
/// n·(b-a) = 0, n·(c-a) = 0 and, if it points outward, n·(d-a) = -6V.
#[test]
fn face_area_vectors_point_outward() {
    let quadratic = tet10(&SKEWED, &STRAIGHT);
    for f in 0..4 {
        let [a, b, c] = FACE_CORNERS[f].map(|i| SKEWED[i]);
        let d = SKEWED[6 - FACE_CORNERS[f].iter().sum::<usize>()];
        for xi in samples() {
            let linear = map_surface::<Tri3, 3>(&TET4_FACES[f].map(|i| SKEWED[i]), xi);
            let straight = map_surface::<Tri6, 6>(&TET10_FACES[f].map(|i| quadratic[i]), xi);
            for n in [linear.area_vector, straight.area_vector] {
                assert_close(dot(n, sub(b, a)), 0.0, SKEWED_6V, ROUND_OFF);
                assert_close(dot(n, sub(c, a)), 0.0, SKEWED_6V, ROUND_OFF);
                assert_close(dot(n, sub(d, a)), -SKEWED_6V, SKEWED_6V, ROUND_OFF);
            }
        }
    }
}

/// Fields in the element's space have exact physical gradients: linear on Tet4 and on a curved Tet10
/// (the map is isoparametric), quadratic on a straight Tet10. Skewed edges expose a transposed inverse
/// Jacobian; curved ones a Jacobian taken at another point.
#[test]
fn physical_gradients_are_exact() {
    /// T = 2000 x - 1000 y + 500 z + q (x² - 2 y² + 3 z² + 4 x y - 5 y z + 6 x z), in K with x in m.
    fn check<E: ReferenceElement<3, N>, const N: usize>(nodes: &[[f64; 3]; N], q: f64) {
        let field = |[x, y, z]: [f64; 3]| {
            2e3 * x - 1e3 * y
                + 5e2 * z
                + q * (x * x - 2.0 * y * y + 3.0 * z * z + 4.0 * x * y - 5.0 * y * z + 6.0 * x * z)
        };
        for xi in samples() {
            let map = map_volume::<E, N>(nodes, xi).expect("valid element");
            let [x, y, z] = interpolate(E::values(xi), nodes);
            let exact = [
                2e3 + q * (2.0 * x + 4.0 * y + 6.0 * z),
                -1e3 + q * (-4.0 * y + 4.0 * x - 5.0 * z),
                5e2 + q * (6.0 * z - 5.0 * y + 6.0 * x),
            ];
            let gradient = interpolate(nodes.map(field), &map.gradients);
            for k in 0..3 {
                assert_close(gradient[k], exact[k], 2e3, ROUND_OFF);
            }
        }
    }
    check::<Tet4, 4>(&SKEWED, 0.0);
    check::<Tet10, 10>(&tet10(&SKEWED, &STRAIGHT), 1e4);
    let bulge =
        [[0.2, -0.3, 0.1], [0.1, 0.2, -0.2], [-0.3, 0.1, 0.1], [0.1, -0.1, 0.3], [0.2; 3], [-0.1, 0.3, 0.2]];
    check::<Tet10, 10>(&tet10(&SKEWED, &bulge.map(|d| d.map(|v| v * MM))), 0.0);
}

/// An affine map has the determinant 6V everywhere.
#[test]
fn affine_determinant_is_six_volumes() {
    for xi in samples() {
        let linear = map_volume::<Tet4, 4>(&SKEWED, xi).expect("valid element");
        let straight = map_volume::<Tet10, 10>(&tet10(&SKEWED, &STRAIGHT), xi).expect("valid element");
        assert_close(linear.determinant, SKEWED_6V, SKEWED_6V, ROUND_OFF);
        assert_close(straight.determinant, SKEWED_6V, SKEWED_6V, ROUND_OFF);
    }
}

/// Unit tetrahedron with all six mid-edge nodes displaced: x = ξ + Σ 4 L_a L_b d_ab.
///
/// Integrating det(∂x/∂ξ), a cubic, term by term with ∫ ξ^a η^b ζ^c = a! b! c! / (a+b+c+3)! in rational
/// arithmetic gives V = 12541/45000. The straight element has 1/6, and the terms linear in d alone give
/// 1/6 + Σ d_ab · (∇L_a + ∇L_b) / 6 = 0.2583, so the products of displacements matter too.
///
/// The divergence theorem for the fields x_i e_j then requires ∮ x_i n_j dA = V δ_ij, and for constant
/// fields ∮ n dA = 0. A wrong mid-edge node or orientation of any face breaks it.
#[test]
fn curved_volume_is_exact_and_satisfies_the_divergence_theorem() {
    const VOLUME: f64 = 12541.0 / 45000.0;
    let nodes = tet10(
        &UNIT,
        &[
            [0.05, -0.10, 0.05],
            [0.10, 0.05, -0.05],
            [-0.10, 0.05, 0.05],
            [0.05, -0.05, 0.10],
            [0.05, 0.10, 0.10],
            [-0.05, 0.10, 0.05],
        ],
    );
    let volume = TET_14
        .points
        .iter()
        .map(|p| p.weight * map_volume::<Tet10, 10>(&nodes, p.xi).expect("valid element").determinant)
        .sum();
    assert_close(volume, VOLUME, VOLUME, ROUND_OFF);

    let mut area = [0.0; 3];
    let mut moment = [[0.0; 3]; 3];
    for face in TET10_FACES.map(|face| face.map(|i| nodes[i])) {
        // x_i n_j has degree 2 + 2.
        for p in TRI_7.points {
            let x = interpolate(Tri6::values(p.xi), &face);
            let n = map_surface::<Tri6, 6>(&face, p.xi).area_vector.map(|n| p.weight * n);
            area = from_fn(|j| area[j] + n[j]);
            moment = from_fn(|i| from_fn(|j| moment[i][j] + x[i] * n[j]));
        }
    }
    for i in 0..3 {
        assert_close(area[i], 0.0, 1.0, ROUND_OFF);
        for (j, moment) in moment[i].into_iter().enumerate() {
            assert_close(moment, if i == j { VOLUME } else { 0.0 }, VOLUME, ROUND_OFF);
        }
    }
}

/// Sliding the middle node of edge 0-1 by δ along the edge gives x = ξ + 4 δ L0 L1 e_x, hence
/// det J = 1 + 4 δ (L0 - L1): valid at the centroid, negative at node 1 for δ > 1/4.
#[test]
fn misplaced_mid_edge_node_is_detected_where_the_map_folds() {
    let mut displacements = STRAIGHT;
    displacements[0][0] = 0.3;
    let nodes = tet10(&UNIT, &displacements);
    for (xi, expected) in [(CENTROID, 1.0), (UNIT[0], 2.2), ([0.4, 0.1, 0.2], 0.88)] {
        let map = map_volume::<Tet10, 10>(&nodes, xi).expect("positive determinant");
        assert_close(map.determinant, expected, 1.0, ROUND_OFF);
    }
    assert_close(rejected_determinant::<Tet10, 10>(&nodes, UNIT[1]), -0.2, 1.0, ROUND_OFF);
}

#[test]
fn inverted_flat_and_non_finite_elements_are_rejected() {
    // Swapping two corners changes the sign of the volume and nothing else.
    let mut inverted = SKEWED;
    inverted.swap(1, 2);
    let nodes = tet10(&inverted, &STRAIGHT);
    assert_close(rejected_determinant::<Tet4, 4>(&inverted, CENTROID), -SKEWED_6V, SKEWED_6V, ROUND_OFF);
    assert_close(rejected_determinant::<Tet10, 10>(&nodes, CENTROID), -SKEWED_6V, SKEWED_6V, ROUND_OFF);

    // With z = 0 every product in the determinant is exactly zero.
    let flat = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 2.0, 0.0]];
    assert_eq!(rejected_determinant::<Tet4, 4>(&flat, CENTROID), 0.0);
    assert_eq!(rejected_determinant::<Tet10, 10>(&tet10(&flat, &STRAIGHT), CENTROID), 0.0);

    // In a general orientation round-off gives a flat element a tiny determinant of either sign.
    for i in 0..200 {
        let t = 0.1 * f64::from(i);
        let (u, v) = ([t.sin(), t.cos(), 0.3], [(3.0 * t).cos(), 0.7, (2.0 * t).sin()]);
        let point = |a: f64, b: f64| from_fn(|k| 1.0 + MM * (a * u[k] + b * v[k]));
        let corners = [point(0.0, 0.0), point(1.0, 0.1), point(0.2, 1.0), point(1.3, 1.7)];
        rejected_determinant::<Tet4, 4>(&corners, CENTROID);
    }
    // A layer 1000 times thinner than wide is a sound element, wherever it lies.
    let layer = [[0.0; 3], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.01]];
    let layer = layer.map(|x| x.map(|v| 1.0 + v * MM));
    assert!(map_volume::<Tet4, 4>(&layer, CENTROID).is_ok());

    // `determinant <= 0` is false for NaN, and for the infinity that finite coordinates overflow to.
    let mut nan = SKEWED;
    nan[2][1] = f64::NAN;
    assert!(rejected_determinant::<Tet4, 4>(&nan, CENTROID).is_nan());
    let huge = UNIT.map(|x| x.map(|v| v * 1e120));
    assert!(!rejected_determinant::<Tet4, 4>(&huge, CENTROID).is_finite());
}

/// Nodal loads of a uniform source or pressure, from ∫ L_a = V/4, ∫ L_a² = V/10, ∫ L_a L_b = V/20 on the
/// tetrahedron and A/3, A/6, A/12 on the triangle:
/// ∫ L_a (2 L_a - 1) = -V/20 and 0; ∫ 4 L_a L_b = V/5 and A/3. An equal split has the same total.
#[test]
fn uniform_loads_have_the_known_nodal_values() {
    let nodes = tet10(&SKEWED, &STRAIGHT);
    let volume = SKEWED_6V / 6.0;
    let mut loads = [0.0; 10];
    for p in TET_4.points {
        let map = map_volume::<Tet10, 10>(&nodes, p.xi).expect("valid element");
        let n = Tet10::values(p.xi);
        loads = from_fn(|i| loads[i] + p.weight * map.determinant * n[i]);
    }
    for (i, load) in loads.into_iter().enumerate() {
        assert_close(load, if i < 4 { -volume / 20.0 } else { volume / 5.0 }, volume, ROUND_OFF);
    }

    // Face 0-1-3: |(4, 1, 0) × (-1, 2, 5)| = |(5, -20, 9)| = √506 mm² is twice the area.
    let area = 506.0_f64.sqrt() / 2.0 * MM * MM;
    let face = [0, 1, 3, 4, 8, 7].map(|i| nodes[i]);
    let mut loads = [0.0; 6];
    for p in TRI_3.points {
        let a = map_surface::<Tri6, 6>(&face, p.xi).area_vector;
        let n = Tri6::values(p.xi);
        loads = from_fn(|i| loads[i] + p.weight * dot(a, a).sqrt() * n[i]);
    }
    for (i, load) in loads.into_iter().enumerate() {
        assert_close(load, if i < 3 { 0.0 } else { area / 3.0 }, area, ROUND_OFF);
    }
}

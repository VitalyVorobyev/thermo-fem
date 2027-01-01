//! Steady radiation to the surroundings on one or two elements: temperatures, heat flows and linear responses calculated by
//! hand, and invalid input.

use std::collections::{BTreeMap, BTreeSet};

use thermo_fem::linsolve::{ConjugateGradients, LinearSolver, SolveError, SparseCholesky};
use thermo_fem::material::Conductivity;
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::{
    ConductionModel, HeatBalance, STEFAN_BOLTZMANN, SteadyConduction, SteadyTemperature, ThermalError,
    ThermalLoads, Value,
};

/// Precision of the direct solver with margin, relative to the largest number in the comparison.
const TOLERANCE: f64 = 1e-10;

/// CODATA 2018 in W/(m² K⁴): `2 π⁵ k⁴ / (15 h³ c²)` from the exact constants of the SI.
const SIGMA: f64 = 5.670_374_419e-8;

#[track_caller]
fn assert_close(found: f64, expected: f64, scale: f64, case: &str) {
    assert!((found - expected).abs() <= TOLERANCE * scale, "{case}: {found} instead of {expected}");
}

fn isotropic(value: f64) -> Conductivity {
    Conductivity::isotropic(value).expect("positive")
}

fn named<T>(pairs: impl IntoIterator<Item = (&'static str, T)>) -> BTreeMap<String, T> {
    pairs.into_iter().map(|(name, value)| (name.to_owned(), value)).collect()
}

fn names<const N: usize>(names: [&str; N]) -> BTreeSet<String> {
    names.into_iter().map(str::to_owned).collect()
}

fn solve(
    mesh: &Mesh,
    model: &ConductionModel,
    loads: &ThermalLoads<'_>,
) -> Result<SteadyTemperature, ThermalError> {
    SteadyConduction::new(mesh, model, &SparseCholesky)?.solve(loads)
}

fn model_error(mesh: &Mesh, model: &ConductionModel) -> ThermalError {
    SteadyConduction::new(mesh, model, &SparseCholesky).expect_err("invalid model")
}

/// The constant follows from the defining constants of the SI: Planck, Boltzmann and the speed of light.
#[test]
fn stefan_boltzmann_constant_follows_from_the_si() {
    let (h, k, c) = (6.626_070_15e-34_f64, 1.380_649e-23_f64, 299_792_458.0_f64);
    let exact = 2.0 * std::f64::consts::PI.powi(5) * k.powi(4) / (15.0 * h.powi(3) * c * c);
    // Ten digits are given, so the last one is uncertain by half a unit: 0.5e-9 / 5.67.
    assert!((STEFAN_BOLTZMANN / exact - 1.0).abs() < 1e-10, "{STEFAN_BOLTZMANN} instead of {exact}");
}

/// The reference tetrahedron with a volume of 1/6 m³. `bottom` is its face at z = 0 (nodes 0, 1, 2), `front` at y = 0 (0, 1,
/// 3), each with an area of 1/2 m². `skin` and `coat` both cover all four faces, `(3 + √3) / 2` m².
fn one_element() -> MeshData {
    let surface = |name: &str, nodes: &[[usize; 3]]| (name.to_owned(), Triangles::Tri3(nodes.to_vec()));
    let all = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
    MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        node_tags: vec![10, 20, 30, 40],
        elements: Elements::Tet4(vec![[0, 1, 2, 3]]),
        element_tags: vec![1],
        regions: vec![("body".into(), vec![0])],
        surfaces: vec![
            surface("bottom", &all[..1]),
            surface("front", &all[1..2]),
            surface("skin", &all),
            surface("coat", &all),
        ],
        node_sets: vec![("top".into(), vec![3])],
    }
}

/// Area of `skin` and of `coat` in m².
fn skin_area() -> f64 {
    0.5 * (3.0 + 3.0_f64.sqrt())
}

/// `Σ weight(a, b, c) T_0^a T_1^b T_2^c` over all `a + b + c = degree`.
///
/// On a triangle of area `A`, the linear temperature is `T = Σ T_i L_i`. With the multinomial expansion of its powers and
/// `∫ L_0^a L_1^b L_2^c dA = 2 A a! b! c! / (a + b + c + 2)!`, such sums give the exact integrals
///
/// ```text
/// ∫ T⁴ dA         = A / 15   Σ 1                 (degree 4)
/// ∫ T⁴ L_2 dA     = A / 105  Σ (c + 1)           (degree 4)
/// ∫ T³ L_2 dA     = A / 60   Σ (c + 1)           (degree 3)
/// ∫ T³ L_1 L_2 dA = A / 420  Σ (b + 1) (c + 1)   (degree 3)
/// ∫ T³ L_2² dA    = A / 420  Σ (c + 1) (c + 2)   (degree 3)
/// ∫ T² L_2³ dA    = A / 1260 Σ (c + 1) (c + 2) (c + 3)   (degree 2) .
/// ```
///
/// For `T = 1` they are A, A/3, A/3, A/12, A/6 and A/10, as they must be.
fn sum(degree: i32, t: [f64; 3], weight: impl Fn([f64; 3]) -> f64) -> f64 {
    let mut total = 0.0;
    for a in 0..=degree {
        for b in 0..=degree - a {
            let c = degree - a - b;
            total += weight([a, b, c].map(f64::from)) * t[0].powi(a) * t[1].powi(b) * t[2].powi(c);
        }
    }
    total
}

#[test]
fn integrals_of_powers_on_a_triangle() {
    let one = [1.0; 3];
    for (found, expected) in [
        (sum(4, one, |_| 1.0) / 15.0, 1.0),
        (sum(4, one, |[_, _, c]| c + 1.0) / 105.0, 1.0 / 3.0),
        (sum(3, one, |[_, _, c]| c + 1.0) / 60.0, 1.0 / 3.0),
        (sum(3, one, |[_, b, c]| (b + 1.0) * (c + 1.0)) / 420.0, 1.0 / 12.0),
        (sum(3, one, |[_, _, c]| (c + 1.0) * (c + 2.0)) / 420.0, 1.0 / 6.0),
        (sum(2, one, |[_, _, c]| (c + 1.0) * (c + 2.0) * (c + 3.0)) / 1260.0, 0.1),
    ] {
        assert!((found - expected).abs() < 1e-15, "{found} instead of {expected}");
    }
    // T = x on the triangle (0, 0), (1, 0), (0, 1): ∫ x⁴ dA = 4! / 6! = 1/30, and ∫ x⁴ y dA = 4! / 7! = 1/210.
    assert!((0.5 * sum(4, [0.0, 1.0, 0.0], |_| 1.0) / 15.0 - 1.0 / 30.0).abs() < 1e-16);
    assert!((0.5 * sum(4, [0.0, 1.0, 0.0], |[_, _, c]| c + 1.0) / 105.0 - 1.0 / 210.0).abs() < 1e-16);
}

/// One linear element with k = 12 W/(m K), whose bottom has 500, 700 and 600 K at the nodes 0, 1, 2 and whose front
/// radiates with ε = 0.8 to 400 K. The source is chosen so that node 3 has 900 K.
struct RadiatingElement {
    mesh: Mesh,
    model: ConductionModel,
    source: f64,
}

impl RadiatingElement {
    const EMISSIVITY: f64 = 0.8;
    const SURROUNDINGS: f64 = 400.0;
    /// Temperatures of nodes 0, 1 and 3, which are the corners of the front.
    const FRONT: [f64; 3] = [500.0, 700.0, 900.0];
    const AREA: f64 = 0.5;
    /// `k / 6`: conductance between node 0 and each of the others in W/K.
    const LINK: f64 = 2.0;

    /// The equation of node 3 is
    ///
    /// ```text
    /// k/6 (T_3 - T_0) = ε σ (T_s⁴ A / 3 - ∫ T⁴ L_3 dA) + Q / 24 .
    /// ```
    fn new() -> Self {
        let weighted = Self::AREA / 105.0 * sum(4, Self::FRONT, |[_, _, c]| c + 1.0);
        let radiation = Self::EMISSIVITY * SIGMA * (Self::SURROUNDINGS.powi(4) * Self::AREA / 3.0 - weighted);
        let source = 24.0 * (Self::LINK * (Self::FRONT[2] - Self::FRONT[0]) - radiation);
        let model = ConductionModel {
            conductivities: named([("body", isotropic(12.0))]),
            emissivities: named([("front", Self::EMISSIVITY)]),
            prescribed: names(["bottom"]),
            ..Default::default()
        };
        Self { mesh: Mesh::new(one_element()).expect("valid mesh"), model, source }
    }

    fn bottom([x, y, _]: [f64; 3]) -> f64 {
        500.0 + 200.0 * x + 100.0 * y
    }

    fn loads(&self) -> ThermalLoads<'static> {
        ThermalLoads {
            temperatures: named([("bottom", Value::Function(&Self::bottom))]),
            surroundings: named([("front", Value::Uniform(Self::SURROUNDINGS))]),
            sources: named([("body", Value::Uniform(self.source))]),
            ..Default::default()
        }
    }
}

/// Temperature of a node on a face where it varies from 500 to 900 K, so that every term of `∫ T⁴ N dA`, a polynomial of
/// degree 5, counts. The heat radiated is `ε σ (T_s⁴ A - ∫ T⁴ dA)`, and the bottom takes what is left.
///
/// With one unknown, Newton's method for `f(T) = 0` multiplies the square of each error by `C = f'' / (2 f')`, here with
/// `f' = k/6 + 4 ε σ ∫ T³ L_3² dA` and `f'' = 12 ε σ ∫ T² L_3³ dA`. The corrections `d` follow the same law,
/// `d_{n+1} = C d_n²`, up to terms of the relative size `C d_n` with small factors.
#[test]
fn one_linear_element_by_hand() {
    let element = RadiatingElement::new();
    let found = solve(&element.mesh, &element.model, &element.loads()).expect("valid problem");
    assert_eq!(found.values[..3], [500.0, 700.0, 600.0], "prescribed values are kept as they are");
    assert_close(found.values[3], 900.0, 900.0, "temperature");

    let (e, area) = (RadiatingElement::EMISSIVITY, RadiatingElement::AREA);
    let integral = area / 15.0 * sum(4, RadiatingElement::FRONT, |_| 1.0);
    let radiation = e * SIGMA * (RadiatingElement::SURROUNDINGS.powi(4) * area - integral);
    let source = element.source / 6.0;
    assert_eq!(found.heat.radiation.keys().collect::<Vec<_>>(), ["front"]);
    assert_close(found.heat.radiation["front"], radiation, source, "radiation");
    assert_close(found.heat.sources["body"], source, source, "source");
    assert_close(found.heat.prescribed["bottom"], -source - radiation, source, "bottom");
    assert!(found.heat.net_flow().abs() <= 1e-9 * found.heat.total_inflow(), "{:?}", found.heat);

    let slope = RadiatingElement::LINK
        + 4.0 * e * SIGMA * area * sum(3, RadiatingElement::FRONT, |[_, _, c]| (c + 1.0) * (c + 2.0)) / 420.0;
    let bend = 12.0
        * e
        * SIGMA
        * area
        * sum(2, RadiatingElement::FRONT, |[_, _, c]| (c + 1.0) * (c + 2.0) * (c + 3.0))
        / 1260.0;
    let constant = bend / (2.0 * slope);
    // Corrections below 1e-9 K are close to the rounding of the temperatures, 1e-13 K.
    let pairs: Vec<_> =
        found.corrections.windows(2).filter(|d| constant * d[0] < 0.1 && d[1] > 1e-9).collect();
    assert!(!pairs.is_empty(), "no correction in the quadratic range: {:?}", found.corrections);
    for d in pairs {
        let ratio = d[1] / (d[0] * d[0]) / constant;
        assert!((ratio - 1.0).abs() < 5.0 * constant * d[0] + 1e-3, "{ratio}: {:?}", found.corrections);
    }
}

/// The derivative of the element above. With the changes `b_i` of the prescribed temperatures, `s` of the surroundings and
/// `p` of the source, the change `t` of node 3 follows from the derivative of its equation:
///
/// ```text
/// [k/6 + 4 ε σ ∫ T³ L_3² dA] t = k/6 b_0 - 4 ε σ (b_0 ∫ T³ L_0 L_3 dA + b_1 ∫ T³ L_1 L_3 dA) + 4 ε σ T_s³ s A/3 + p / 24 ,
/// ```
///
/// and the heat radiated changes by `4 ε σ (T_s³ A s - Σ_j t_j ∫ T³ L_j dA)`.
#[test]
fn response_of_one_linear_element_by_hand() {
    let element = RadiatingElement::new();
    let problem = SteadyConduction::new(&element.mesh, &element.model, &SparseCholesky).expect("valid model");
    let loads = element.loads();
    let state = problem.solve(&loads).expect("valid loads");
    let area = RadiatingElement::AREA;
    let t = RadiatingElement::FRONT;
    let h = 4.0 * RadiatingElement::EMISSIVITY * SIGMA;
    let from_surroundings = h * RadiatingElement::SURROUNDINGS.powi(3) * area;
    let [with_0, with_1, with_3] = [
        sum(3, t, |[a, _, c]| (a + 1.0) * (c + 1.0)),
        sum(3, t, |[_, b, c]| (b + 1.0) * (c + 1.0)),
        sum(3, t, |[_, _, c]| (c + 1.0) * (c + 2.0)),
    ]
    .map(|sum| h * area / 420.0 * sum);
    let row =
        [sum(3, t, |[a, _, _]| a + 1.0), sum(3, t, |[_, b, _]| b + 1.0), sum(3, t, |[_, _, c]| c + 1.0)]
            .map(|sum| h * area / 60.0 * sum);

    // Changes of the bottom (as a linear function), the surroundings and the source.
    let changes = [
        ([1.0, 1.0, 1.0], 0.0, 0.0),
        ([0.0, 3.0, 0.0], 0.0, 0.0),
        ([0.0, 0.0, 5.0], 0.0, 0.0),
        ([0.0; 3], 1.0, 0.0),
        ([0.0; 3], 0.0, 1000.0),
        ([0.0; 3], 0.0, 0.0),
        ([-2.0, 4.0, 1.0], -30.0, -500.0),
    ];
    for (b, s, p) in changes {
        let case = format!("change {b:?}, {s}, {p}");
        let bottom = move |[x, y, _]: [f64; 3]| b[0] + (b[1] - b[0]) * x + (b[2] - b[0]) * y;
        let change = ThermalLoads {
            temperatures: named([("bottom", Value::Function(&bottom))]),
            surroundings: named([("front", Value::Uniform(s))]),
            sources: named([("body", Value::Uniform(p))]),
            ..Default::default()
        };
        let link = RadiatingElement::LINK;
        let load = link * b[0] - with_0 * b[0] - with_1 * b[1] + from_surroundings * s / 3.0 + p / 24.0;
        let top = load / (link + with_3);
        let radiation = from_surroundings * s - row[0] * b[0] - row[1] * b[1] - row[2] * top;

        let found = problem.respond(&loads, &state.values, &change).expect("valid change");
        assert_eq!(found.values[..3], b, "{case}: prescribed changes are kept as they are");
        assert_close(found.values[3], top, top.abs(), &case);
        let scale = radiation.abs().max((p / 6.0).abs());
        assert_eq!(found.heat.radiation.keys().collect::<Vec<_>>(), ["front"], "{case}");
        assert_close(found.heat.radiation["front"], radiation, scale, &format!("{case}: radiation"));
        assert_close(found.heat.sources["body"], p / 6.0, scale, &format!("{case}: source"));
        assert_close(
            found.heat.prescribed["bottom"],
            -radiation - p / 6.0,
            scale,
            &format!("{case}: bottom"),
        );
        assert!(found.heat.net_flow().abs() <= 1e-9 * scale, "{case}: {:?}", found.heat);
    }
    // The state is an input, so it is the same before and after.
    assert_eq!(state, problem.solve(&loads).expect("valid loads"));
}

/// A body with uniform exchange over its whole surface has one temperature `T`, whatever its conductivity:
///
/// ```text
/// h (T_a - T) + ε_1 σ (T_1⁴ - T⁴) + ε_2 σ (T_2⁴ - T⁴) + q = 0 .
/// ```
///
/// Each case lists `h, T_a, ε_1, T_1, ε_2, T_2`, and `q` is chosen for T = 400 K. Convection and the first radiation act on
/// `skin`, the second one and the flux on `coat`, which overlaps it. Without surroundings of its own, a term is left out.
#[test]
fn uniform_body_with_radiation_and_convection() {
    const T: f64 = 400.0;
    let mesh = Mesh::new(one_element()).expect("valid mesh");
    let area = skin_area();
    let cases = [
        // In equilibrium with its surroundings.
        (None, Some((0.3, T)), None),
        // Heated or cooled through the flux alone.
        (None, Some((0.3, 500.0)), None),
        (None, Some((1.0, 4.0)), None),
        // Radiation against convection on the same surface.
        (Some((20.0, 330.0)), Some((0.9, 500.0)), None),
        // Two surroundings, one hotter and one colder than the body.
        (None, Some((0.3, 550.0)), Some((0.6, 300.0))),
        (Some((5.0, 700.0)), Some((0.3, 100.0)), Some((0.6, 450.0))),
    ];
    for (film, first, second) in cases {
        let case = format!("{film:?}, {first:?}, {second:?}");
        let radiated = |(e, surroundings): (f64, f64)| e * SIGMA * area * (surroundings.powi(4) - T.powi(4));
        let convection = film.map(|(h, ambient)| h * area * (ambient - T));
        let radiation = [first, second].map(|r| r.map(radiated));
        let flux = -convection.into_iter().chain(radiation.into_iter().flatten()).sum::<f64>();
        for k in [0.01, 400.0] {
            let model = ConductionModel {
                conductivities: named([("body", isotropic(k))]),
                film_coefficients: named(film.map(|(h, _)| ("skin", h))),
                emissivities: named(
                    [("skin", first), ("coat", second)].into_iter().filter_map(|(n, r)| Some((n, r?.0))),
                ),
                ..Default::default()
            };
            let loads = ThermalLoads {
                ambient: named(film.map(|(_, ambient)| ("skin", Value::Uniform(ambient)))),
                surroundings: named(
                    [("skin", first), ("coat", second)]
                        .into_iter()
                        .filter_map(|(n, r)| Some((n, Value::Uniform(r?.1)))),
                ),
                fluxes: named([("coat", Value::Uniform(flux / area))]),
                ..Default::default()
            };
            let found = solve(&mesh, &model, &loads).expect("valid problem");
            for value in &found.values {
                assert_close(*value, T, T, &case);
            }
            // One unit of rounding in T changes the heat by about 4e-16 of what a black body emits.
            let scale = SIGMA * T.powi(4) * area;
            for (name, expected) in [("skin", radiation[0]), ("coat", radiation[1])] {
                assert_eq!(found.heat.radiation.contains_key(name), expected.is_some(), "{case}");
                if let Some(expected) = expected {
                    assert_close(found.heat.radiation[name], expected, scale, &format!("{case}: {name}"));
                }
            }
            if let Some(expected) = convection {
                assert_close(found.heat.convection["skin"], expected, scale, &format!("{case}: convection"));
            }
            assert_close(found.heat.net_flow(), 0.0, scale, &format!("{case}: balance"));
            assert!(!found.corrections.is_empty(), "{case}: Newton's method was used");
        }
    }
}

/// Without radiation the problem is linear, and nothing is iterated.
#[test]
fn problems_without_radiation_need_no_corrections() {
    let mesh = Mesh::new(one_element()).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(12.0))]),
        film_coefficients: named([("front", 24.0)]),
        ..Default::default()
    };
    let loads = ThermalLoads { ambient: named([("front", Value::Uniform(350.0))]), ..Default::default() };
    let found = solve(&mesh, &model, &loads).expect("valid problem");
    assert!(found.corrections.is_empty(), "{:?}", found.corrections);
    assert!(found.heat.radiation.is_empty(), "{:?}", found.heat);
}

/// Points and weights of the rule with 6 x 6 points on the triangle (0, 0), (1, 0), (0, 1), from the Gauss-Legendre rule by the map
/// `(u, v (1 - u))`. It is exact for polynomials of degree 10, which is that of `T⁴ N` on a quadratic element.
fn fine_rule() -> Vec<([f64; 2], f64)> {
    const LINE: [(f64, f64); 3] = [
        (0.238_619_186_083_196_9, 0.467_913_934_572_691),
        (0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
        (0.932_469_514_203_152, 0.171_324_492_379_170_35),
    ];
    let line: Vec<_> =
        LINE.into_iter().flat_map(|(x, w)| [(0.5 - 0.5 * x, 0.5 * w), (0.5 + 0.5 * x, 0.5 * w)]).collect();
    let mut rule = Vec::new();
    for &(u, a) in &line {
        for &(v, b) in &line {
            rule.push(([u, v * (1.0 - u)], a * b * (1.0 - u)));
        }
    }
    rule
}

/// Heat radiated by a face of a quadratic element whose nodes all have prescribed temperatures, so that nothing remains to
/// be solved.
///
/// `∫ T⁴ dA` is a polynomial of degree 8 for a quadratic temperature. The usual rules for these elements are not
/// exact for it. With `T = T_m (1 + d)`, a rule of degree 5 integrates `1 + 4 d` and the largest part of `6 d²` (degree 4) exactly, and
/// only `4 d³ + d⁴`, of degree 6 and 8, with an error. For the field below, `d` is between -0.085 and 0.044, so `4 d³` is up to
/// 2.5e-3. The error of the integral is 8.3e-6 of it with 7 points of degree 5, and 1.0e-3 with 3 points of degree 2.
#[test]
fn radiation_of_a_quadratic_element() {
    const LIMIT: f64 = 2e-5;
    let mut data = one_element();
    let edges = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];
    for (i, [a, b]) in edges.into_iter().enumerate() {
        data.nodes.push(std::array::from_fn(|d| 0.5 * (data.nodes[a][d] + data.nodes[b][d])));
        data.node_tags.push(50 + 10 * i as u64);
    }
    data.elements = Elements::Tet10(vec![std::array::from_fn(|i| i)]);
    let middle =
        |a: usize, b: usize| 4 + edges.iter().position(|e| *e == [a.min(b), a.max(b)]).expect("edge");
    for (_, triangles) in &mut data.surfaces {
        let Triangles::Tri3(all) = triangles else { unreachable!("linear surfaces") };
        *triangles = Triangles::Tri6(
            all.iter().map(|&[a, b, c]| [a, b, c, middle(a, b), middle(b, c), middle(a, c)]).collect(),
        );
    }
    let mesh = Mesh::new(data).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(12.0))]),
        emissivities: named([("front", 0.7)]),
        prescribed: names(["skin"]),
        ..Default::default()
    };
    // On the front, y = 0.
    let field = |[x, y, z]: [f64; 3]| 450.0 + 60.0 * x - 60.0 * y + 30.0 * z - 80.0 * x * x + 50.0 * x * z;
    let loads = ThermalLoads {
        temperatures: named([("skin", Value::Function(&field))]),
        surroundings: named([("front", Value::Uniform(350.0))]),
        ..Default::default()
    };
    let found = solve(&mesh, &model, &loads).expect("valid problem");
    for (value, &x) in found.values.iter().zip(mesh.nodes()) {
        assert_eq!(*value, field(x));
    }
    let emitted: f64 = fine_rule().into_iter().map(|([x, z], w)| w * field([x, 0.0, z]).powi(4)).sum();
    let expected = 0.7 * SIGMA * (0.5 * 350.0_f64.powi(4) - emitted);
    let error = (found.heat.radiation["front"] - expected).abs() / (0.7 * SIGMA * emitted);
    assert!(error <= LIMIT, "{error:e}: {} instead of {expected}", found.heat.radiation["front"]);
    let inflow = found.heat.total_inflow();
    assert!(found.heat.net_flow().abs() <= 1e-9 * inflow, "{:?}", found.heat);
}

#[test]
fn balance_includes_radiation() {
    let mut heat = HeatBalance::default();
    heat.prescribed = named([("a", -7.0)]);
    heat.radiation = named([("a", -4.0), ("b", 2.0)]);
    heat.sources = named([("body", 8.0)]);
    assert_eq!((heat.net_flow(), heat.total_inflow()), (-1.0, 10.0));
}

/// Elements 101 and 102 share the face `joint` with the node tags 20, 30, 40. `front` and `back` are faces of the first
/// and the second one, `mixed` consists of the joint and an outer face.
fn two_elements() -> MeshData {
    let surface = |name: &str, nodes| (name.to_owned(), Triangles::Tri3(nodes));
    MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0; 3]],
        node_tags: vec![10, 20, 30, 40, 50],
        elements: Elements::Tet4(vec![[0, 1, 2, 3], [1, 2, 3, 4]]),
        element_tags: vec![101, 102],
        regions: vec![("lower".into(), vec![0]), ("upper".into(), vec![1])],
        surfaces: vec![
            surface("bottom", vec![[0, 1, 2]]),
            surface("front", vec![[0, 1, 3]]),
            surface("back", vec![[1, 2, 4]]),
            surface("joint", vec![[1, 2, 3]]),
            surface("mixed", vec![[1, 2, 3], [0, 1, 2]]),
        ],
        node_sets: vec![("tip".into(), vec![4])],
    }
}

/// Model and loads that are valid for [`two_elements`] and use every kind of load.
fn valid_model() -> ConductionModel {
    ConductionModel {
        conductivities: named([("lower", isotropic(2.0)), ("upper", isotropic(8.0))]),
        film_coefficients: named([("front", 5.0)]),
        emissivities: named([("front", 0.5), ("back", 0.9)]),
        prescribed: names(["bottom"]),
        ..Default::default()
    }
}

fn valid_loads() -> ThermalLoads<'static> {
    ThermalLoads {
        temperatures: named([("bottom", Value::Uniform(300.0))]),
        ambient: named([("front", Value::Uniform(290.0))]),
        surroundings: named([("front", Value::Uniform(500.0)), ("back", Value::Uniform(80.0))]),
        fluxes: named([("joint", Value::Uniform(10.0))]),
        sources: named([("upper", Value::Uniform(20.0))]),
    }
}

#[test]
fn emissivities_are_checked() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let with = |name: &str, value: f64| {
        let mut model = valid_model();
        model.emissivities.insert(name.into(), value);
        model
    };
    for bad in [0.0, -0.5, 1.0 + 1e-12, 90.0, f64::NAN, f64::INFINITY] {
        match model_error(&mesh, &with("front", bad)) {
            ThermalError::Emissivity { name, value } => {
                assert_eq!((name.as_str(), value.to_bits()), ("front", bad.to_bits()));
            }
            other => panic!("{bad}: {other}"),
        }
    }
    for good in [1e-3, 1.0] {
        assert!(SteadyConduction::new(&mesh, &with("front", good), &SparseCholesky).is_ok(), "{good}");
    }
    // Node sets and regions are no surfaces.
    for unknown in ["nowhere", "tip", "lower"] {
        match model_error(&mesh, &with(unknown, 0.5)) {
            ThermalError::UnknownName { name, .. } => assert_eq!(name, unknown),
            other => panic!("{unknown}: {other}"),
        }
    }
}

/// One internal face is enough. Splitting the mesh there makes two surfaces that see each other, not the surroundings.
#[test]
fn internal_surfaces_cannot_radiate() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let split = mesh.split(&["joint"]).expect("internal surface");
    for (mesh, conductances) in [(&mesh, None), (&split, Some(("joint", 100.0)))] {
        for name in ["joint", "mixed"] {
            let mut model = valid_model();
            model.conductances = named(conductances);
            model.emissivities.insert(name.into(), 0.5);
            assert_eq!(model_error(mesh, &model), ThermalError::InternalRadiation(name.into()));
        }
    }
}

/// Loads of a case and changes of it follow the same rules for names.
#[test]
fn surroundings_belong_to_radiating_surfaces() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let problem = SteadyConduction::new(&mesh, &valid_model(), &SparseCholesky).expect("valid model");
    let state = problem.solve(&valid_loads()).expect("valid loads");
    let (missing, extra) = ("missing in the load case", "not part of the model");
    let value = Value::Uniform(300.0);
    let mut without = valid_loads();
    without.surroundings.remove("back");
    let mut more = valid_loads();
    more.surroundings.insert("bottom".into(), value);
    let mut elsewhere = valid_loads();
    elsewhere.surroundings.insert("nowhere".into(), value);
    for (loads, expected) in
        [(without, ("back", missing)), (more, ("bottom", extra)), (elsewhere, ("nowhere", extra))]
    {
        let results =
            [problem.solve(&loads).err(), problem.respond(&valid_loads(), &state.values, &loads).err()];
        for result in results {
            match result {
                Some(ThermalError::Mismatch { name, problem, .. }) => {
                    assert_eq!((name.as_str(), problem), expected);
                }
                other => panic!("{expected:?}: {other:?}"),
            }
        }
    }
    // The other quantities of a change are checked as well.
    let mut change = valid_loads();
    change.ambient.clear();
    let result = problem.respond(&valid_loads(), &state.values, &change);
    assert!(matches!(&result, Err(ThermalError::Mismatch { name, .. }) if name == "front"), "{result:?}");
    let mut change = valid_loads();
    change.sources.insert("nowhere".into(), value);
    let result = problem.respond(&valid_loads(), &state.values, &change);
    assert!(
        matches!(&result, Err(ThermalError::UnknownName { name, .. }) if name == "nowhere"),
        "{result:?}"
    );
    // The state can come from elsewhere.
    let change = valid_loads();
    let result = problem.respond(&valid_loads(), &state.values[1..], &change);
    assert!(matches!(&result, Err(ThermalError::StateSize { expected: 5, found: 4 })), "{result:?}");
    let result = problem.respond(&valid_loads(), &[f64::NAN; 5], &change);
    assert!(matches!(&result, Err(ThermalError::Solve(SolveError::NotFinite(_)))), "{result:?}");
}

/// The surroundings have an absolute temperature. Its change can be zero or negative, but has to be a number.
#[test]
fn surroundings_have_a_positive_temperature() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let problem = SteadyConduction::new(&mesh, &valid_model(), &SparseCholesky).expect("valid model");
    let state = problem.solve(&valid_loads()).expect("valid loads");
    for bad in [f64::NAN, f64::INFINITY, 0.0, -20.0] {
        // Wrong only in a part of the surface, which contains quadrature points.
        let partly = move |x: [f64; 3]| if x[2] > 0.3 { bad } else { 300.0 };
        for value in [Value::Uniform(bad), Value::Function(&partly)] {
            let mut loads = valid_loads();
            loads.surroundings.insert("front".into(), value);
            let mut results = vec![problem.solve(&loads).err()];
            let response = problem.respond(&valid_loads(), &state.values, &loads);
            if bad.is_finite() {
                assert!(response.is_ok(), "a change by {bad} K: {response:?}");
            } else {
                results.push(response.err());
            }
            for result in results {
                match result {
                    Some(ThermalError::InvalidValue { name, value: reported, at, .. }) => {
                        assert_eq!((name.as_str(), reported.to_bits()), ("front", bad.to_bits()));
                        if let Value::Function(f) = value {
                            assert_eq!(f(at).to_bits(), bad.to_bits(), "not the value at {at:?}");
                        }
                    }
                    other => panic!("{bad}: {other:?}"),
                }
            }
        }
    }
    // A case with errors leaves the problem usable.
    let again = problem.solve(&valid_loads()).expect("valid loads");
    for (a, b) in again.values.iter().zip(&state.values) {
        assert_close(*a, *b, 300.0, "repeated");
    }
}

/// The fourth power of these surroundings is not a number that a computer can hold, or the solution is out of reach.
/// That must be an error, not a temperature.
#[test]
fn hopeless_surroundings_are_an_error() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let problem = SteadyConduction::new(&mesh, &valid_model(), &SparseCholesky).expect("valid model");
    let mut loads = valid_loads();
    loads.surroundings.insert("back".into(), Value::Uniform(1e100));
    match problem.solve(&loads) {
        Err(
            ThermalError::InvalidValue { .. } | ThermalError::NoConvergence { .. } | ThermalError::Solve(_),
        ) => {}
        other => panic!("{other:?}"),
    }
}

#[test]
fn steady_surroundings_do_not_depend_on_time() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let problem = SteadyConduction::new(&mesh, &valid_model(), &SparseCholesky).expect("valid model");
    let state = problem.solve(&valid_loads()).expect("valid loads");
    let history = |_: [f64; 3], time: f64| 300.0 + time;
    for value in [Value::Table(&[(0.0, 300.0), (1.0, 310.0)]), Value::History(&history)] {
        let mut loads = valid_loads();
        loads.surroundings.insert("back".into(), value);
        for result in
            [problem.solve(&loads).err(), problem.respond(&valid_loads(), &state.values, &loads).err()]
        {
            match result {
                Some(ThermalError::TimeDependent { name, .. }) => assert_eq!(name, "back"),
                other => panic!("{value:?}: {other:?}"),
            }
        }
    }
}

/// Changes of prescribed temperatures follow the rule for temperatures: names that share a node need the same value there.
#[test]
fn changes_at_shared_nodes_need_to_be_equal() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let mut model = valid_model();
    model.prescribed.insert("back".into());
    let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let mut loads = valid_loads();
    loads.temperatures.insert("back".into(), Value::Uniform(300.0));
    let state = problem.solve(&loads).expect("valid loads");
    let change = |bottom: f64, back: f64| {
        let mut change = valid_loads();
        change.temperatures = named([("bottom", Value::Uniform(bottom)), ("back", Value::Uniform(back))]);
        problem.respond(&loads, &state.values, &change)
    };
    for equal in [0.0, 1.0, -1.0] {
        assert!(change(equal, equal).is_ok(), "{equal}");
    }
    for (bottom, back) in [(1.0, 0.0), (0.0, 1.0), (-1.0, 1.0)] {
        let result = change(bottom, back);
        // The nodes with the tags 20 and 30 belong to both.
        assert!(
            matches!(&result, Err(ThermalError::ConflictingTemperatures { node: 20 | 30, .. })),
            "{bottom}, {back}: {result:?}"
        );
    }
}

/// A function that passes through zero does so only up to rounding. Relative to a change of zero, every difference would be a conflict.
#[test]
fn changes_at_shared_nodes_may_differ_by_rounding() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let mut model = valid_model();
    model.prescribed.insert("back".into());
    let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let mut loads = valid_loads();
    loads.temperatures.insert("back".into(), Value::Uniform(300.0));
    let state = problem.solve(&loads).expect("valid loads");
    // The shared nodes are at (1, 0, 0) and (0, 1, 0), the third one of `back` at (1, 1, 1).
    let wave = |x: [f64; 3]| (std::f64::consts::PI * (x[0] + x[1] + 0.5 * x[2])).sin();
    assert!(wave([1.0, 0.0, 0.0]) != 0.0);
    let mut change = valid_loads();
    change.temperatures = named([("bottom", Value::Uniform(0.0)), ("back", Value::Function(&wave))]);
    let response = problem.respond(&loads, &state.values, &change).expect("equal up to rounding");
    assert_close(response.values[4], 1.0, 1.0, "at the third node");
}

/// With all temperatures given, no equation is left that could fail, but the radiated heat has no finite value.
#[test]
fn infinite_heat_flows_are_an_error() {
    let mesh = Mesh::new(one_element()).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("body", isotropic(10.0))]),
        emissivities: named([("skin", 1.0)]),
        prescribed: names(["coat"]),
        ..Default::default()
    };
    for (body, surroundings) in [(1e90, 2e90), (1e160, 1e160)] {
        let loads = ThermalLoads {
            temperatures: named([("coat", Value::Uniform(body))]),
            surroundings: named([("skin", Value::Uniform(surroundings))]),
            ..Default::default()
        };
        let result = solve(&mesh, &model, &loads);
        assert!(matches!(result, Err(ThermalError::Solve(_))), "{result:?}");
    }
}

/// Black surroundings at 300 K supply at most σ 300⁴ = 459 W/m². If more is removed, there is no steady state, although the equations continued
/// to negative temperatures have a solution at -164 K. The same holds for convection: 300 K - 500 / 1 is no temperature.
#[test]
fn temperatures_below_absolute_zero_are_an_error() {
    let mesh = Mesh::new(one_element()).expect("valid mesh");
    let radiating = ConductionModel {
        conductivities: named([("body", isotropic(10.0))]),
        emissivities: named([("skin", 1.0)]),
        ..Default::default()
    };
    let cooled = ConductionModel {
        conductivities: named([("body", isotropic(10.0))]),
        film_coefficients: named([("skin", 1.0)]),
        ..Default::default()
    };
    let surrounded = |flux| ThermalLoads {
        surroundings: named([("skin", Value::Uniform(300.0))]),
        fluxes: named([("skin", Value::Uniform(flux))]),
        ..Default::default()
    };
    let in_air = |flux| ThermalLoads {
        ambient: named([("skin", Value::Uniform(300.0))]),
        fluxes: named([("skin", Value::Uniform(flux))]),
        ..Default::default()
    };
    for (model, possible, impossible) in
        [(&radiating, surrounded(-450.0), surrounded(-500.0)), (&cooled, in_air(-290.0), in_air(-500.0))]
    {
        assert!(solve(&mesh, model, &possible).is_ok_and(|found| found.values.iter().all(|&t| t > 0.0)));
        match solve(&mesh, model, &impossible) {
            Err(ThermalError::BelowAbsoluteZero { temperature, .. }) => assert!(temperature < -100.0),
            other => panic!("{other:?}"),
        }
    }
}

/// Radiation determines the temperature of a part as convection does, however weak it is. It holds only the part whose
/// faces radiate: the second element touches the first one at a node, along an edge, or not at all.
#[test]
fn radiation_holds_the_part_that_radiates() {
    for (extra, second) in [
        (vec![[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0], [5.0, 0.0, 1.0]], [4, 5, 6, 7]),
        (vec![[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], [0, 4, 5, 6]),
        (vec![[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], [0, 4, 5, 3]),
    ] {
        let mut data = one_element();
        data.nodes.extend(extra);
        data.node_tags = (1..=data.nodes.len() as u64).collect();
        data.elements = Elements::Tet4(vec![[0, 1, 2, 3], second]);
        data.element_tags = vec![1, 2];
        data.regions = vec![("held".into(), vec![0]), ("loose".into(), vec![1])];
        let far = [second[1], second[2], second[3]];
        data.surfaces = vec![
            ("base".into(), Triangles::Tri3(vec![[1, 2, 3]])),
            ("far".into(), Triangles::Tri3(vec![far])),
        ];
        let mesh = Mesh::new(data).expect("valid mesh");
        let model = |emissivities| ConductionModel {
            conductivities: named([("held", isotropic(2.0)), ("loose", isotropic(8.0))]),
            emissivities,
            ..Default::default()
        };
        assert_eq!(
            model_error(&mesh, &model(named([("base", 1.0)]))),
            ThermalError::Floating("loose".into()),
            "{second:?}"
        );
        // Each part takes the temperature of its own surroundings.
        let loads = ThermalLoads {
            surroundings: named([("base", Value::Uniform(350.0)), ("far", Value::Uniform(250.0))]),
            ..Default::default()
        };
        let found = solve(&mesh, &model(named([("base", 1.0), ("far", 0.01)])), &loads);
        if second[0] == 4 {
            let found = found.expect("both parts are held");
            for (node, value) in found.values.iter().enumerate() {
                let expected = if node < 4 { 350.0 } else { 250.0 };
                // `k / ℓ` is 8 W/(m² K) and `4 ε σ T³` = 0.035, so rounding is multiplied by about 200.
                assert_close(*value, expected, 350.0, &format!("node {node}"));
            }
        } else {
            assert!(found.is_ok(), "{second:?}: {found:?}");
        }
    }
}

/// Every case is solved on its own: what was solved before, or a failure, leaves no trace beyond rounding.
#[test]
fn load_cases_do_not_influence_each_other() {
    let mesh = Mesh::new(two_elements()).expect("valid mesh");
    let model = valid_model();
    let mut hot = valid_loads();
    hot.surroundings.insert("back".into(), Value::Uniform(2500.0));
    hot.sources.insert("upper".into(), Value::Uniform(1e5));
    let mut cold = valid_loads();
    cold.temperatures.insert("bottom".into(), Value::Uniform(20.0));
    cold.ambient.insert("front".into(), Value::Uniform(20.0));
    cold.surroundings = named([("front", Value::Uniform(4.0)), ("back", Value::Uniform(4.0))]);
    cold.sources.insert("upper".into(), Value::Uniform(0.0));
    cold.fluxes.insert("joint".into(), Value::Uniform(0.0));
    let cases = [valid_loads(), hot, cold];
    let alone = cases.each_ref().map(|loads| solve(&mesh, &model, loads).expect("valid loads"));
    // The three cases differ clearly.
    assert!(alone[1].values[4] > alone[0].values[4] + 500.0, "{:?}", alone[1].values);
    assert!(alone[2].values[4] < alone[0].values[4] - 100.0, "{:?}", alone[2].values);

    let problem = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
    for (step, case) in [0, 1, 0, 2, 1, 1, 2, 0].into_iter().enumerate() {
        let found = problem.solve(&cases[case]).expect("valid loads");
        let expected = &alone[case];
        for (a, b) in found.values.iter().zip(&expected.values) {
            assert!((a - b).abs() <= 1e-12 * b, "step {step}, case {case}: {a} instead of {b}");
        }
        assert_eq!(found.corrections.len(), expected.corrections.len(), "step {step}, case {case}");
        // The response to a case belongs to its own state, whatever was solved last.
        let change = valid_loads();
        let other = problem.solve(&cases[(case + 1) % 3]).expect("valid loads");
        let [here, elsewhere] = [(&cases[case], &found), (&cases[(case + 1) % 3], &other)]
            .map(|(loads, state)| problem.respond(loads, &state.values, &change).expect("valid change"));
        let fresh = SteadyConduction::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let expected = fresh.respond(&cases[case], &expected.values, &change).expect("valid change");
        for (a, b) in here.values.iter().zip(&expected.values) {
            assert!((a - b).abs() <= 1e-10 * 300.0, "step {step}, case {case}: {a} instead of {b}");
        }
        assert!((here.values[4] - elsewhere.values[4]).abs() > 1.0, "the states have different responses");
    }
}

/// A weakly emitting heated body beside a large cold one, without contact. Together they would emit the heat at 40 K, where the radiation of the heated one hardly holds its temperature compared with its conductance, so that the matrix
/// cannot be told from a singular one. The iteration must start again from a higher temperature. A direct solver reports such a matrix when it factorizes, an iterative one when it solves.
///
/// The heated body is nearly uniform and emits all its heat: `ε σ A (T⁴ - T_s⁴) = q V`. The other one keeps the temperature of the surroundings.
#[test]
fn both_solvers_start_again_from_a_higher_temperature() {
    const EMISSIVITY: f64 = 1e-4;
    const SOURCE: f64 = 0.3;
    const CONDUCTIVITY: f64 = 1e6;
    let mut data = one_element();
    let second: Vec<_> = data.nodes.iter().map(|x| [x[0] + 5.0, x[1], x[2]]).collect();
    data.nodes.extend(second);
    data.node_tags.extend([50, 60, 70, 80]);
    data.elements = Elements::Tet4(vec![[0, 1, 2, 3], [4, 5, 6, 7]]);
    data.element_tags = vec![1, 2];
    data.regions = vec![("heated".into(), vec![0]), ("cold".into(), vec![1])];
    let all = [[4, 5, 6], [4, 5, 7], [4, 6, 7], [5, 6, 7]];
    data.surfaces.push(("panel".into(), Triangles::Tri3(all.to_vec())));
    let mesh = Mesh::new(data).expect("valid mesh");
    let model = ConductionModel {
        conductivities: named([("heated", isotropic(CONDUCTIVITY)), ("cold", isotropic(CONDUCTIVITY))]),
        emissivities: named([("skin", EMISSIVITY), ("panel", 1.0)]),
        ..Default::default()
    };
    let loads = ThermalLoads {
        surroundings: named([("skin", Value::Uniform(4.0)), ("panel", Value::Uniform(4.0))]),
        sources: named([("heated", Value::Uniform(SOURCE))]),
        ..Default::default()
    };
    let hot = (4_f64.powi(4) + SOURCE / 6.0 / (EMISSIVITY * SIGMA * skin_area())).sqrt().sqrt();
    let solvers: [&dyn LinearSolver; 2] = [&SparseCholesky, &ConjugateGradients::default()];
    for solver in solvers {
        let problem = SteadyConduction::new(&mesh, &model, solver).expect("valid model");
        let found = problem.solve(&loads).expect("solvable").values;
        // Rounding of temperatures up to `hot` changes the heat flows by about `K ε hot`, which the film `4 ε σ T³` turns into a change of temperature. Differences within a body are below 1e-6 K.
        for (values, expected, emissivity) in [(&found[..4], hot, EMISSIVITY), (&found[4..], 4.0, 1.0)] {
            let film = 4.0 * emissivity * SIGMA * expected.powi(3);
            let allowed = 1e-6 + 16.0 * f64::EPSILON * CONDUCTIVITY * hot / film;
            assert!(allowed < 0.1, "{allowed} K");
            assert!(
                values.iter().all(|t| (t - expected).abs() <= allowed),
                "{values:?} instead of {expected} K"
            );
        }
    }
}

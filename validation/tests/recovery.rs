//! Stress at the nodes of solved problems against exact solutions (book chapter "Thermo-elasticity", section "Stress recovery").
//!
//! "Raw" is the stress at the points of the elements, continued linearly within each element.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use thermo_fem::elastic::{ElasticLoads, ElasticModel, Elastostatics, Formulation, Support, VectorValue};
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::Expansion;
use thermo_fem::mesh::{Mesh, MeshData};
use thermo_fem::recover::{RegionStress, nodal_stress};
use validation::elasticity::{
    IDENTITY, Material, SIZE, SOLVER_PRECISION, Tensor, Vector, along, apply, corner_values, difference, dot,
    length, named, scaled, sum, symmetric, tensor, voigt,
};
use validation::exact::{
    CURVATURE, CYLINDER_EXPANSION, CYLINDER_RADII, CYLINDER_YOUNG,
    Condition::{Fixed, Pressure, Traction},
    Exact, Flow, Ring, STRESS_FREE, assert_solution, cylinder, cylinder_scale, orders, patch_gradient,
    ring_at, short, solve_block, solve_rings, stress_errors_with_nodes, stress_l2_error, under_pressure,
};
use validation::meshes::{Degree, add_faces, block, distorted_grid, hollow_cylinder};

use Formulation::{NearlyIncompressible, Standard};

type Stresses = Vec<[[f64; 6]; 4]>;

/// Young's modulus in Pa, where its value does not matter.
const YOUNG: f64 = 1e9;

fn recovered(mesh: &Mesh, stresses: &Stresses) -> Vec<RegionStress> {
    nodal_stress(mesh, stresses).expect("finite stress of this mesh")
}

/// Checks the relative errors `[raw, at the nodes]` on meshes with `cells` per direction, where the raw stress has the given order p.
///
/// The fit contains all polynomials of degree p, so that it adds an error of order `p + 1`. The errors of the raw stress itself change their sign within each element, and
/// mostly cancel in the fit if the elements lie around a node in the same way on all sides. At the boundary they do not, but the elements there fill only a volume of the order h, which adds
/// `h^(p + 1/2)` to the norm. So the order should be near `p + 1/2` as long as what does not cancel inside is small. That part has the order p and prevails in the end, because nothing
/// makes the errors cancel completely in general meshes. A higher order than p is thus a property of practical meshes, not of the limit.
///
/// Orders of the raw stress are accurate to 0.15 (`docs/VERIFICATION.md`). An order above `p + 0.15` therefore shows that the values at the nodes converge faster.
#[track_caller]
fn assert_faster(case: &str, errors: &[[f64; 2]], cells: &[usize], order: f64) {
    let [raw, nodal] = [0, 1].map(|i| errors.iter().map(|e| e[i]).collect::<Vec<_>>());
    let [raw_orders, nodal_orders] = [&raw, &nodal].map(|errors| orders(errors, cells));
    println!("{case}: raw {}, {raw_orders:.3?}; nodes {}, {nodal_orders:.3?}", short(&raw), short(&nodal));
    let last = cells.len() - 1;
    assert!(nodal[last] < raw[last], "{case}: error {:e} at the nodes, {:e} before", nodal[last], raw[last]);
    let [raw_order, nodal_order] = [raw_orders[last - 1], nodal_orders[last - 1]];
    assert!(nodal_order > order + 0.15, "{case}: order {nodal_order} instead of more than {order}");
    assert!(nodal_order > raw_order, "{case}: order {nodal_order}, before {raw_order}");
}

// Smooth solutions.

/// Solves for a [`Flow`] in a distorted block. Three faces are fixed, one has a pressure with a tangential traction, and two a traction.
fn flow_errors(
    degree: Degree,
    size: Vector,
    cells: [usize; 3],
    poisson: f64,
    formulation: Formulation,
) -> [f64; 2] {
    let flow = Flow(Material::isotropic(YOUNG, poisson));
    let mesh = Mesh::new(block(degree, size, cells, 0.15)).expect("valid mesh");
    let (stress, body_force) = (|x: Vector| flow.stress(x), |x: Vector| flow.body_force(x));
    let exact = Exact {
        displacement: &|x| flow.displacement(x),
        stress: &stress,
        body_force: VectorValue::Function(&body_force),
    };
    let conditions = [Fixed, Traction, Fixed, Pressure, Traction, Fixed];
    let (_, stresses) = solve_block(&mesh, &[("body", formulation)], &flow.0, &conditions, &[], &exact);
    let errors = stress_errors_with_nodes(&mesh, &stresses, &recovered(&mesh, &stresses), &|_, x| stress(x));
    // Both rules are accurate enough, and agree on the raw stress.
    assert!((errors[0] / stress_l2_error(&mesh, &stresses, &stress) - 1.0).abs() < 1e-2);
    errors
}

fn assert_smooth_stress_improves(cells: &[usize], linear_cells: &[usize]) {
    for (degree, formulation, poisson, cells, order) in [
        (Degree::Quadratic, Standard, 0.3, cells, 2.0),
        (Degree::Quadratic, NearlyIncompressible, 0.3, cells, 2.0),
        (Degree::Quadratic, NearlyIncompressible, 0.4999, cells, 2.0),
        (Degree::Linear, Standard, 0.3, linear_cells, 1.0),
    ] {
        let errors: Vec<_> =
            cells.iter().map(|&n| flow_errors(degree, SIZE, [n; 3], poisson, formulation)).collect();
        assert_faster(&format!("{degree:?}, {formulation:?}, ν = {poisson}"), &errors, cells, order);
    }
}

#[test]
fn stress_at_nodes_converges_faster_than_in_elements() {
    assert_smooth_stress_improves(&[3, 6], &[6, 12]);
}

#[test]
#[ignore = "slow: up to 6000 quadratic and 48 000 linear elements"]
fn stress_at_nodes_still_converges_faster_on_finer_meshes() {
    assert_smooth_stress_improves(&[5, 10], &[10, 20]);
}

/// A plate 100 times wider than thick with one layer of cells. All of its nodes lie on the boundary.
/// Mean over the elements around each node of their stress, continued linearly to the node. The usual alternative.
fn averaged(mesh: &Mesh, stresses: &Stresses) -> Vec<RegionStress> {
    const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];
    assert_eq!(mesh.regions().len(), 1);
    let mut sums = vec![([0.0; 6], 0.0); mesh.nodes().len()];
    for (e, stress) in stresses.iter().enumerate() {
        let mut values = corner_values(stress).to_vec();
        for [a, b] in EDGES {
            values.push(std::array::from_fn(|c| 0.5 * (values[a][c] + values[b][c])));
        }
        for (&node, value) in mesh.elements().nodes(e).iter().zip(values) {
            sums[node].0.iter_mut().zip(value).for_each(|(sum, v)| *sum += v);
            sums[node].1 += 1.0;
        }
    }
    let values = sums.into_iter().map(|(sum, count)| sum.map(|s: f64| s / count)).collect();
    vec![RegionStress { nodes: (0..mesh.nodes().len()).collect(), values }]
}

/// The table in the book. These are results of the library, not expected values from elsewhere: the test keeps the book true, and shows changes of the accuracy.
#[test]
fn accuracy_is_as_the_book_states() {
    /// Error of the stress at the nodes and of the mean, both relative to that in the elements, and the ratio of the largest errors of both at the surface.
    fn compare(
        mesh: &Mesh,
        stresses: &Stresses,
        exact: &(dyn Fn(Vector) -> Tensor + Sync),
        at_surface: impl Fn(Vector) -> bool,
    ) -> [f64; 3] {
        let methods = [recovered(mesh, stresses), averaged(mesh, stresses)];
        let [nodal, mean] = methods.each_ref().map(|nodal| {
            let [raw, nodal] = stress_errors_with_nodes(mesh, stresses, nodal, &|_, x| exact(x));
            nodal / raw
        });
        let [a, b] = methods.map(|nodal| {
            let nodes = nodal[0].nodes.iter().zip(&nodal[0].values).map(|(&n, v)| (mesh.nodes()[n], v));
            let errors = nodes.filter(|(x, _)| at_surface(*x)).flat_map(|(x, v)| {
                let exact = voigt(exact(x));
                (0..6).map(move |c| (v[c] - exact[c]).abs())
            });
            errors.fold(0.0, f64::max)
        });
        [nodal, mean, a / b]
    }
    let mut rows = Vec::new();
    for (degree, size, cells, expected) in [
        (Degree::Quadratic, SIZE, [4, 4, 4], [0.26, 0.71, 0.39]),
        (Degree::Quadratic, SIZE, [8, 8, 8], [0.15, 0.70, 0.31]),
        (Degree::Quadratic, [0.1, 0.08, 0.01], [6, 6, 1], [0.51, 0.72, 0.45]),
        (Degree::Quadratic, [0.1, 0.08, 0.001], [16, 16, 1], [0.28, 0.55, 1.20]),
        (Degree::Quadratic, [0.1, 0.005, 0.005], [40, 1, 1], [0.98, 0.92, 0.85]),
        (Degree::Linear, SIZE, [6, 6, 6], [0.37, 0.50, 0.69]),
        (Degree::Linear, SIZE, [12, 12, 12], [0.25, 0.36, 0.99]),
    ] {
        let mesh = Mesh::new(block(degree, size, cells, 0.15)).expect("valid mesh");
        let flow = Flow(Material::isotropic(YOUNG, 0.3));
        let (displacement, stress, force) =
            (|x: Vector| flow.displacement(x), |x: Vector| flow.stress(x), |x: Vector| flow.body_force(x));
        let exact =
            Exact { displacement: &displacement, stress: &stress, body_force: VectorValue::Function(&force) };
        let conditions = [Fixed, Traction, Fixed, Pressure, Traction, Fixed];
        let (_, stresses) = solve_block(&mesh, &[("body", Standard)], &flow.0, &conditions, &[], &exact);
        let at_surface = |x: Vector| (0..3).any(|d| x[d] < 1e-9 || x[d] > size[d] - 1e-9);
        rows.push((
            format!("{degree:?}, {size:?} m, {cells:?}"),
            compare(&mesh, &stresses, &stress, at_surface),
            expected,
        ));
    }
    for (n, expected) in [(8, [0.78, 0.99, 1.12]), (16, [0.51, 0.97, 0.98])] {
        let ring = under_pressure(vec![Ring::new([0.05, 0.1], YOUNG, 0.3)], 1e6)[0];
        let (mesh, _, stresses) = solve_rings(&[ring], &[n], n.div_ceil(4), Standard, false, 1e6);
        let at_surface = |x: Vector| (x[0].hypot(x[1]) - 0.05).abs() < 1e-9;
        rows.push((
            format!("cylinder, {n} cells"),
            compare(&mesh, &stresses, &|x| ring.stress(x), at_surface),
            expected,
        ));
    }
    for (case, found, _) in &rows {
        println!(
            "{case}: {:.3} of the error in the elements, mean {:.3}; at the surface {:.3} of the mean",
            found[0], found[1], found[2]
        );
    }
    for (case, found, expected) in rows {
        for (found, expected) in found.into_iter().zip(expected) {
            assert!((found - expected).abs() < 0.02, "{case}: {found} instead of {expected}");
        }
    }
}

#[test]
fn stress_at_nodes_of_a_single_layer_is_more_accurate() {
    for poisson in [0.3, 0.4999] {
        let size = [SIZE[0], SIZE[1], 1e-3];
        let [raw, nodal] = flow_errors(Degree::Quadratic, size, [16, 16, 1], poisson, NearlyIncompressible);
        println!("plate, ν = {poisson}: raw {raw:.2e}, nodes {nodal:.2e}");
        assert!(nodal < raw, "ν = {poisson}: error {nodal:e} at the nodes, {raw:e} before");
    }
}

// Bonded layers.

/// Gradient of the temperature in K/m, the same in all layers.
const TEMPERATURE_SLOPE: Vector = [150.0, -200.0, 250.0];

/// In K.
fn temperature(x: Vector) -> f64 {
    300.0 + dot(TEMPERATURE_SLOPE, x)
}

/// Layer across the x axis, and the solution in it: with `d = x - c`,
///
/// ```text
/// u_k = U_k + G_k·d + ½ d·H_k d,   σ = C : sym(∇u) - β (T - T₀) I,   β = E α / (1 - 2 ν) .
/// ```
#[derive(Debug, Clone, Copy)]
struct Layer {
    bottom: f64,
    top: f64,
    material: Material,
    /// In 1/K.
    expansion: f64,
    /// T₀ in K.
    stress_free: f64,
    offset: Vector,
    gradient: Tensor,
    curvature: [Tensor; 3],
}

impl Layer {
    fn new([bottom, top]: [f64; 2], young: f64, poisson: f64, expansion: f64, stress_free: f64) -> Self {
        let zero = [[0.0; 3]; 3];
        let material = Material::isotropic(young, poisson);
        Self {
            bottom,
            top,
            material,
            expansion,
            stress_free,
            offset: [0.0; 3],
            gradient: zero,
            curvature: [zero; 3],
        }
    }

    fn beta(&self) -> f64 {
        self.material.constants.young[0] * self.expansion / (1.0 - 2.0 * self.material.constants.poisson[0])
    }

    fn slopes(&self, d: Vector) -> Tensor {
        tensor(|k, l| self.gradient[k][l] + dot(self.curvature[k][l], d))
    }

    fn displacement(&self, x: Vector) -> Vector {
        let d = difference(x, [self.bottom, 0.0, 0.0]);
        sum([self.offset, apply(self.gradient, d), self.curvature.map(|h| 0.5 * dot(d, apply(h, d)))])
    }

    /// What the strain alone causes.
    fn elastic_stress(&self, x: Vector) -> Tensor {
        self.material.stress(symmetric(self.slopes(difference(x, [self.bottom, 0.0, 0.0]))))
    }

    fn stress(&self, x: Vector) -> Tensor {
        let (stress, thermal) = (self.elastic_stress(x), self.beta() * (temperature(x) - self.stress_free));
        tensor(|i, j| stress[i][j] - if i == j { thermal } else { 0.0 })
    }

    /// `b_i = -Σ_j ∂σ_ij/∂x_j`, uniform.
    fn body_force(&self) -> Vector {
        sum([self.material.body_force(self.curvature), scaled(self.beta(), TEMPERATURE_SLOPE)])
    }

    /// Derivatives `∂u_k/∂x` that give the traction τ on planes across x. The derivatives along y and z are in the other columns of `slopes`:
    ///
    /// ```text
    /// τ_x = (λ + 2 G) ∂u_x/∂x + λ (∂u_y/∂y + ∂u_z/∂z) - β θ,   τ_y = G (∂u_y/∂x + ∂u_x/∂y),   τ_z = G (∂u_z/∂x + ∂u_x/∂z) .
    /// ```
    fn across(&self, slopes: Tensor, heating: f64, traction: Vector) -> Vector {
        let (young, poisson) = (self.material.constants.young[0], self.material.constants.poisson[0]);
        let shear = 0.5 * young / (1.0 + poisson);
        let lambda = 2.0 * shear * poisson / (1.0 - 2.0 * poisson);
        let side = lambda * (slopes[1][1] + slopes[2][2]);
        [
            (traction[0] + self.beta() * heating - side) / (lambda + 2.0 * shear),
            traction[1] / shear - slopes[0][1],
            traction[2] / shear - slopes[0][2],
        ]
    }
}

/// Exact solution for layers on each other. At the lower side of each layer, the displacement and its derivatives along the layer continue those of the layer below, and so do the traction and its
/// derivatives along the layer. This determines the derivatives across it. The derivative of the traction across the layer is free and here the same in all layers; it determines ∂²u/∂x².
///
/// Within each layer, the displacement is quadratic and the stress linear, which quadratic elements reproduce. In-plane stress jumps.
fn bonded(mut layers: Vec<Layer>) -> Vec<Layer> {
    /// Derivatives of the traction along x, y and z in Pa/m.
    const TRACTION_SLOPES: [Vector; 3] = [[2e6, -1e6, 3e6], [1e6, 2e6, -2e6], [-3e6, 1e6, 2e6]];
    let first = patch_gradient(&Material::isotropic(200e9, 0.3));
    let (mut offset, mut gradient, mut curvature) =
        ([2e-6, -1e-6, 3e-6], first, CURVATURE.map(|h| h.map(|r| scaled(0.1, r))));
    let (mut traction, mut traction_slopes) = ([2e5, -1e5, 1.5e5], TRACTION_SLOPES);
    for layer in &mut layers {
        let origin = [layer.bottom, 0.0, 0.0];
        let column = layer.across(gradient, temperature(origin) - layer.stress_free, traction);
        (0..3).for_each(|k| gradient[k][0] = column[k]);
        // Along y and z first, because these give the mixed derivatives.
        traction_slopes[0] = TRACTION_SLOPES[0];
        for d in [1, 2, 0] {
            let slopes = tensor(|k, l| curvature[k][l][d]);
            let column = layer.across(slopes, TEMPERATURE_SLOPE[d], traction_slopes[d]);
            for k in 0..3 {
                curvature[k][0][d] = column[k];
                curvature[k][d][0] = column[k];
            }
        }
        (layer.offset, layer.gradient, layer.curvature) = (offset, gradient, curvature);
        // Move to the next interface. The stress is linear, so that differences over 1 m are its derivatives.
        let end = [layer.top, 0.0, 0.0];
        offset = layer.displacement(end);
        gradient = layer.slopes(difference(end, origin));
        let on_plane = |x: Vector| layer.stress(x).map(|row| row[0]);
        traction = on_plane(end);
        traction_slopes = IDENTITY.map(|axis| difference(on_plane(sum([end, axis])), traction));
    }
    layers
}

/// Steel, epoxy and aluminium of similar thickness, and a layer of silicone of 0.2 mm between steel and aluminium.
fn bonds() -> [(&'static str, Vec<Layer>, Formulation); 2] {
    [
        (
            "epoxy",
            bonded(vec![
                Layer::new([0.0, 0.04], 200e9, 0.3, 12e-6, 290.0),
                Layer::new([0.04, 0.06], 3e9, 0.38, 60e-6, 350.0),
                Layer::new([0.06, 0.1], 70e9, 0.33, 23e-6, 300.0),
            ]),
            Standard,
        ),
        (
            "thin silicone",
            bonded(vec![
                Layer::new([0.0, 0.05], 200e9, 0.3, 12e-6, 290.0),
                Layer::new([0.05, 0.0502], 3e6, 0.4999, 250e-6, 295.0),
                Layer::new([0.0502, 0.1], 70e9, 0.33, 23e-6, 300.0),
            ]),
            NearlyIncompressible,
        ),
    ]
}

/// Three bonded layers under load and with a temperature gradient. Every node of an interface has the exact stress of both sides, whose in-plane parts differ by far more than the tolerance. The mesh may be split at
/// the interfaces. The thin layer has one layer of cells, at least 100 times wider than thick.
///
/// Rounding errors are those of other exactly representable solutions, 1e-10, and for silicone 1e-12 K/G (`docs/VERIFICATION.md`).
#[test]
fn bonded_layers_have_exact_stress_on_both_sides() {
    let names = ["lower", "bond", "upper"];
    for (case, layers, formulation) in bonds() {
        let of = |x: f64| layers.iter().position(|layer| x < layer.top).unwrap_or(2);
        let [a, b] = [layers[0].top, layers[1].top];
        let planes: [&[f64]; 3] = [
            &[0.0, 0.5 * a, a, b, 0.5 * (b + SIZE[0]), SIZE[0]],
            &[0.0, 0.02, 0.05, 0.08],
            &[0.0, 0.02, 0.04, 0.06],
        ];
        let mut data: MeshData = distorted_grid(Degree::Quadratic, planes, 0.15, &[a, b]);
        let centre =
            |e: usize| data.elements.nodes(e)[..4].iter().map(|&n| data.nodes[n][0]).sum::<f64>() / 4.0;
        let of_element: Vec<_> = (0..data.elements.len()).map(|e| of(centre(e))).collect();
        data.regions = (0..3)
            .map(|i| (names[i].to_owned(), (0..of_element.len()).filter(|&e| of_element[e] == i).collect()))
            .collect();
        add_faces(&mut data, "first", |x| x[0] == a);
        add_faces(&mut data, "second", |x| x[0] == b);
        let whole = Mesh::new(data).expect("valid mesh");
        let split = whole.split(&["first", "second"]).expect("internal surfaces");
        for (kind, mesh) in [("one part", &whole), ("split", &split)] {
            let case = format!("{case}, {kind}");
            let model = ElasticModel {
                elasticities: named((0..3).map(|i| (names[i], layers[i].material.elasticity()))),
                expansions: named(
                    (0..3).map(|i| (names[i], Expansion::isotropic(layers[i].expansion).expect("finite"))),
                ),
                stress_free_temperatures: named((0..3).map(|i| (names[i], layers[i].stress_free))),
                formulations: named([("bond", formulation)]),
                supports: named(["x0", "y0", "z0"].map(|name| (name, Support::fixed()))),
                ..Default::default()
            };
            let displacement = |x: Vector| layers[of(x[0])].displacement(x);
            let tractions: [_; 3] = std::array::from_fn(|d| {
                let layers = &layers;
                move |x: Vector| layers[of(x[0])].stress(x).map(|row| row[d])
            });
            let heat: Vec<_> = mesh.nodes().iter().map(|&x| temperature(x)).collect();
            let loads = ElasticLoads {
                displacements: named(
                    ["x0", "y0", "z0"].map(|name| (name, VectorValue::Function(&displacement))),
                ),
                tractions: named(
                    (0..3).map(|d| (["x1", "y1", "z1"][d], VectorValue::Function(&tractions[d]))),
                ),
                body_forces: named((0..3).map(|i| (names[i], VectorValue::Uniform(layers[i].body_force())))),
                temperature: Some(&heat),
                ..Default::default()
            };
            let problem = Elastostatics::new(mesh, &model, &SparseCholesky).expect("valid model");
            let found = problem.solve(&loads).expect("valid loads");
            let stresses = problem.stresses(&found, Some(&heat)).expect("a value per node");
            let nodal = recovered(mesh, &stresses);
            let mut sides = [0; 2];
            for ((region, layer), name) in nodal.iter().zip(&layers).zip(names) {
                let (mut error, mut scale) = (0.0_f64, 0.0_f64);
                for (&n, value) in region.nodes.iter().zip(&region.values) {
                    let x = mesh.nodes()[n];
                    for (i, plane) in [a, b].into_iter().enumerate() {
                        sides[i] += usize::from(x[0] == plane);
                    }
                    for (found, exact) in value.iter().zip(voigt(layer.stress(x))) {
                        error = error.max((found - exact).abs());
                        scale = scale.max(exact.abs());
                    }
                }
                println!("{case}, {name}: error {:.1e} of {scale:.2e} Pa", error / scale);
                let poisson = layer.material.constants.poisson[0];
                // K/G = 2 (1 + ν) / (3 (1 - 2 ν)).
                let tolerance = SOLVER_PRECISION.max(1e-12 * (1.0 + poisson) / (1.5 * (1.0 - 2.0 * poisson)));
                assert!(error <= tolerance * scale, "{case}, {name}: error {error:e} of {scale:e} Pa");
            }
            // Seven by seven nodes with the mid-edge nodes, from both sides.
            assert_eq!(sides, [2 * 49; 2], "{case}");
        }
    }
}

// Cylinders.

/// Largest error in Pa of any stress component at the nodes at the distance `radius` from the z axis.
fn error_at_radius(mesh: &Mesh, nodal: &RegionStress, radius: f64, exact: impl Fn(Vector) -> Tensor) -> f64 {
    let (mut error, mut count) = (0.0_f64, 0);
    for (&n, value) in nodal.nodes.iter().zip(&nodal.values) {
        let x = mesh.nodes()[n];
        if (x[0].hypot(x[1]) - radius).abs() < 1e-9 * radius {
            error = value.iter().zip(voigt(exact(x))).map(|(a, b)| (a - b).abs()).fold(error, f64::max);
            count += 1;
        }
    }
    assert!(count > 0, "no nodes at the radius {radius}");
    error
}

/// How much larger than the stress error in the elements the error at the surface can be. Around a node of a surface, the elements lie on one side. In a regular cell, the points have the
/// depths 0.138, 0.276, 0.415, 0.585, 0.724 and 0.862, with 6, 4, 2, 2, 4 and 6 of the 24 points. The quadratic polynomial fitted to values there has the value `Σ w_i s_i` at the surface, with
/// `Σ w_i = 1` and `Σ |w_i| = 3.25`.
const AMPLIFICATION: f64 = 3.25;

/// Hollow cylinder `b = 2 a` under the inner pressure p (Lamé, see [`under_pressure`]), with curved elements and n cells through its wall. The largest stress of the body is at the inner surface:
/// `σ_θ = p (a² + b²) / (b² - a²) = 5/3 p`, next to `σ_r = -p`.
///
/// The second derivative of the stress there is `6 B / a⁴ = 8 p / a²` with `B = p a² b² / (b² - a²)`, so that linear interpolation over a cell of height `h = a/n` is wrong by up to `h²/8` times that,
/// `p/n²`. This is the size of the error in the elements, and [`AMPLIFICATION`] times as much the limit at the surface.
#[test]
fn a_cylinder_under_pressure_has_the_stress_of_lame() {
    const PRESSURE: f64 = 1e6;
    for (formulation, poisson, cells) in [
        (Standard, 0.3, [8, 16]),
        (NearlyIncompressible, 0.3, [8, 16]),
        (NearlyIncompressible, 0.4999, [16, 32]),
    ] {
        let case = format!("{formulation:?}, ν = {poisson}");
        let ring = under_pressure(vec![Ring::new([0.05, 0.1], YOUNG, poisson)], PRESSURE)[0];
        let at_surface = voigt(ring.stress([0.05, 0.0, 0.0]));
        assert!(
            (at_surface[0] / PRESSURE + 1.0).abs() < 1e-9
                && (at_surface[1] / PRESSURE - 5.0 / 3.0).abs() < 1e-9
        );
        let errors = cells.map(|n| {
            let (mesh, _, stresses) = solve_rings(&[ring], &[n], n.div_ceil(4), formulation, false, PRESSURE);
            let nodal = recovered(&mesh, &stresses);
            let error = error_at_radius(&mesh, &nodal[0], 0.05, |x| ring.stress(x)) / PRESSURE;
            let limit = AMPLIFICATION / (n * n) as f64;
            println!("{case}, {n} cells: error at the inner surface {error:.2e} p, limit {limit:.2e} p");
            assert!(
                error <= limit,
                "{case}, {n} cells: error {error:e} p at the inner surface, limit {limit:e} p"
            );
            stress_errors_with_nodes(&mesh, &stresses, &nodal, &|_, x| ring.stress(x))
        });
        assert_faster(&case, &errors, &cells, 2.0);
    }
}

/// Rubber between two steel tubes. The stress jumps at curved surfaces, and the region `steel` consists of two tubes that do not touch.
#[test]
fn stress_of_bonded_tubes_converges_faster_at_nodes() {
    let rings = [
        Ring::new([0.05, 0.07], 200e9, 0.3),
        Ring::new([0.07, 0.075], 3e6, 0.4999),
        Ring::new([0.075, 0.1], 200e9, 0.3),
    ];
    let exact = under_pressure(rings.to_vec(), 1e6);
    let cells = [4, 8];
    let errors = cells.map(|n| {
        let (mesh, _, stresses) =
            solve_rings(&rings, &[2 * n, n, 2 * n], n, NearlyIncompressible, false, 1e6);
        // The ring of an element decides, not that of a point: curved elements reach beyond the surface between two rings.
        let of_element: Vec<_> = (0..mesh.elements().len())
            .map(|e| {
                ring_at(
                    &rings,
                    scaled(0.25, sum(mesh.elements().nodes(e)[..4].iter().map(|&n| mesh.nodes()[n]))),
                )
            })
            .collect();
        stress_errors_with_nodes(&mesh, &stresses, &recovered(&mesh, &stresses), &|e, x| {
            exact[of_element[e]].stress(x)
        })
    });
    assert_faster("tubes", &errors, &cells, 2.0);
}

/// Thermal stress in a hollow cylinder with a radial heat flow, see [`cylinder`]. The hoop stress has the second derivative `E α ΔT (1 + 6 c λ b²/a²) / (2 (1 - ν) λ a²)` at the inner
/// surface, where `λ = ln(b/a)` and `c = a² / (b² - a²)`. The limit there is [`AMPLIFICATION`] times `h²/8` times this, as in [`a_cylinder_under_pressure_has_the_stress_of_lame`].
#[test]
fn thermal_stress_converges_faster_at_nodes() {
    const POISSON: f64 = 0.3;
    let [a, b] = CYLINDER_RADII;
    let (whole, share) = ((b / a).ln(), a * a / (b * b - a * a));
    let bend = cylinder_scale() * (1.0 + 6.0 * share * whole * (b / a).powi(2))
        / (2.0 * (1.0 - POISSON) * whole * a * a);
    let cells = [8, 16];
    let errors = cells.map(|n| {
        let size = (b - a) / n as f64;
        let data = hollow_cylinder(Degree::Quadratic, [a, b], 2.0 * size, [n, n, 1]);
        let mesh = Mesh::new(data).expect("valid mesh");
        let [x, y, z] = IDENTITY;
        let model = ElasticModel {
            elasticities: named([("body", Material::isotropic(CYLINDER_YOUNG, POISSON).elasticity())]),
            expansions: named([("body", Expansion::isotropic(CYLINDER_EXPANSION).expect("finite"))]),
            stress_free_temperatures: named([("body", STRESS_FREE)]),
            supports: named(
                [("x0", x), ("y0", y), ("bottom", z), ("top", z)].map(|(name, d)| (name, along(&[d]))),
            ),
            ..Default::default()
        };
        let displacement = |x: Vector| cylinder(POISSON, x).displacement;
        let heat: Vec<_> = mesh.nodes().iter().map(|&x| cylinder(POISSON, x).temperature).collect();
        let loads = ElasticLoads {
            displacements: named([("top", VectorValue::Function(&displacement))]),
            temperature: Some(&heat),
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let found = problem.solve(&loads).expect("valid loads");
        let stresses = problem.stresses(&found, Some(&heat)).expect("values for every node");
        let (nodal, exact) = (recovered(&mesh, &stresses), |x: Vector| cylinder(POISSON, x).stress);
        let error = error_at_radius(&mesh, &nodal[0], a, exact);
        let limit = AMPLIFICATION * bend * size * size / 8.0;
        println!(
            "thermal stress, {n} cells: error at the inner surface {error:.2e} Pa, limit {limit:.2e} Pa"
        );
        assert!(error <= limit, "{n} cells: error {error:e} Pa at the inner surface, limit {limit:e} Pa");
        stress_errors_with_nodes(&mesh, &stresses, &nodal, &|_, x| exact(x))
    });
    assert_faster("thermal stress", &errors, &cells, 2.0);
}

/// Compares the exact solution of the bonded layers with the equations by central differences, and the two sides of each interface. Needs nothing from the library.
#[test]
fn layered_solution_satisfies_the_equations_of_elasticity() {
    for (case, layers, _) in bonds() {
        for (i, layer) in layers.iter().enumerate() {
            // `-β θ I` has the divergence `-β ∇T`, so that the elastic part alone needs this volume force.
            let body_force = difference(layer.body_force(), scaled(layer.beta(), TEMPERATURE_SLOPE));
            assert_solution(
                &format!("{case}, layer {i}"),
                &layer.material,
                &|x| layer.displacement(x),
                &|x| layer.elastic_stress(x),
                &|_| body_force,
            );
        }
        for pair in layers.windows(2) {
            for (y, z) in [(0.0, 0.0), (0.08, 0.0), (0.0, 0.06), (0.03, 0.05)] {
                let x = [pair[0].top, y, z];
                let [u, v] = [0, 1].map(|i| pair[i].displacement(x));
                assert!(length(difference(u, v)) <= 1e-12 * length(u), "{case}: {u:?} and {v:?} m at {x:?}");
                let [below, above] = [0, 1].map(|i| pair[i].stress(x));
                let size = below.into_iter().chain(above).map(length).fold(0.0, f64::max);
                let jump = tensor(|i, j| above[i][j] - below[i][j]);
                // The stress is symmetric, so that its first row is the traction.
                assert!(length(jump[0]) <= 1e-12 * size, "{case}: tractions differ by {:?} Pa", jump[0]);
                let along_plane = [1, 2]
                    .into_iter()
                    .flat_map(|i| [jump[i][1], jump[i][2]])
                    .fold(0.0, |a: f64, v| a.max(v.abs()));
                assert!(
                    along_plane > 0.1 * size,
                    "{case}: in-plane stress differs by only {along_plane:e} Pa"
                );
            }
        }
    }
}

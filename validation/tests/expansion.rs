//! Thermal expansion against exact solutions and published benchmarks.
//!
//! Stresses are compared with `E α ΔT` and forces with `E α ΔT` times an area, because the exact values are often zero.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::HashMap;
use std::f64::consts::PI;

use thermo_fem::elastic::{Displacement, ElasticLoads, ElasticModel, Elastostatics, Support, VectorValue};
use thermo_fem::element::quadrature::TRI_7;
use thermo_fem::element::{ReferenceElement, Tri6};
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::material::{Conductivity, Expansion, Orientation};
use thermo_fem::mesh::{Mesh, MeshData};
use thermo_fem::thermal::{ConductionModel, SteadyConduction, ThermalLoads, Value};
use thermo_fem_io::read_msh;
use validation::elasticity::{
    IDENTITY, Material, SIZE, SOLVER_PRECISION, Tensor, TensorField, Vector, VectorField, add_node, along,
    apply, assert_balanced, assert_force, block_with_corners, body_axes, corner_supports, corner_values,
    difference, displacement_error, dot, largest, length, manufactured, material_axes, materials, named,
    node_at, scaled, stress_error, stress_points, sum, symmetric, tensor, transposed, turned, voigt,
};
use validation::meshes::{
    Degree, block, distorted_grid, divide, elliptic_plate, grid, hollow_cylinder, tapered_cylinder,
};
use validation::quadrature::l2_error;
use validation::{read_nodal, reference_path};

const CELLS: [usize; 3] = [4, 3, 3];
const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];
/// Stress-free temperature in K, unless a test gives another one.
const STRESS_FREE: f64 = 290.0;

type Stresses = Vec<[[f64; 6]; 4]>;

/// Coefficients along the columns of `axes`, as the tensor `Σ α_k a_k a_kᵀ` and for the library.
#[derive(Debug, Clone, Copy)]
struct Coefficients {
    values: Vector,
    axes: Tensor,
}

impl Coefficients {
    fn tensor(&self) -> Tensor {
        turned(self.axes, tensor(|i, j| if i == j { self.values[i] } else { 0.0 }))
    }

    fn largest(&self) -> f64 {
        self.values.iter().fold(0.0, |max, v| max.max(v.abs()))
    }

    fn expansion(&self) -> Expansion {
        let [a, b, c] = self.values;
        if a == b && b == c {
            return Expansion::isotropic(a).expect("finite");
        }
        let orientation = Orientation::from_matrix(self.axes).expect("a rotation");
        Expansion::orthotropic(self.values, &orientation).expect("finite")
    }
}

/// The second one shrinks along one axis when heated, like some fibre composites. Its axes differ from those of the elasticity.
fn coefficients() -> [(&'static str, Coefficients); 2] {
    [
        ("isotropic", Coefficients { values: [23e-6; 3], axes: IDENTITY }),
        ("orthotropic", Coefficients { values: [15e-6, -2e-6, 48e-6], axes: body_axes() }),
    ]
}

/// Largest Young's modulus times the largest coefficient and temperature difference.
fn stress_scale(material: &Material, coefficients: &Coefficients, difference: f64) -> f64 {
    material.constants.young.into_iter().fold(0.0, f64::max) * coefficients.largest() * difference
}

/// Model of the region `body`.
fn model(
    material: &Material,
    coefficients: &Coefficients,
    supports: impl IntoIterator<Item = (&'static str, Support)>,
) -> ElasticModel {
    ElasticModel {
        elasticities: named([("body", material.elasticity())]),
        expansions: named([("body", coefficients.expansion())]),
        stress_free_temperatures: named([("body", STRESS_FREE)]),
        supports: named(supports),
        ..Default::default()
    }
}

fn free_supports() -> impl Iterator<Item = (&'static str, Support)> {
    corner_supports().into_iter().map(|(name, directions)| (name, along(&directions)))
}

/// Solves with a temperature at every node. Thermal strain is no force, so supports and loads alone are in balance, relative to `scale` in N.
fn solve(
    mesh: &Mesh,
    model: &ElasticModel,
    loads: &ElasticLoads<'_>,
    temperature: &[f64],
    scale: f64,
    case: &str,
) -> (Displacement, Stresses) {
    let problem = Elastostatics::new(mesh, model, &SparseCholesky).expect("valid model");
    let loads = ElasticLoads { temperature: Some(temperature), ..loads.clone() };
    let found = problem.solve(&loads).expect("valid loads");
    let stresses = problem.stresses(&found.values, Some(temperature)).expect("values for every node");
    assert_balanced(&found, scale, case);
    (found, stresses)
}

fn at_nodes(mesh: &Mesh, field: impl Fn(Vector) -> f64) -> Vec<f64> {
    mesh.nodes().iter().map(|&x| field(x)).collect()
}

fn short(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>().join(", ")
}

/// Largest component of all stresses.
fn largest_stress(stresses: &Stresses) -> f64 {
    stresses.iter().flatten().flatten().fold(0.0, |max, s| max.max(s.abs()))
}

// Free bodies.

/// Displacement of a free body with the temperature difference `θ = θ₀ + g·x` and any uniform tensor A of expansion:
///
/// ```text
/// u = θ A x - ½ (x·A x) g,   ∂u_i/∂x_j = θ A_ij + (A x)_i g_j - g_i (A x)_j .
/// ```
///
/// The symmetric part is `θ A`, the whole thermal strain, so that no stress remains, whatever the elasticity. A linear strain is always
/// compatible, because compatibility contains only second derivatives of strains. At the origin, u is zero.
fn free_expansion(a: Tensor, start: f64, slope: Vector, x: Vector) -> Vector {
    let stretched = apply(a, x);
    sum([scaled(start + dot(slope, x), stretched), scaled(-0.5 * dot(x, stretched), slope)])
}

/// Adds the rotation `ω × x` to a displacement `u` with `u(0) = 0`, so that the corner supports of a block of the given `size` hold it at zero:
/// `u_y = u_z = 0` at (L, 0, 0) and `u_z = 0` at (0, W, 0).
fn on_corners(u: impl Fn(Vector) -> Vector + Sync, size: Vector) -> impl Fn(Vector) -> Vector + Sync {
    let [l, w, _] = size;
    let (at_x, at_y) = (u([l, 0.0, 0.0]), u([0.0, w, 0.0]));
    let [p, q, r] = [-at_y[2] / w, at_x[2] / l, -at_x[1] / l];
    move |x| sum([u(x), [q * x[2] - r * x[1], r * x[0] - p * x[2], p * x[1] - q * x[0]]])
}

/// Checks a body that six conditions hold: the exact displacement, no stress and no reaction, relative to `stress` in Pa and the cross-section `area` in m².
#[track_caller]
fn assert_free(
    mesh: &Mesh,
    (found, stresses): &(Displacement, Stresses),
    exact: VectorField<'_>,
    stress: f64,
    area: f64,
    case: &str,
) {
    let displacement = displacement_error(mesh, &found.values, exact);
    let remaining = largest_stress(stresses) / stress;
    println!("{case}: displacement {displacement:.1e}, stress {remaining:.1e} E α ΔT");
    assert!(displacement <= SOLVER_PRECISION, "{case}: displacement error {displacement:e}");
    assert!(remaining <= SOLVER_PRECISION, "{case}: stress {remaining:e} E α ΔT");
    for (name, reaction) in &found.forces.supports {
        let reaction = length(*reaction) / (stress * area);
        assert!(reaction <= SOLVER_PRECISION, "{case}: reaction {reaction:e} at {name}");
    }
}

/// A uniform temperature gives a linear displacement, which all elements contain. A linear temperature gives a quadratic one, which only quadratic
/// elements contain. An orthotropic tensor turned against the elasticity changes nothing: the body stays free of stress.
#[test]
fn free_bodies_expand_without_stress() {
    let gradient = [200.0, -300.0, 150.0];
    for (material_name, material) in materials() {
        for (name, coefficients) in coefficients() {
            for (degree, start, slope) in [
                (Degree::Linear, 40.0, [0.0; 3]),
                (Degree::Quadratic, -40.0, [0.0; 3]),
                (Degree::Quadratic, 40.0, gradient),
            ] {
                let case = format!("{material_name}, {name}, {degree:?}, θ = {start} + {slope:?} x");
                let mesh = Mesh::new(block_with_corners(degree, SIZE, CELLS, 0.15)).expect("valid mesh");
                let temperature = at_nodes(&mesh, |x| STRESS_FREE + start + dot(slope, x));
                let exact = on_corners(|x| free_expansion(coefficients.tensor(), start, slope, x), SIZE);
                let stress = stress_scale(&material, &coefficients, 40.0);
                let model = model(&material, &coefficients, free_supports());
                let loads = ElasticLoads::default();
                let force = stress * SIZE[0] * SIZE[1];
                let result = solve(&mesh, &model, &loads, &temperature, force, &case);
                assert_free(&mesh, &result, &exact, stress, SIZE[0] * SIZE[1], &case);
            }
        }
    }
}

/// Uniformly heated bodies with curved quadratic elements. The displacement `θ A x` is linear, and elements that describe the position by their shape functions contain
/// every linear field, also if they are curved. Three points hold the body along oblique directions.
#[test]
fn free_curved_bodies_expand_without_stress() {
    let meshes = [
        ("cylinder", hollow_cylinder(Degree::Quadratic, [0.05, 0.1], 0.04, [3, 4, 2])),
        ("plate", elliptic_plate(Degree::Quadratic, [3, 4, 2], 3.0)),
        ("taper", tapered_cylinder(Degree::Quadratic, [2, 3, 1], 2.0)),
    ];
    let (_, material) = materials().into_iter().last().expect("a material");
    let (_, coefficients) = coefficients().into_iter().last().expect("coefficients");
    for (case, mut data) in meshes {
        let farthest = |from: &dyn Fn(Vector) -> f64| {
            let nodes = 0..data.nodes.len();
            nodes.max_by(|&a, &b| from(data.nodes[a]).total_cmp(&from(data.nodes[b]))).expect("a node")
        };
        let first = farthest(&|x| -x[2] - x[1]);
        let origin = data.nodes[first];
        let second = farthest(&|x| length(difference(x, origin)));
        let line = difference(data.nodes[second], origin);
        let third = farthest(&|x| {
            let from = difference(x, origin);
            length(from).powi(2) - (dot(from, line) / length(line)).powi(2)
        });
        let size = length(line);
        // At right angles to the line, and to the plane of the three points. Turned by parts of the line and of each other, so that no direction is special.
        let side = difference(data.nodes[third], origin);
        let normal = [
            line[1] * side[2] - line[2] * side[1],
            line[2] * side[0] - line[0] * side[2],
            line[0] * side[1] - line[1] * side[0],
        ];
        let oblique = sum([scaled(1.0 / length(normal), normal), scaled(0.3 / size, line)]);
        let other = sum([scaled(1.0 / length(side), side), scaled(0.2 / size, line)]);
        for (name, node) in [("first", first), ("second", second), ("third", third)] {
            data.node_sets.push((name.into(), vec![node]));
        }
        let mesh = Mesh::new(data).expect("valid mesh");
        let exact = |x: Vector| scaled(40.0, apply(coefficients.tensor(), x));
        let supports =
            [("first", Support::fixed()), ("second", along(&[oblique, other])), ("third", along(&[oblique]))];
        let model = model(&material, &coefficients, supports);
        let displacements =
            named(["first", "second", "third"].map(|name| (name, VectorValue::Function(&exact))));
        let loads = ElasticLoads { displacements, ..Default::default() };
        let stress = stress_scale(&material, &coefficients, 40.0);
        let temperature = vec![STRESS_FREE + 40.0; mesh.nodes().len()];
        let result = solve(&mesh, &model, &loads, &temperature, stress * size * size, case);
        assert_free(&mesh, &result, &exact, stress, size * size, case);
    }
}

/// Aluminium block with a heat flux through its ends, from conduction to stress. `T = T₀ + g x` with `g` = 200 K/m, and the supports prescribe the
/// displacement of a free block, here `u_x = -½ α g W²` at two corners. The elements contain both
/// fields. The reference of CalculiX has single precision, about 1e-6 of both (`reference_data.rs`).
#[test]
fn heated_block_expands_without_stress() {
    const CASE: &str = "free_gradient_block";
    const CONDUCTIVITY: f64 = 167.0;
    const GRADIENT: f64 = 200.0;
    const START: f64 = 293.15;
    const WIDTH: f64 = 0.02;
    let mesh = read_msh(reference_path(CASE, "mesh.msh")).expect("mesh");
    let conduction = ConductionModel {
        conductivities: named([("body", Conductivity::isotropic(CONDUCTIVITY).expect("positive"))]),
        prescribed: ["cold".to_owned()].into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: named([("cold", Value::Uniform(START))]),
        fluxes: named([("hot", Value::Uniform(CONDUCTIVITY * GRADIENT))]),
        ..Default::default()
    };
    let conduction = SteadyConduction::new(&mesh, &conduction, &SparseCholesky).expect("valid model");
    let temperature = conduction.solve(&loads).expect("valid loads").values;

    let material = Material::isotropic(70e9, 0.33);
    let aluminium = Coefficients { values: [23e-6; 3], axes: IDENTITY };
    let exact = |x: Vector| free_expansion(aluminium.tensor(), 0.0, [GRADIENT, 0.0, 0.0], x);
    let [x, _, z] = IDENTITY;
    let supports = [("p_origin", Support::fixed()), ("p_y", along(&[x, z])), ("p_z", along(&[x]))];
    let mut model = model(&material, &aluminium, supports);
    model.stress_free_temperatures = named([("body", START)]);
    let corner = VectorValue::Uniform([-0.5 * 23e-6 * GRADIENT * WIDTH * WIDTH, 0.0, 0.0]);
    let loads =
        ElasticLoads { displacements: named([("p_y", corner), ("p_z", corner)]), ..Default::default() };
    let stress = stress_scale(&material, &aluminium, GRADIENT * 0.1);
    let result = solve(&mesh, &model, &loads, &temperature, stress * WIDTH * WIDTH, CASE);
    assert_free(&mesh, &result, &exact, stress, WIDTH * WIDTH, CASE);

    let reference: HashMap<_, _> = read_nodal(CASE)
        .expect("reference")
        .into_iter()
        .map(|record| (record.node, (record.temperature.expect("T"), record.displacement.expect("u"))))
        .collect();
    let (mut errors, mut scale) = ([0.0_f64; 2], 0.0_f64);
    for (n, tag) in mesh.node_tags().iter().enumerate() {
        let (t, u) = reference[tag];
        errors[0] = errors[0].max((temperature[n] - t).abs() / (GRADIENT * 0.1));
        errors[1] = errors[1].max(length(difference(result.0.values[n], u)));
        scale = scale.max(length(u));
    }
    let errors = [errors[0], errors[1] / scale];
    println!("{CASE}: difference to CalculiX {}", short(&errors));
    assert!(errors.iter().all(|&e| e <= 1e-4), "{errors:?}");
}

// Constrained bodies.

/// Nothing moves if the forces of the supports, faces and volume balance the stress `σ = -B θ` with `B = D A`. With `θ = θ₀ + g·x` this needs the
/// volume force `b = -div σ = B g` and the traction `σ n` on every face that is not held.
///
/// The stress at the four points shows the interpolation in every element: linear elements have their mean temperature there. The load vector must be
/// exact, too, because the temperature is linear and the strains of all shape functions are at most linear.
///
/// Each end carries the integral of `σ n`, its area times the value at its centre.
#[test]
fn held_bodies_have_the_stress_of_the_suppressed_expansion() {
    const START: f64 = 40.0;
    let volume = SIZE.iter().product::<f64>();
    let faces = ["x0", "x1", "y0", "y1", "z0", "z1"];
    for (material_name, material) in materials() {
        for (name, coefficients) in coefficients() {
            let modulus = material.stress(coefficients.tensor());
            let scale = stress_scale(&material, &coefficients, START);
            for degree in DEGREES {
                let mesh = Mesh::new(block(degree, SIZE, CELLS, 0.15)).expect("valid mesh");
                for (slope, held) in [([0.0; 3], 6), ([200.0, -300.0, 150.0], 6), ([200.0, -300.0, 150.0], 2)]
                {
                    let case =
                        format!("{material_name}, {name}, {degree:?}, slope {slope:?}, {held} faces held");
                    let stress = |x: Vector| modulus.map(|row| scaled(-START - dot(slope, x), row));
                    let normal = |face: usize| scaled([-1.0, 1.0][face % 2], IDENTITY[face / 2]);
                    let tractions: [_; 6] =
                        std::array::from_fn(|i| move |x: Vector| apply(stress(x), normal(i)));
                    let volume_force = apply(modulus, slope);
                    let loads = ElasticLoads {
                        tractions: (held..6)
                            .map(|i| (faces[i].to_owned(), VectorValue::Function(&tractions[i])))
                            .collect(),
                        body_forces: named([("body", VectorValue::Uniform(volume_force))]),
                        ..Default::default()
                    };
                    let supports = faces[..held].iter().map(|&name| (name, Support::fixed()));
                    let model = model(&material, &coefficients, supports);
                    let temperature = at_nodes(&mesh, |x| STRESS_FREE + START + dot(slope, x));
                    let force = scale * SIZE[0] * SIZE[1];
                    let (found, stresses) = solve(&mesh, &model, &loads, &temperature, force, &case);

                    let moved =
                        largest(found.values.iter().copied()) / (coefficients.largest() * START * SIZE[0]);
                    let mut error = 0.0_f64;
                    for (found, points) in stresses.iter().zip(stress_points(&mesh)) {
                        // The four points are symmetric about the centroid.
                        let centroid = scaled(0.25, sum(points));
                        for (found, point) in found.iter().zip(points) {
                            let x = if degree == Degree::Linear { centroid } else { point };
                            let exact = voigt(stress(x));
                            error = found.iter().zip(exact).fold(error, |max, (a, b)| max.max((a - b).abs()));
                        }
                    }
                    println!("{case}: displacement {moved:.1e} α ΔT L, stress {:.1e} E α ΔT", error / scale);
                    assert!(moved <= SOLVER_PRECISION, "{case}: displacement {moved:e} α ΔT L");
                    assert!(error <= SOLVER_PRECISION * scale, "{case}: stress error {error:e} Pa");

                    let supports = &found.forces.supports;
                    if held == 2 {
                        for (i, name) in faces[..2].iter().enumerate() {
                            let centre = [i as f64 * SIZE[0], 0.5 * SIZE[1], 0.5 * SIZE[2]];
                            let expected = scaled(SIZE[1] * SIZE[2], tractions[i](centre));
                            assert_force(supports[*name], expected, force, &format!("{case}: {name}"));
                        }
                    } else {
                        // Faces that share an edge share its forces, so only the sum is known.
                        let total = sum(supports.values().copied());
                        assert_force(total, scaled(-volume, volume_force), force, &case);
                    }
                }
            }
        }
    }
}

/// Bar of two materials in a rigid channel: one end at x = 0, the joint at `JOINT`, the other end at `LENGTH`. Each part has its own constants, its own
/// stress-free temperature and a uniform temperature.
const JOINT: f64 = 0.05;
const LENGTH: f64 = 0.12;
const SECTION: [f64; 2] = [0.05, 0.04];

#[derive(Debug, Clone, Copy)]
struct Part {
    young: f64,
    poisson: f64,
    expansion: f64,
    stress_free: f64,
    temperature: f64,
}

/// Cold and hot relative to their stress-free temperatures. Their products of stiffness and expansion differ.
const PARTS: [Part; 2] = [
    Part { young: 200e9, poisson: 0.3, expansion: 12e-6, stress_free: 300.0, temperature: 330.0 },
    Part { young: 11e9, poisson: 0.34, expansion: 30e-6, stress_free: 420.0, temperature: 330.0 },
];

/// Checks the bar with the given parts. The channel allows only the strain ε along x, uniform in each part, with
///
/// ```text
/// σ_x = M ε - β θ,   σ_y = σ_z = Λ ε - β θ,   M = E (1 - ν) / ((1 + ν) (1 - 2 ν)),   Λ = ν M / (1 - ν),   β = E α / (1 - 2 ν) .
/// ```
///
/// `σ_x` is the same in both parts, and the strains add up to no change of length: `Σ L_i (σ_x + β_i θ_i) / M_i = 0`. Linear elements contain
/// this displacement.
fn check_bar(mesh: &Mesh, parts: [Part; 2], case: &str) {
    const NAMES: [&str; 2] = ["lower", "upper"];
    let lengths = [JOINT, LENGTH - JOINT];
    // M, Λ and β θ.
    let moduli = parts.map(|p| {
        let m = p.young * (1.0 - p.poisson) / ((1.0 + p.poisson) * (1.0 - 2.0 * p.poisson));
        let thermal = p.young * p.expansion / (1.0 - 2.0 * p.poisson) * (p.temperature - p.stress_free);
        [m, m * p.poisson / (1.0 - p.poisson), thermal]
    });
    let weighted = |value: fn([f64; 3]) -> f64| -> f64 {
        moduli.iter().zip(lengths).map(|(&m, l)| l * value(m) / m[0]).sum()
    };
    let axial = -weighted(|m| m[2]) / weighted(|_| 1.0);
    let strains = moduli.map(|[m, _, thermal]| (axial + thermal) / m);
    let lateral = [0, 1].map(|i| moduli[i][1] * strains[i] - moduli[i][2]);

    let [x, y, z] = IDENTITY;
    let named_parts = |i: usize| (NAMES[i], parts[i]);
    let model = ElasticModel {
        elasticities: named(
            [0, 1]
                .map(named_parts)
                .map(|(name, p)| (name, Material::isotropic(p.young, p.poisson).elasticity())),
        ),
        expansions: named(
            [0, 1]
                .map(named_parts)
                .map(|(name, p)| (name, Expansion::isotropic(p.expansion).expect("finite"))),
        ),
        stress_free_temperatures: named([0, 1].map(named_parts).map(|(name, p)| (name, p.stress_free))),
        supports: named(
            [("x0", x), ("x1", x), ("y0", y), ("y1", y), ("z0", z), ("z1", z)]
                .map(|(name, d)| (name, along(&[d]))),
        ),
        ..Default::default()
    };
    // The sides of a split joint have their own nodes, and elsewhere both parts have the same temperature.
    let mut temperature = vec![f64::NAN; mesh.nodes().len()];
    for e in 0..mesh.elements().len() {
        let part = parts[mesh.element_regions()[e]];
        mesh.elements().nodes(e).iter().for_each(|&n| temperature[n] = part.temperature);
    }
    let stress = moduli.iter().fold(0.0, |max: f64, m| max.max(m[2].abs()));
    let area = SECTION[0] * SECTION[1];
    let (found, stresses) = solve(mesh, &model, &ElasticLoads::default(), &temperature, stress * area, case);

    let exact = |x: Vector| {
        let (first, second) = (x[0].min(JOINT), (x[0] - JOINT).max(0.0));
        [strains[0] * first + strains[1] * second, 0.0, 0.0]
    };
    let displacement = displacement_error(mesh, &found.values, &exact);
    let error = stresses.iter().zip(mesh.element_regions()).fold(0.0, |max: f64, (found, &region)| {
        let expected = [axial, lateral[region], lateral[region], 0.0, 0.0, 0.0];
        found.iter().flat_map(|s| s.iter().zip(expected)).fold(max, |max, (a, b)| max.max((a - b).abs()))
    });
    println!("{case}: displacement {displacement:.1e}, stress {:.1e}", error / stress);
    assert!(displacement <= SOLVER_PRECISION, "{case}: displacement error {displacement:e}");
    assert!(error <= SOLVER_PRECISION * stress, "{case}: stress error {error:e} of {stress:e} Pa");

    // Supports push with σ n.
    let side: f64 = lateral.iter().zip(lengths).map(|(s, l)| s * l).sum();
    let forces = [axial * area, side * SECTION[1], side * SECTION[0]];
    for (i, name) in ["x0", "x1", "y0", "y1", "z0", "z1"].into_iter().enumerate() {
        let expected = scaled([-1.0, 1.0][i % 2] * forces[i / 2], IDENTITY[i / 2]);
        assert_force(found.forces.supports[name], expected, stress * area, &format!("{case}: {name}"));
    }
}

/// The bar with distorted elements and a flat joint.
fn bar(degree: Degree) -> MeshData {
    let planes: [&[f64]; 3] =
        [&[0.0, 0.02, JOINT, 0.08, LENGTH], &[0.0, 0.02, SECTION[0]], &[0.0, 0.015, SECTION[1]]];
    let data = distorted_grid(degree, planes, 0.15, &[JOINT]);
    divide(data, ["lower", "upper"], "joint", |x| x[0] > JOINT)
}

/// The temperature is the same everywhere, but one part is warmer and the other colder than its stress-free temperature.
#[test]
fn every_region_has_its_own_stress_free_temperature() {
    for degree in DEGREES {
        let mesh = Mesh::new(bar(degree)).expect("valid mesh");
        check_bar(&mesh, PARTS, &format!("{degree:?}, 300 K and 420 K"));
        // Only the stress-free temperature differs.
        let same = [PARTS[0], Part { stress_free: 360.0, ..PARTS[0] }];
        check_bar(&mesh, same, &format!("{degree:?}, equal materials"));
    }
}

// Joints with a jump of temperature.

/// The sides of a split joint move together, but each has its own temperature. An exchange of the sides, or a mean value, would change the
/// strain of the elements at the joint.
#[test]
fn sides_of_a_joint_expand_with_their_own_temperature() {
    let parts = [Part { temperature: 385.0, ..PARTS[0] }, Part { temperature: 310.0, ..PARTS[1] }];
    for degree in DEGREES {
        let mesh = Mesh::new(bar(degree)).expect("valid mesh").split(&["joint"]).expect("internal surface");
        check_bar(&mesh, parts, &format!("{degree:?}, jump of 75 K"));
    }
}

/// Two bonded parts with a resistance between them stay free of stress if the thermal strain is the same linear function in both, although the temperature
/// jumps. With the flux q, `α θ` has the slope `-α_i q / k_i` in part i, so the ratio `α / k` must be the same. The stress-free temperature of
/// the second part follows from `α₁ θ₁ = α₂ θ₂` at the joint. The stiffnesses may differ.
///
/// The temperature comes from conduction with `q = (T_hot - T_cold) / (a / k₁ + 1 / h_c + (L - a) / k₂)`.
#[test]
fn a_joint_with_a_temperature_jump_can_stay_free_of_stress() {
    const ENDS: [f64; 2] = [390.0, 310.0];
    const CONDUCTIVITIES: [f64; 2] = [160.0, 80.0];
    const EXPANSIONS: [f64; 2] = [24e-6, 12e-6];
    const CONDUCTANCE: f64 = 2000.0;
    let mut data = bar(Degree::Quadratic);
    let size = [LENGTH, SECTION[0], SECTION[1]];
    add_node(&mut data, "origin", [0.0; 3]);
    add_node(&mut data, "corner_x", [size[0], 0.0, 0.0]);
    add_node(&mut data, "corner_y", [0.0, size[1], 0.0]);
    let mesh = Mesh::new(data).expect("valid mesh").split(&["joint"]).expect("internal surface");

    let conductivity = |i: usize| Conductivity::isotropic(CONDUCTIVITIES[i]).expect("positive");
    let conduction = ConductionModel {
        conductivities: named([("lower", conductivity(0)), ("upper", conductivity(1))]),
        conductances: named([("joint", CONDUCTANCE)]),
        prescribed: ["x0".to_owned(), "x1".to_owned()].into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: named([("x0", Value::Uniform(ENDS[0])), ("x1", Value::Uniform(ENDS[1]))]),
        ..Default::default()
    };
    let conduction = SteadyConduction::new(&mesh, &conduction, &SparseCholesky).expect("valid model");
    let temperature = conduction.solve(&loads).expect("valid loads").values;

    let resistance = JOINT / CONDUCTIVITIES[0] + 1.0 / CONDUCTANCE + (LENGTH - JOINT) / CONDUCTIVITIES[1];
    let flux = (ENDS[0] - ENDS[1]) / resistance;
    let before = ENDS[0] - flux * JOINT / CONDUCTIVITIES[0];
    let after = before - flux / CONDUCTANCE;
    assert!(before - after > 20.0, "a large jump of {} K", before - after);
    let strain = EXPANSIONS[0] * (before - STRESS_FREE);
    let second = after - strain / EXPANSIONS[1];
    assert!(second > 0.0, "{second} K");

    let model = ElasticModel {
        elasticities: named([
            ("lower", Material::isotropic(70e9, 0.33).elasticity()),
            ("upper", Material::orthotropic(material_axes()).elasticity()),
        ]),
        expansions: named(
            [0, 1].map(|i| (["lower", "upper"][i], Expansion::isotropic(EXPANSIONS[i]).expect("finite"))),
        ),
        stress_free_temperatures: named([("lower", STRESS_FREE), ("upper", second)]),
        supports: named(free_supports()),
        ..Default::default()
    };
    // The expansion of both parts as a body with the coefficient of the first.
    let slope = [-flux / CONDUCTIVITIES[0], 0.0, 0.0];
    let first = Coefficients { values: [EXPANSIONS[0]; 3], axes: IDENTITY }.tensor();
    let exact = on_corners(|x| free_expansion(first, ENDS[0] - STRESS_FREE, slope, x), size);
    let stress = 70e9 * EXPANSIONS[0] * (ENDS[0] - STRESS_FREE);
    let case = "joint with a resistance";
    let area = SECTION[0] * SECTION[1];
    let result = solve(&mesh, &model, &ElasticLoads::default(), &temperature, stress * area, case);
    assert_free(&mesh, &result, &exact, stress, area, case);
}

// Curved temperature fields.

/// Manufactured temperature difference `θ = θ₀ + Θ sin(a₁ x + φ₁) sin(a₂ y + φ₂) sin(a₃ z + φ₃)`, together with the displacement of [`manufactured`].
///
/// The stress is `σ = σ_u - B θ` with the stress `σ_u` of the displacement and `B = D A`, so the volume force is `b = b_u + B ∇θ`. With
/// `α Θ` = 1.4e-3, the thermal strain is about three times as large as the strain of the displacement.
mod curved {
    use super::Vector;

    pub const START: f64 = 10.0;
    const AMPLITUDE: f64 = 60.0;
    const WAVE: Vector = [14.0, 11.0, 17.0];
    const PHASE: Vector = [0.5, -0.4, 1.2];

    fn waves(x: Vector) -> [(f64, f64); 3] {
        std::array::from_fn(|d| (WAVE[d] * x[d] + PHASE[d]).sin_cos())
    }

    pub fn difference(x: Vector) -> f64 {
        START + waves(x).iter().fold(AMPLITUDE, |product, (sin, _)| product * sin)
    }

    pub fn gradient(x: Vector) -> Vector {
        let waves = waves(x);
        std::array::from_fn(|axis| {
            let factor = |d: usize| if d == axis { WAVE[d] * waves[d].1 } else { waves[d].0 };
            AMPLITUDE * factor(0) * factor(1) * factor(2)
        })
    }
}

fn curved_stress(material: &Material, modulus: Tensor, x: Vector) -> Tensor {
    let (mechanical, thermal) = (manufactured::stress(material, x), curved::difference(x));
    tensor(|i, j| mechanical[i][j] - thermal * modulus[i][j])
}

fn curved_force(material: &Material, modulus: Tensor, x: Vector) -> Vector {
    sum([manufactured::body_force(material, x), apply(modulus, curved::gradient(x))])
}

/// Checks the observed orders on the finest pair of distorted meshes, for the displacement in L2 and for the root mean square of the stress error at the
/// stress points. Four faces are fixed, the others have a traction.
///
/// A separate program without common code gives the orders 3.08 and 3.11 for the displacement of quadratic elements on the finest pair, and 2.07 and 1.95
/// for the stress. For linear elements these are 1.95 and 1.94, and 1.00 and 1.00. If quadratic elements take the temperature of their corners only, the
/// orders of the displacement fall to 1.92 and 1.86, and its error is about 45 times as large.
fn assert_orders(degree: Degree, order: f64, cells: [usize; 3]) {
    let volume = SIZE.iter().product::<f64>();
    for ((name, material), (_, coefficients)) in materials().into_iter().zip(coefficients()) {
        let modulus = material.stress(coefficients.tensor());
        let stress = |x: Vector| curved_stress(&material, modulus, x);
        let body_force = |x: Vector| curved_force(&material, modulus, x);
        let tractions = [1, 2].map(|axis| {
            let sign = [0.0, 1.0, -1.0][axis];
            move |x: Vector| scaled(sign, stress(x).map(|row| row[axis]))
        });
        let held = ["x0", "x1", "y0", "z1"];
        let loads = ElasticLoads {
            displacements: named(held.map(|name| (name, VectorValue::Function(&manufactured::displacement)))),
            tractions: named([
                ("y1", VectorValue::Function(&tractions[0])),
                ("z0", VectorValue::Function(&tractions[1])),
            ]),
            body_forces: named([("body", VectorValue::Function(&body_force))]),
            ..Default::default()
        };
        let model = model(&material, &coefficients, held.map(|name| (name, Support::fixed())));
        let errors = cells.map(|n| {
            let mesh = Mesh::new(block(degree, SIZE, [n; 3], 0.15)).expect("valid mesh");
            let temperature = at_nodes(&mesh, |x| STRESS_FREE + curved::difference(x));
            let force = stress_scale(&material, &coefficients, 70.0) * SIZE[0] * SIZE[1];
            let case = format!("{name}, {degree:?}, {n} cells");
            let (found, stresses) = solve(&mesh, &model, &loads, &temperature, force, &case);
            let squares = (0..3).map(|d| {
                let component: Vec<_> = found.values.iter().map(|u| u[d]).collect();
                l2_error(&mesh, &component, |x| manufactured::displacement(x)[d]).powi(2)
            });
            let displacement = (squares.sum::<f64>() / volume).sqrt() / manufactured::size();
            [displacement, root_mean_square(&mesh, &stresses, &stress)]
        });
        for (i, (quantity, order)) in
            [("displacement", order), ("stress", order - 1.0)].into_iter().enumerate()
        {
            let orders = [1, 2].map(|m| {
                (errors[m - 1][i] / errors[m][i]).ln() / (cells[m] as f64 / cells[m - 1] as f64).ln()
            });
            let case = format!("{name}, {degree:?}, {quantity}");
            println!("{case}: errors {}, orders {orders:.3?}", short(&errors.map(|e| e[i])));
            assert!((orders[1] - order).abs() < 0.15, "{case}: orders {orders:?}");
        }
    }
}

/// Root mean square error of all six components at the stress points, relative to that of the exact stress.
fn root_mean_square(mesh: &Mesh, stresses: &Stresses, exact: TensorField<'_>) -> f64 {
    let (mut error, mut scale) = (0.0, 0.0);
    for (found, points) in stresses.iter().zip(stress_points(mesh)) {
        for (found, x) in found.iter().zip(points) {
            for (found, exact) in found.iter().zip(voigt(exact(x))) {
                error += (found - exact).powi(2);
                scale += exact * exact;
            }
        }
    }
    (error / scale).sqrt()
}

#[test]
fn linear_elements_converge_with_order_two() {
    assert_orders(Degree::Linear, 2.0, [4, 8, 16]);
}

/// This needs the temperature of the mid-edge nodes.
#[test]
fn quadratic_elements_converge_with_order_three() {
    assert_orders(Degree::Quadratic, 3.0, [2, 4, 8]);
}

#[test]
#[ignore = "slow: factorizes 47 000 unknowns twice"]
fn orders_hold_under_further_refinement() {
    assert_orders(Degree::Quadratic, 3.0, [3, 6, 12]);
}

/// Compares the exact solutions with the equations by central differences: `σ = D (ε - A θ)` and `div σ + b = 0`. The error of a step δ is about
/// `(a δ)² / 6` = 1e-9 for waves of number a, see `elastic.rs`. Needs nothing from the library.
#[test]
fn exact_solutions_satisfy_the_equations_of_thermo_elasticity() {
    const STEP: f64 = 3.5e-6;
    let check = |case: &str,
                 material: &Material,
                 coefficients: &Coefficients,
                 displacement: VectorField<'_>,
                 temperature: &dyn Fn(Vector) -> f64,
                 stress: TensorField<'_>,
                 body_force: VectorField<'_>| {
        let scale = stress_scale(material, coefficients, 70.0);
        let a = coefficients.tensor();
        for i in 0..64 {
            let x: Vector = std::array::from_fn(|d| SIZE[d] * ((i >> (2 * d)) % 4) as f64 / 3.0);
            let shifted = |d: usize, step: f64| -> Vector {
                std::array::from_fn(|e| if e == d { x[e] + step } else { x[e] })
            };
            let slopes = [0, 1, 2].map(|d| {
                let change = difference(displacement(shifted(d, STEP)), displacement(shifted(d, -STEP)));
                scaled(0.5 / STEP, change)
            });
            let strain = symmetric(transposed(slopes));
            let elastic = tensor(|i, j| strain[i][j] - a[i][j] * temperature(x));
            let hooke = material.stress(elastic);
            let divergence = sum([0, 1, 2].map(|d| {
                let [after, before] = [STEP, -STEP].map(|step| stress(shifted(d, step)));
                scaled(0.5 / STEP, difference(after[d], before[d]))
            }));
            let errors = [
                largest((0..3).map(|r| difference(hooke[r], stress(x)[r]))) / scale,
                length(sum([divergence, body_force(x)])) * SIZE[0] / scale,
            ];
            assert!(errors.iter().all(|&e| e < 1e-7), "{case} at {x:?}: {errors:?}");
        }
    };
    for (material_name, material) in materials() {
        for (name, coefficients) in coefficients() {
            let case = format!("{material_name}, {name}");
            let (a, slope) = (coefficients.tensor(), [200.0, -300.0, 150.0]);
            let free = on_corners(|x| free_expansion(a, 40.0, slope, x), SIZE);
            let corners = [free([0.0; 3]), free([SIZE[0], 0.0, 0.0]), free([0.0, SIZE[1], 0.0])];
            assert_eq!(corners[0], [0.0; 3]);
            let held = [corners[1][1], corners[1][2], corners[2][2]];
            assert!(held.iter().all(|u| u.abs() < 1e-18), "{case}: {held:?} m at the supports");
            let none: VectorField<'_> = &|_| [0.0; 3];
            check(
                &case,
                &material,
                &coefficients,
                &free,
                &|x| 40.0 + dot(slope, x),
                &|_| [[0.0; 3]; 3],
                none,
            );
            let modulus = material.stress(a);
            check(
                &format!("{case}, manufactured"),
                &material,
                &coefficients,
                &manufactured::displacement,
                &curved::difference,
                &|x| curved_stress(&material, modulus, x),
                &|x| curved_force(&material, modulus, x),
            );
        }
    }
    let steel = Material::isotropic(CYLINDER_YOUNG, CYLINDER_POISSON);
    let expansion = Coefficients { values: [CYLINDER_EXPANSION; 3], axes: IDENTITY };
    // The block of the points lies between the radii 60 mm and 100 mm.
    let inside = |x: Vector| [0.06 + 0.3 * x[0], 0.25 * x[1], x[2]];
    for i in 0..27 {
        let x = inside(std::array::from_fn(|d| SIZE[d] * (i / 3_usize.pow(d as u32) % 3) as f64 / 2.0));
        let gradient = transposed([0, 1, 2].map(|d| {
            let at = |step: f64| cylinder(std::array::from_fn(|e| if e == d { x[e] + step } else { x[e] }));
            scaled(0.5 / STEP, difference(at(STEP).displacement, at(-STEP).displacement))
        }));
        let exact = cylinder(x);
        let strain = symmetric(gradient);
        let theta = expansion.tensor().map(|row| scaled(exact.temperature - STRESS_FREE, row));
        let hooke = steel.stress(tensor(|i, j| strain[i][j] - theta[i][j]));
        let divergence = sum([0, 1, 2].map(|d| {
            let at = |step: f64| cylinder(std::array::from_fn(|e| if e == d { x[e] + step } else { x[e] }));
            scaled(0.5 / STEP, difference(at(STEP).stress[d], at(-STEP).stress[d]))
        }));
        let scale = cylinder_scale();
        let error = largest((0..3).map(|r| difference(hooke[r], exact.stress[r]))) / scale;
        assert!(error < 1e-7, "cylinder at {x:?}: Hooke's law {error:e}");
        let error = length(divergence) * CYLINDER_RADII[0] / scale;
        assert!(error < 1e-7, "cylinder at {x:?}: equilibrium {error:e}");
    }
}

// Bimetallic strip.

/// Thickness in m, Young's modulus and expansion of the lower and the upper layer: steel and aluminium. Both have the same Poisson's ratio.
const LAYERS: [(f64, f64, f64); 2] = [(1e-3, 200e9, 12e-6), (2e-3, 70e9, 23e-6)];
const POISSON: f64 = 0.3;
const HEATING: f64 = 60.0;
const WIDTH: f64 = 5e-3;

/// Curvature after Timoshenko, as given in the book chapter "Benchmarks". The layer with the larger expansion lies outside.
fn timoshenko() -> f64 {
    let [(t1, e1, a1), (t2, e2, a2)] = LAYERS;
    let (m, n, h) = (t1 / t2, e1 / e2, t1 + t2);
    let sum = (1.0 + m).powi(2);
    6.0 * (a2 - a1) * HEATING * sum / (h * (3.0 * sum + (1.0 + m * n) * (m * m + 1.0 / (m * n))))
}

/// Solves for a heated strip with `cells` along its `length`, which is supported without force, or also held sideways on both sides.
fn strip(length: f64, cells: usize, is_confined: bool) -> (Mesh, Displacement) {
    let planes = [(length, cells), (WIDTH, 2)]
        .map(|(size, n)| (0..=n).map(|i| size * i as f64 / n as f64).collect::<Vec<_>>());
    let joint = LAYERS[0].0;
    let data = grid(Degree::Quadratic, [&planes[0], &planes[1], &[0.0, joint, 2.0 * joint, 3.0 * joint]]);
    let mut data = divide(data, ["lower", "upper"], "joint", |x| x[2] > joint);
    add_node(&mut data, "origin", [0.0; 3]);
    add_node(&mut data, "corner_x", [length, 0.0, 0.0]);
    add_node(&mut data, "corner_y", [0.0, WIDTH, 0.0]);
    let mesh = Mesh::new(data).expect("valid mesh");
    let [x, y, z] = IDENTITY;
    let supports = if is_confined {
        named([
            ("origin", along(&[x, z])),
            ("corner_x", along(&[z])),
            ("y0", along(&[y])),
            ("y1", along(&[y])),
        ])
    } else {
        named(free_supports())
    };
    let names = ["lower", "upper"];
    let layers = [0, 1].map(|i| (names[i], LAYERS[i]));
    let model = ElasticModel {
        elasticities: named(layers.map(|(name, l)| (name, Material::isotropic(l.1, POISSON).elasticity()))),
        expansions: named(layers.map(|(name, l)| (name, Expansion::isotropic(l.2).expect("finite")))),
        stress_free_temperatures: named(names.map(|name| (name, STRESS_FREE))),
        supports,
        ..Default::default()
    };
    let temperature = vec![STRESS_FREE + HEATING; mesh.nodes().len()];
    let scale = LAYERS[1].1 * LAYERS[1].2 * HEATING * length * WIDTH;
    let case = format!("strip of {cells} cells");
    let (found, _) = solve(&mesh, &model, &ElasticLoads::default(), &temperature, scale, &case);
    (mesh, found)
}

/// Curvature at mid-length of a strip 20 times as long as thick, from the deflection at three points 8 mm apart, more than seven times the thickness away from the
/// ends, whose effect extends over about one thickness.
///
/// Away from the ends, the deflection is a parabola, and Timoshenko's curvature is exact in three dimensions, too, whatever the width: by the theorem of Betti,
/// the curvature times a bending moment M is the thermal strain weighted with the stress of M. If both layers have the same Poisson's ratio, this stress is
/// uniaxial and that of beam theory, because both layers contract sideways by the same amount. Without lateral strain, the stress of M is plane strain with
/// `E / (1 - ν²)`, and the free strain along the strip is `(1 + ν) α ΔT`, which multiplies the curvature by `1 + ν`.
///
/// A separate program gives both values with a deviation below 1e-6 for this mesh, and the limit for both is 0.5 %.
#[test]
fn bimetallic_strip_bends_like_timoshenkos() {
    const LONG: f64 = 0.06;
    const REACH: f64 = 0.008;
    let curvatures = [false, true].map(|is_confined| {
        let (mesh, found) = strip(LONG, 30, is_confined);
        let [before, middle, after] = [-REACH, 0.0, REACH]
            .map(|d| found.values[node_at(mesh.nodes(), [0.5 * LONG + d, 0.5 * WIDTH, 0.0])][2]);
        // The strip is convex upwards.
        -(before - 2.0 * middle + after) / (REACH * REACH)
    });
    let theory = timoshenko();
    let [free, confined] = curvatures.map(|c| c / theory);
    println!("curvature / Timoshenko's {theory:.5} 1/m: {free:.6}, without lateral strain {confined:.6}");
    assert!((free - 1.0).abs() <= 5e-3, "{free}");
    assert!((confined / (1.0 + POISSON) - 1.0).abs() <= 5e-3, "{confined}");
}

/// The theorem of Betti also holds for a whole strip, with its ends. The stress `σ_x = E_i (z - z₀)` with the distance from the neutral axis is that of a
/// bending moment and loads only the ends. The strain along x of a strip that is convex upwards is `κ (z - z₀)` plus a constant, so that
///
/// ```text
/// ∫ σ_x u_x dA (x = L) - ∫ σ_x u_x dA (x = 0) = ∫ σ_x α ΔT dV = κ L W ∫ E_i (z - z₀)² dz
/// ```
///
/// with Timoshenko's curvature κ: the last equality is the balance of moments in beam theory. Without lateral strain, κ is larger by the factor
/// `1 + ν`. The displacement that belongs to this stress is quadratic and in the finite element space. The same identity therefore holds for the finite
/// element solution on any mesh whose faces lie in the joint, up to rounding, even for a short strip.
#[test]
fn ends_of_a_strip_turn_by_timoshenkos_angle() {
    const SHORT: f64 = 0.015;
    let [(t1, e1, _), (t2, e2, _)] = LAYERS;
    let axis = (0.5 * e1 * t1 * t1 + e2 * t2 * (t1 + 0.5 * t2)) / (e1 * t1 + e2 * t2);
    let cube = |z: f64| (z - axis).powi(3) / 3.0;
    let stiffness = WIDTH * (e1 * (cube(t1) - cube(0.0)) + e2 * (cube(t1 + t2) - cube(t1)));
    for (is_confined, expected) in [(false, timoshenko()), (true, (1.0 + POISSON) * timoshenko())] {
        let (mesh, found) = strip(SHORT, 5, is_confined);
        let moment = |end: &str| -> f64 {
            let facets = mesh.surface(end).expect("surface").facets().iter();
            facets
                .map(|facet| {
                    let nodes: Vec<_> = mesh.face_nodes(facet.face).collect();
                    let z = |n: usize| mesh.nodes()[n][2];
                    let young =
                        if nodes[..3].iter().map(|&n| z(n)).sum::<f64>() < 3.0 * t1 { e1 } else { e2 };
                    let [a, b, c] = [0, 1, 2].map(|i| mesh.nodes()[nodes[i]]);
                    let doubled = ((b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])).abs();
                    // Degree 3, within the reach of this rule.
                    TRI_7
                        .points
                        .iter()
                        .map(|point| {
                            let shape = Tri6::values(point.xi);
                            let at = |value: &dyn Fn(usize) -> f64| -> f64 {
                                shape.iter().zip(&nodes).map(|(share, &n)| share * value(n)).sum()
                            };
                            point.weight * doubled * young * (at(&z) - axis) * at(&|n| found.values[n][0])
                        })
                        .sum::<f64>()
                })
                .sum()
        };
        let curvature = (moment("x1") - moment("x0")) / (stiffness * SHORT);
        let error = curvature / expected - 1.0;
        println!("short strip, confined {is_confined}: deviation {error:.1e}");
        assert!(error.abs() <= SOLVER_PRECISION, "confined {is_confined}: {error:e}");
    }
}

// Hollow cylinder.

const CYLINDER_RADII: [f64; 2] = [0.05, 0.1];
const CYLINDER_TEMPERATURES: [f64; 2] = [400.0, 300.0];
const CYLINDER_YOUNG: f64 = 200e9;
const CYLINDER_POISSON: f64 = 0.3;
const CYLINDER_EXPANSION: f64 = 12e-6;

/// `E α ΔT` in Pa.
fn cylinder_scale() -> f64 {
    CYLINDER_YOUNG * CYLINDER_EXPANSION * (CYLINDER_TEMPERATURES[0] - CYLINDER_TEMPERATURES[1])
}

struct Cylinder {
    temperature: f64,
    displacement: Vector,
    stress: Tensor,
    hoop: f64,
}

/// Long hollow cylinder with the temperature `T = T_b + ΔT ln(b/r) / ln(b/a)`, far from its free ends. With `λ = ln(b/a)`, `c = a² / (b² - a²)` and
/// `K = E α ΔT / (2 (1 - ν) λ)`,
///
/// ```text
/// σ_r = K (-ln(b/r) - c (1 - b²/r²) λ),   σ_θ = K (1 - ln(b/r) - c (1 + b²/r²) λ),   σ_z = σ_r + σ_θ .
/// ```
///
/// Both surfaces and the cross-section are free of force. The axial strain is uniform and equals the mean of `α θ` over the cross-section, where the mean of
/// `ln(b/r)` is `1/2 - c λ`. The radial displacement is r times the hoop strain.
fn cylinder(x: Vector) -> Cylinder {
    let [a, b] = CYLINDER_RADII;
    let [inner, outer] = CYLINDER_TEMPERATURES;
    let (e, nu, alpha) = (CYLINDER_YOUNG, CYLINDER_POISSON, CYLINDER_EXPANSION);
    let r = x[0].hypot(x[1]);
    let (whole, part) = ((b / a).ln(), (b / r).ln());
    let share = a * a / (b * b - a * a);
    let factor = cylinder_scale() / (2.0 * (1.0 - nu) * whole);
    let radial = factor * (-part - share * (1.0 - (b / r).powi(2)) * whole);
    let hoop = factor * (1.0 - part - share * (1.0 + (b / r).powi(2)) * whole);
    let axial = radial + hoop;
    let temperature = outer + (inner - outer) * part / whole;
    let mean = outer + (inner - outer) * (0.5 / whole - share);
    let hoop_strain = alpha * (temperature - STRESS_FREE) + (hoop - nu * (radial + axial)) / e;
    let axes = [[x[0] / r, -x[1] / r, 0.0], [x[1] / r, x[0] / r, 0.0], [0.0, 0.0, 1.0]];
    Cylinder {
        temperature,
        displacement: [x[0] * hoop_strain, x[1] * hoop_strain, alpha * (mean - STRESS_FREE) * x[2]],
        stress: turned(axes, [[radial, 0.0, 0.0], [0.0, hoop, 0.0], [0.0, 0.0, axial]]),
        hoop,
    }
}

/// From conduction to stress. A slice of a quarter of the cylinder has symmetry conditions on its cuts, and its ends move apart by the exact axial strain, so that it
/// behaves like the middle of a long cylinder.
///
/// The hoop stress varies most at the inner radius, where its second derivative is `s = K (1 + 6 c λ b²/a²) / a²` = 6.7 `E α ΔT / a²`. For elements of
/// height h, a linear function is wrong by `s h² / 8` between two points at this distance. Extrapolating a parabola linearly from the four stress points of an element to
/// a corner adds at most `0.18 s h²`, the value for an element with one corner at the surface. These are the limits for the
/// stress points and for the mean at the nodes of both surfaces, where the values are -0.8743 and +0.5543 `E α ΔT`. A separate program gives 0.27 % and 0.26 % of
/// `E α ΔT` on the finer mesh, with limits of 0.59 % and 0.84 %, and the orders 1.9 and 2.9 for stress and displacement.
#[test]
fn hollow_cylinder_with_radial_heat_flow() {
    let [a, b] = CYLINDER_RADII;
    let scale = cylinder_scale();
    for (radius, expected) in [(a, -0.8743), (b, 0.5543)] {
        let hoop = cylinder([radius, 0.0, 0.0]).hoop / scale;
        assert!((hoop - expected).abs() < 5e-5, "the values in the book: {hoop} and {expected}");
    }
    let (whole, share) = ((b / a).ln(), a * a / (b * b - a * a));
    let bend =
        (1.0 + 6.0 * share * whole * (b / a).powi(2)) / (2.0 * (1.0 - CYLINDER_POISSON) * whole * a * a);

    let cells = [6, 12];
    let errors = cells.map(|n| {
        let size = (b - a) / n as f64;
        let mesh = Mesh::new(hollow_cylinder(Degree::Quadratic, CYLINDER_RADII, 2.0 * size, [n, n, 1]))
            .expect("valid mesh");
        let conduction = ConductionModel {
            conductivities: named([("body", Conductivity::isotropic(16.0).expect("positive"))]),
            prescribed: ["inner".to_owned(), "outer".to_owned()].into(),
            ..Default::default()
        };
        let [inner, outer] = CYLINDER_TEMPERATURES.map(Value::Uniform);
        let loads =
            ThermalLoads { temperatures: named([("inner", inner), ("outer", outer)]), ..Default::default() };
        let conduction = SteadyConduction::new(&mesh, &conduction, &SparseCholesky).expect("valid model");
        let temperature = conduction.solve(&loads).expect("valid loads").values;

        let steel = Material::isotropic(CYLINDER_YOUNG, CYLINDER_POISSON);
        let coefficients = Coefficients { values: [CYLINDER_EXPANSION; 3], axes: IDENTITY };
        let [x, y, z] = IDENTITY;
        let supports = [("x0", x), ("y0", y), ("bottom", z), ("top", z)].map(|(name, d)| (name, along(&[d])));
        let exact = |x: Vector| cylinder(x).displacement;
        let loads = ElasticLoads {
            displacements: named([("top", VectorValue::Function(&exact))]),
            ..Default::default()
        };
        let area = 0.25 * PI * (b * b - a * a);
        let case = format!("cylinder, {n} cells");
        let (found, stresses) =
            solve(&mesh, &model(&steel, &coefficients, supports), &loads, &temperature, scale * area, &case);

        let exact_stress = |x: Vector| cylinder(x).stress;
        let hoop_error = |x: Vector, [xx, yy, _, _, _, xy]: [f64; 6]| {
            let hoop =
                (xx * x[1] * x[1] + yy * x[0] * x[0] - 2.0 * xy * x[0] * x[1]) / (x[0] * x[0] + x[1] * x[1]);
            (hoop - cylinder(x).hoop).abs() / scale
        };
        let all_points = stresses.iter().flatten().zip(stress_points(&mesh).into_iter().flatten());
        let at_points = all_points.map(|(&stress, x)| hoop_error(x, stress)).fold(0.0, f64::max);
        let nodes = ["inner", "outer"].map(|name| corner_nodes(&mesh, name)).concat();
        let surface = nodes
            .into_iter()
            .map(|node| hoop_error(mesh.nodes()[node], stress_at_node(&mesh, &stresses, node)))
            .fold(0.0, f64::max);
        println!("{case}: at the points {at_points:.2e}, at the surfaces {surface:.2e} E α ΔT");
        assert!(at_points <= bend * size * size / 8.0, "{case}: {at_points} E α ΔT at the stress points");
        assert!(surface <= 0.18 * bend * size * size, "{case}: {surface} E α ΔT at the surfaces");
        // The mean axial stress cannot be further from zero than the stress is from its exact value.
        let axial = found.forces.supports["top"][2].abs() / area;
        let largest_error = stress_error(&mesh, &stresses, &exact_stress).0;
        assert!(
            axial <= largest_error,
            "{case}: mean axial stress {axial} Pa, stress error {largest_error} Pa"
        );
        [displacement_error(&mesh, &found.values, &exact), root_mean_square(&mesh, &stresses, &exact_stress)]
    });
    let orders = [0, 1].map(|i| (errors[0][i] / errors[1][i]).log2());
    println!("cylinder: displacement and stress orders {orders:.2?}, errors {}", short(&errors.concat()));
    assert!(orders[0] > 2.85 && orders[1] > 1.85, "orders {orders:?}");
}

fn corner_nodes(mesh: &Mesh, surface: &str) -> Vec<usize> {
    let facets = mesh.surface(surface).expect("surface").facets().iter();
    let mut nodes: Vec<_> = facets.flat_map(|facet| mesh.face_nodes(facet.face).take(3)).collect();
    nodes.sort_unstable();
    nodes.dedup();
    nodes
}

/// Stress at a corner node: the mean over all elements that contain it, each extrapolated linearly from its four points.
///
/// At these points, the stress of a quadratic element has the full order 2 (see [`assert_orders`]), and the exact stress differs from a linear function within an
/// element by a term of order 2. Linear extrapolation keeps this order and multiplies errors at the points by at most `(1 + 2 a) / (b - a)` = 2.9, with a =
/// 0.138 and b = 0.585. Evaluating the strain at the node instead would include the quadratic part of the thermal strain that the displacement cannot follow. The mean
/// is only legitimate inside one material.
fn stress_at_node(mesh: &Mesh, stresses: &Stresses, node: usize) -> [f64; 6] {
    let (mut total, mut count) = ([0.0; 6], 0.0);
    for (e, stress) in stresses.iter().enumerate() {
        if let Some(corner) = mesh.elements().nodes(e)[..4].iter().position(|&n| n == node) {
            let value = corner_values(stress)[corner];
            total = std::array::from_fn(|c| total[c] + value[c]);
            count += 1.0;
        }
    }
    assert!(count > 0.0, "node {node} is no corner");
    total.map(|s| s / count)
}

// NAFEMS benchmarks.

const NAFEMS_YOUNG: f64 = 210e9;
const NAFEMS_POISSON: f64 = 0.3;

/// Checks that the finer of two meshes meets the limit relative to the target, and is closer to it than the coarser one.
#[track_caller]
fn assert_target([coarse, fine]: [f64; 2], target: f64, limit: f64) {
    let [coarse, fine] = [coarse, fine].map(|found| found / target - 1.0);
    println!("deviation from {target:e} Pa: {:.2} %, finer mesh {:.2} %", 100.0 * coarse, 100.0 * fine);
    assert!(fine.abs() <= limit, "{fine}");
    assert!(fine.abs() < coarse.abs(), "{coarse}, {fine}");
}

/// LE10, a thick elliptic plate under a pressure of 1 MPa on its upper face. The definition is in the book chapter "Benchmarks".
///
/// Target: `σ_yy` = -5.38 MPa at (2, 0, 0.6) m. A separate program gives -5.507 and -5.367 MPa on these meshes, and -5.374 MPa with 5760 elements.
#[test]
fn nafems_le10_thick_plate_under_pressure() {
    let [x, y, z] = IDENTITY;
    let model = ElasticModel {
        elasticities: named([("body", Material::isotropic(NAFEMS_YOUNG, NAFEMS_POISSON).elasticity())]),
        supports: named([
            ("y0", along(&[y])),
            ("x0", along(&[x])),
            ("outer", along(&[x, y])),
            ("rim", along(&[z])),
        ]),
        ..Default::default()
    };
    let found = [[4, 6, 2], [6, 8, 4]].map(|cells| {
        let mesh = Mesh::new(elliptic_plate(Degree::Quadratic, cells, 4.0)).expect("valid mesh");
        let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
        let loads = ElasticLoads { pressures: named([("top", Value::Uniform(1e6))]), ..Default::default() };
        let found = problem.solve(&loads).expect("valid loads");
        let stresses = problem.stresses(&found.values, None).expect("a value per node");
        stress_at_node(&mesh, &stresses, node_at(mesh.nodes(), [2.0, 0.0, 0.6]))[1]
    });
    assert_target(found, -5.38e6, 0.03);
}

/// LE11, a hollow body of revolution with the temperature `√(x² + y²) + z` °C. The definition is in the book chapter "Benchmarks". The temperature is linear along
/// the axis, and the bottom is a plane of symmetry. The mirrored temperature would have a kink there, so the stress varies steeply near the inner edge of the
/// bottom, where the target lies. Meshes without grading need many more elements.
///
/// Target: `σ_zz` = -105 MPa at (1, 0, 0) m. A separate program gives -103.7 and -105.5 MPa on these meshes, and approaches about -105.7 MPa.
#[test]
fn nafems_le11_body_of_revolution_with_a_temperature() {
    const CELSIUS: f64 = 273.15;
    let [x, y, z] = IDENTITY;
    let material = Material::isotropic(NAFEMS_YOUNG, NAFEMS_POISSON);
    let coefficients = Coefficients { values: [2.3e-4; 3], axes: IDENTITY };
    let supports = [("y0", y), ("x0", x), ("bottom", z), ("top", z)].map(|(name, d)| (name, along(&[d])));
    let mut model = model(&material, &coefficients, supports);
    model.stress_free_temperatures = named([("body", CELSIUS)]);
    let found = [([3, 4, 2], 4.0), ([6, 4, 4], 16.0)].map(|(cells, ratio)| {
        let mesh = Mesh::new(tapered_cylinder(Degree::Quadratic, cells, ratio)).expect("valid mesh");
        let temperature = at_nodes(&mesh, |x| CELSIUS + x[0].hypot(x[1]) + x[2]);
        let force = stress_scale(&material, &coefficients, 1.0);
        let (_, stresses) = solve(&mesh, &model, &ElasticLoads::default(), &temperature, force, "LE11");
        stress_at_node(&mesh, &stresses, node_at(mesh.nodes(), [1.0, 0.0, 0.0]))[2]
    });
    assert_target(found, -105e6, 0.02);
}

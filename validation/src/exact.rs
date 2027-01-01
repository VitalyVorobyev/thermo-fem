//! Problems with known solutions in a block, which every formulation of the elements must solve exactly or with a known order.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use thermo_fem::elastic::{
    Displacement, ElasticLoads, ElasticModel, Elastostatics, ForceBalance, Formulation, Support, VectorValue,
};
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::mesh::{Elements, Mesh};
use thermo_fem::thermal::Value;

use crate::elasticity::{
    IDENTITY, Material, SIZE, Tensor, TensorField, Vector, VectorField, along, apply, assert_balanced_within,
    assert_force_within, corner_supports, corner_values, cross, difference, displacement_error, dot, largest,
    length, named, scaled, stress_error, stress_points, sum, symmetric, tensor, transposed, turned, voigt,
};
use crate::quadrature::tetrahedron;

/// Names of the regions of a mesh and their elements.
pub type Parts<'a> = &'a [(&'static str, Formulation)];
/// The only region of a [block](crate::meshes::block) with standard elements.
pub const STANDARD: Parts<'static> = &[("body", Formulation::Standard)];

/// Name of a face, its axis, and the sign of its outward normal.
pub type BlockFace = (&'static str, usize, f64);

/// Faces of a block.
pub const FACES: [BlockFace; 6] =
    [("x0", 0, -1.0), ("x1", 0, 1.0), ("y0", 1, -1.0), ("y1", 1, 1.0), ("z0", 2, -1.0), ("z1", 2, 1.0)];

// Comparison with exact solutions.

/// What holds or loads a face of a block in a problem with a known solution.
#[derive(Debug, Clone)]
pub enum Condition {
    /// Held in all directions.
    Fixed,
    /// Held along some directions. The part of the traction at right angles to them is applied.
    Along(Vec<Vector>),
    /// Loaded.
    Traction,
    /// The normal part of the traction as a pressure, and the rest as a traction.
    Pressure,
}
use Condition::{Along, Fixed, Pressure, Traction};

impl Condition {
    /// The part of the traction `t` that the support provides.
    pub fn carried(&self, t: Vector) -> Vector {
        let part = |direction: Vector| scaled(dot(direction, t) / dot(direction, direction), direction);
        match self {
            Fixed => t,
            Along(directions) => match directions[..] {
                [a] => part(a),
                [a, b] => difference(t, part(cross(a, b))),
                _ => t,
            },
            Traction | Pressure => [0.0; 3],
        }
    }
}

/// Solution of the equations of elasticity.
pub struct Exact<'a> {
    /// Displacement in m.
    pub displacement: VectorField<'a>,
    /// Stress in Pa.
    pub stress: TensorField<'a>,
    /// Volume force in N/m³.
    pub body_force: VectorValue<'a>,
}

/// Outward normal of a face of a block.
pub fn normal((_, axis, sign): BlockFace) -> Vector {
    std::array::from_fn(|d| if d == axis { sign } else { 0.0 })
}

/// Solves for an exact solution in a block. The tractions are `σ n`, and the pressures `-n·σ n`. The node sets `points` are held with the
/// exact displacement along the directions given for them.
///
/// # Panics
/// If the problem cannot be solved.
pub fn solve_block(
    mesh: &Mesh,
    parts: Parts<'_>,
    material: &Material,
    conditions: &[Condition; 6],
    points: &[(&'static str, Vec<Vector>)],
    exact: &Exact<'_>,
) -> (Displacement, Vec<[[f64; 6]; 4]>) {
    let stress = exact.stress;
    let pressures: [_; 6] = FACES.map(|face| {
        let n = normal(face);
        move |x: Vector| -dot(n, apply(stress(x), n))
    });
    let tractions: [_; 6] = std::array::from_fn(|i| {
        let n = normal(FACES[i]);
        move |x: Vector| {
            let traction = apply(stress(x), n);
            match &conditions[i] {
                Pressure => difference(traction, scaled(dot(n, traction), n)),
                condition => difference(traction, condition.carried(traction)),
            }
        }
    });
    let mut model = ElasticModel {
        elasticities: named(parts.iter().map(|&(name, _)| (name, material.elasticity()))),
        formulations: named(parts.iter().copied()),
        ..Default::default()
    };
    let mut loads = ElasticLoads {
        body_forces: named(parts.iter().map(|&(name, _)| (name, exact.body_force))),
        ..Default::default()
    };
    for (i, condition) in conditions.iter().enumerate() {
        let name = FACES[i].0.to_owned();
        let support = match condition {
            Fixed => Some(Support::fixed()),
            Along(directions) => Some(along(directions)),
            Traction | Pressure => None,
        };
        if let Some(support) = support {
            model.supports.insert(name.clone(), support);
            loads.displacements.insert(name.clone(), VectorValue::Function(exact.displacement));
        }
        if matches!(condition, Pressure) {
            loads.pressures.insert(name.clone(), Value::Function(&pressures[i]));
        }
        if !matches!(condition, Fixed) {
            loads.tractions.insert(name, VectorValue::Function(&tractions[i]));
        }
    }
    for (name, directions) in points {
        model.supports.insert((*name).to_owned(), along(directions));
        loads.displacements.insert((*name).to_owned(), VectorValue::Function(exact.displacement));
    }
    let problem = Elastostatics::new(mesh, &model, &SparseCholesky).expect("valid model");
    let found = problem.solve(&loads).expect("valid loads");
    let stresses = problem.stresses(&found, None).expect("a value per node");
    (found, stresses)
}

/// Solves for an exact solution whose stress is at most linear, with six sets of boundary conditions. Compares displacements,
/// stresses and all forces. The traction on each face is linear, so its resultant is the area times the value at the centre.
///
/// The mesh is a [block with corners](crate::elasticity::block_with_corners) of the size [`SIZE`], and errors may reach `precision`.
///
/// # Panics
/// If a result is wrong.
pub fn patch_test(
    name: &str,
    mesh: &Mesh,
    parts: Parts<'_>,
    material: &Material,
    exact: &Exact<'_>,
    precision: f64,
) {
    let volume = SIZE.iter().product::<f64>();
    let [x, y, z] = IDENTITY;
    // The last entry tells whether the force of every support is known. If supports with oblique or equal directions share nodes, only
    // their sum follows from the traction.
    for (conditions_name, conditions, points, is_separate) in [
        ("prescribed", [Fixed, Fixed, Fixed, Fixed, Fixed, Fixed], vec![], false),
        ("tractions", [Fixed, Traction, Traction, Traction, Traction, Traction], vec![], true),
        ("pressures", [Traction, Pressure, Pressure, Fixed, Traction, Pressure], vec![], true),
        (
            "rollers",
            [Along(vec![x]), Traction, Along(vec![y]), Pressure, Pressure, Along(vec![z])],
            vec![],
            true,
        ),
        // Three directions meet at the edge of x0 and z1, and four, one of them redundant, at that of y0 and z1.
        (
            "oblique supports",
            [
                Along(vec![[1.0, 2.0, 2.0]]),
                Traction,
                Along(vec![[2.0, -1.0, 0.5], [0.0, 1.0, 1.0]]),
                Traction,
                Pressure,
                Along(vec![[1.0, 1.0, -3.0], [0.0, 2.0, 1.0]]),
            ],
            vec![],
            false,
        ),
        (
            "three points",
            [Traction, Traction, Traction, Traction, Traction, Traction],
            corner_supports(),
            true,
        ),
    ] {
        let case = format!("{name}, {conditions_name}");
        let (found, stresses) = solve_block(mesh, parts, material, &conditions, &points, exact);
        let displacement = displacement_error(mesh, &found.values, exact.displacement);
        let (stress, scale) = stress_error(mesh, &stresses, exact.stress);
        println!("{case}: displacement {displacement:.1e}, stress {:.1e}", stress / scale);
        assert!(displacement <= precision, "{case}: displacement error {displacement:e}");
        assert!(stress <= precision * scale, "{case}: stress error {stress:e} of {scale:e} Pa");

        let resultants: [Vector; 6] = std::array::from_fn(|i| {
            let (_, axis, sign) = FACES[i];
            let centre = std::array::from_fn(|d| SIZE[d] * if d == axis { 0.5 * (1.0 + sign) } else { 0.5 });
            scaled(volume / SIZE[axis], apply((exact.stress)(centre), normal(FACES[i])))
        });
        let force = largest(resultants);
        assert_balanced_within(precision, &found, force, &case);
        let ForceBalance { supports, pressures, tractions, body_forces, .. } = &found.forces;
        let mut carried = Vec::new();
        for (i, condition) in conditions.iter().enumerate() {
            let (name, resultant) = (FACES[i].0, resultants[i]);
            let support = condition.carried(resultant);
            carried.push(support);
            let mut rest = difference(resultant, support);
            if matches!(condition, Pressure) {
                let n = normal(FACES[i]);
                let normal_part = scaled(dot(n, resultant), n);
                assert_force_within(
                    precision,
                    pressures[name],
                    normal_part,
                    force,
                    &format!("{case}: pressure on {name}"),
                );
                rest = difference(rest, normal_part);
            }
            if !matches!(condition, Fixed) {
                assert_force_within(
                    precision,
                    tractions[name],
                    rest,
                    force,
                    &format!("{case}: traction on {name}"),
                );
            }
            if is_separate && matches!(condition, Fixed | Along(_)) {
                assert_force_within(
                    precision,
                    supports[name],
                    support,
                    force,
                    &format!("{case}: support {name}"),
                );
            }
        }
        for (name, _) in &points {
            assert_force_within(
                precision,
                supports[*name],
                [0.0; 3],
                force,
                &format!("{case}: support {name}"),
            );
        }
        let all = sum(supports.values().copied());
        assert_force_within(precision, all, sum(carried), force, &format!("{case}: all supports"));
        if let VectorValue::Uniform(value) = exact.body_force {
            let total = sum(body_forces.values().copied());
            assert_force_within(
                precision,
                total,
                scaled(volume, value),
                force,
                &format!("{case}: volume force"),
            );
        }
    }
}

/// Uniform stress in Pa, all components different.
pub const STRESS: Tensor = [[30e6, -12e6, 8e6], [-12e6, -20e6, 15e6], [8e6, 15e6, 10e6]];
/// Small rotation that belongs to the displacement but not to the strain.
pub const ROTATION: Tensor = [[0.0, -4e-4, 2e-4], [4e-4, 0.0, -3e-4], [-2e-4, 3e-4, 0.0]];
/// Translation in m.
pub const OFFSET: Vector = [2e-5, -1e-5, 3e-5];

/// `u₀ + G x`.
pub fn linear(gradient: Tensor, x: Vector) -> Vector {
    sum([OFFSET, apply(gradient, x)])
}

/// The displacement gradient of a uniform stress: its strain, plus a rotation.
pub fn patch_gradient(material: &Material) -> Tensor {
    let strain = material.strain(STRESS);
    tensor(|i, j| strain[i][j] + ROTATION[i][j])
}

/// Second derivatives `∂²u_k / ∂x_l ∂x_j` in 1/m, one symmetric matrix for each component of the displacement.
pub const CURVATURE: [Tensor; 3] = [
    [[4e-3, 2.5e-3, -3e-3], [2.5e-3, -9e-3, 3.5e-3], [-3e-3, 3.5e-3, 2e-3]],
    [[-6e-3, 1e-3, 4e-3], [1e-3, 5e-3, -2e-3], [4e-3, -2e-3, 7e-3]],
    [[3e-3, -5e-3, 1.5e-3], [-5e-3, -2e-3, 6e-3], [1.5e-3, 6e-3, -8e-3]],
];

/// `u₀ + G x + ½ x·H x`, with the second derivatives `curvature`.
pub fn quadratic(gradient: Tensor, curvature: [Tensor; 3], x: Vector) -> Vector {
    sum([linear(gradient, x), curvature.map(|h| 0.5 * dot(x, apply(h, x)))])
}

/// Stress of [`quadratic`] in Pa.
pub fn quadratic_stress(material: &Material, gradient: Tensor, curvature: [Tensor; 3], x: Vector) -> Tensor {
    let bent = curvature.map(|h| apply(h, x));
    material.stress(symmetric(tensor(|i, j| gradient[i][j] + bent[i][j])))
}

/// `(∫ |σ_h - σ|² dV / ∫ |σ|² dV)^½` with all nine components, by a rule that is exact for the
/// square of the leading error and at least two degrees above that of the stiffness: degree 5 for quadratic and 3 for linear elements.
///
/// In a straight element of uniform material, the stress is linear, so the values at the four points determine it.
pub fn stress_l2_error(mesh: &Mesh, stresses: &[[[f64; 6]; 4]], exact: TensorField<'_>) -> f64 {
    let rule = tetrahedron(if matches!(mesh.elements(), Elements::Tet10(_)) { 5 } else { 3 });
    let (mut error, mut scale) = (0.0, 0.0);
    for (e, stress) in stresses.iter().enumerate() {
        let corners: [Vector; 4] = std::array::from_fn(|c| mesh.nodes()[mesh.elements().nodes(e)[c]]);
        let [u, v, w] = [1, 2, 3].map(|c| difference(corners[c], corners[0]));
        let determinant = dot(cross(u, v), w);
        let at_corners = corner_values(stress);
        for point in &rule {
            let shares = [1.0 - point.xi.iter().sum::<f64>(), point.xi[0], point.xi[1], point.xi[2]];
            let x = sum(shares.iter().zip(corners).map(|(&share, x)| scaled(share, x)));
            let exact = voigt(exact(x));
            for c in 0..6 {
                let found: f64 = shares.iter().zip(&at_corners).map(|(share, s)| share * s[c]).sum();
                // Shear components occur twice in the tensor.
                let weight = point.weight * determinant * if c < 3 { 1.0 } else { 2.0 };
                error += weight * (found - exact[c]).powi(2);
                scale += weight * exact[c].powi(2);
            }
        }
    }
    (error / scale).sqrt()
}

/// Compares an exact solution with the equations by central differences: the stress with Hooke's law for the strain of the displacement, and the volume
/// force with the divergence of the stress. For sines, the relative error is about `(a δ)² / 6 = 1e-9` with a step of
/// `δ` = 3.5 µm and the wave number a, and rounding adds about `1e-16 |x| / δ = 1e-11`, relative to displacements of the size of strain times |x|.
#[track_caller]
pub fn assert_solution(
    case: &str,
    material: &Material,
    displacement: VectorField<'_>,
    stress: TensorField<'_>,
    body_force: VectorField<'_>,
) {
    const STEP: f64 = 3.5e-6;
    let shifted = |x: Vector, d: usize, step: f64| {
        let mut x = x;
        x[d] += step;
        x
    };
    let (mut errors, mut scales) = ([0.0_f64; 2], [0.0_f64; 2]);
    for i in 0..64 {
        let x: Vector = std::array::from_fn(|d| SIZE[d] * ((i >> (2 * d)) % 4) as f64 / 3.0);
        let slopes = [0, 1, 2].map(|d| {
            let change = difference(displacement(shifted(x, d, STEP)), displacement(shifted(x, d, -STEP)));
            scaled(0.5 / STEP, change)
        });
        let hooke = material.stress(symmetric(transposed(slopes)));
        let divergence = sum([0, 1, 2].map(|d| {
            let [after, before] = [STEP, -STEP].map(|step| stress(shifted(x, d, step)));
            scaled(0.5 / STEP, difference(after[d], before[d]))
        }));
        errors[0] =
            errors[0].max((0..3).map(|r| length(difference(hooke[r], stress(x)[r]))).fold(0.0, f64::max));
        errors[1] = errors[1].max(length(sum([divergence, body_force(x)])));
        scales[0] = scales[0].max(stress(x).into_iter().map(length).fold(0.0, f64::max));
        scales[1] = scales[1].max(length(body_force(x)));
    }
    // Without a volume force, the scale is a change of the stress over the size of the block.
    scales[1] = scales[1].max(scales[0] / SIZE[0]);
    let errors = [errors[0] / scales[0], errors[1] / scales[1]];
    println!("{case}: Hooke's law {:.1e}, equilibrium {:.1e}", errors[0], errors[1]);
    assert!(errors.iter().all(|&e| e < 1e-7), "{case}: {errors:?}");
}

/// Stress-free temperature in K, unless a test gives another one.
pub const STRESS_FREE: f64 = 290.0;

/// Displacement of a free body with the temperature difference `θ = θ₀ + g·x` and any uniform tensor A of expansion:
///
/// ```text
/// u = θ A x - ½ (x·A x) g,   ∂u_i/∂x_j = θ A_ij + (A x)_i g_j - g_i (A x)_j .
/// ```
///
/// The symmetric part is `θ A`, the whole thermal strain, so that no stress remains, whatever the elasticity. A linear strain is always
/// compatible, because compatibility contains only second derivatives of strains. At the origin, u is zero.
pub fn free_expansion(a: Tensor, start: f64, slope: Vector, x: Vector) -> Vector {
    let stretched = apply(a, x);
    sum([scaled(start + dot(slope, x), stretched), scaled(-0.5 * dot(x, stretched), slope)])
}

/// Adds the rotation `ω × x` to a displacement `u` with `u(0) = 0`, so that the corner supports of a block of the given `size` hold it at zero:
/// `u_y = u_z = 0` at (L, 0, 0) and `u_z = 0` at (0, W, 0).
pub fn on_corners(u: impl Fn(Vector) -> Vector + Sync, size: Vector) -> impl Fn(Vector) -> Vector + Sync {
    let [l, w, _] = size;
    let (at_x, at_y) = (u([l, 0.0, 0.0]), u([0.0, w, 0.0]));
    let [p, q, r] = [-at_y[2] / w, at_x[2] / l, -at_x[1] / l];
    move |x| sum([u(x), [q * x[2] - r * x[1], r * x[0] - p * x[2], p * x[1] - q * x[0]]])
}

/// Root mean square error of all six components at the stress points, relative to that of the exact stress.
pub fn root_mean_square(mesh: &Mesh, stresses: &[[[f64; 6]; 4]], exact: TensorField<'_>) -> f64 {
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

/// Inner and outer radius in m of [`cylinder`].
pub const CYLINDER_RADII: [f64; 2] = [0.05, 0.1];
/// Temperatures in K at these radii.
pub const CYLINDER_TEMPERATURES: [f64; 2] = [400.0, 300.0];
/// Young's modulus in Pa.
pub const CYLINDER_YOUNG: f64 = 200e9;
/// Thermal expansion in 1/K.
pub const CYLINDER_EXPANSION: f64 = 12e-6;

/// `E α ΔT` in Pa.
pub fn cylinder_scale() -> f64 {
    CYLINDER_YOUNG * CYLINDER_EXPANSION * (CYLINDER_TEMPERATURES[0] - CYLINDER_TEMPERATURES[1])
}

/// Exact values at a point of [`cylinder`].
#[derive(Debug, Clone, Copy)]
pub struct Cylinder {
    /// In K.
    pub temperature: f64,
    /// In m.
    pub displacement: Vector,
    /// In Pa.
    pub stress: Tensor,
    /// Hoop stress in Pa.
    pub hoop: f64,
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
pub fn cylinder(poisson: f64, x: Vector) -> Cylinder {
    let [a, b] = CYLINDER_RADII;
    let [inner, outer] = CYLINDER_TEMPERATURES;
    let (e, nu, alpha) = (CYLINDER_YOUNG, poisson, CYLINDER_EXPANSION);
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

//! Elastic joints at split surfaces against exact solutions, statics, and a layer with elements of its own.
//!
//! A joint with the outward normal n of its first side exerts the traction `t₁ = -[k_n n nᵀ + k_t (I - n nᵀ)] (u₁ - u₂)` on this side. Errors of displacements are relative to the largest one in the
//! body, and errors of forces to the force or load that is passed on.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::BTreeMap;
use std::f64::consts::PI;

use thermo_fem::elastic::{
    ElasticError, ElasticJoint, ElasticLoads, ElasticModel, Elastostatics, RigidMotion, Support, VectorValue,
};
use thermo_fem::linsolve::{MAX_BACKWARD_ERROR, SparseCholesky};
use thermo_fem::mesh::{Mesh, MeshData};
use thermo_fem::thermal::Value;
use validation::elastic_ties::{
    Bonded, Column, Layered, Rigid, Setup, Solved, assert_equations, l2_errors, resultant, solve_bonded,
};
use validation::elasticity::{
    IDENTITY, Material, SOLVER_PRECISION, Tensor, Vector, apply, assert_balanced, assert_force, body_axes,
    cross, difference, dot, largest, length, material_axes, named, product, scaled, sum, symmetric, tensor,
};
use validation::exact::Condition::{self, Along, Fixed, Traction};
use validation::exact::{orders, short};
use validation::meshes::{Degree, add_faces, add_part, cored_octant, distorted_grid, divide, grid};
use validation::ties::{Affine, Frame, moved, unit};

const DEGREES: [Degree; 2] = [Degree::Linear, Degree::Quadratic];

fn split(data: MeshData, surfaces: &[&str]) -> Mesh {
    Mesh::new(data).expect("valid mesh").split(surfaces).expect("internal surfaces")
}

fn joint([normal, tangential]: [f64; 2]) -> ElasticJoint {
    ElasticJoint { normal, tangential }
}

/// Traction in Pa that a joint exerts on its first side, for the difference `u₁ - u₂` in m and the unit normal `n`.
fn traction([normal, tangential]: [f64; 2], jump: Vector, n: Vector) -> Vector {
    let along = scaled(dot(n, jump), n);
    sum([scaled(-normal, along), scaled(-tangential, difference(jump, along))])
}

/// Checks the derivation of a field at the point `x` of a joint with the unit normal `n` out of part 0: the tractions of both parts on the joint must be the one
/// that belongs to the difference of their displacements.
#[track_caller]
fn assert_joint(exact: &impl Bonded, stiffness: [f64; 2], x: Vector, n: Vector) {
    let jump = difference(exact.displacement(0, x), exact.displacement(1, x));
    let expected = traction(stiffness, jump, n);
    for part in 0..2 {
        let found = apply(exact.stress(part, x), n);
        let error = length(difference(found, expected)) / length(expected);
        assert!(error <= 1e-10, "part {part}: {found:?} instead of {expected:?} Pa at {x:?}");
    }
}

/// Displacements of both sides at every node of every facet of a surface, with its position; the side of [`Facet::face`] comes first.
///
/// [`Facet::face`]: thermo_fem::mesh::Facet::face
fn sides(mesh: &Mesh, values: &[Vector], surface: &str) -> Vec<(Vector, [Vector; 2])> {
    let mut pairs = Vec::new();
    for facet in mesh.surface(surface).expect("existing surface").facets() {
        let opposite: Vec<_> = mesh.face_nodes(facet.opposite.expect("two sides")).collect();
        for a in mesh.face_nodes(facet.face) {
            let same_place = |&&b: &&usize| mesh.nodes()[b] == mesh.nodes()[a];
            let b = *opposite.iter().find(same_place).expect("a node at the same place");
            assert_ne!(a, b, "the surface is open at {:?}", mesh.nodes()[a]);
            pairs.push((mesh.nodes()[a], [values[a], values[b]]));
        }
    }
    pairs
}

/// Largest difference in m between the displacement at every node of every element and the exact one of its part, and the largest exact displacement. This reads both sides of a joint.
fn largest_error(mesh: &Mesh, values: &[Vector], exact: impl Fn(usize, Vector) -> Vector) -> (f64, f64) {
    assert_eq!(values.len(), mesh.nodes().len(), "one value per node");
    let (mut error, mut size) = (0.0_f64, 0.0_f64);
    for (e, &part) in mesh.element_regions().iter().enumerate() {
        for &n in mesh.elements().nodes(e) {
            let expected = exact(part, mesh.nodes()[n]);
            error = error.max(length(difference(values[n], expected)));
            size = size.max(length(expected));
        }
    }
    (error, size)
}

// Two blocks with a flat joint.

/// Coordinate of the joint along the first axis of the blocks, before they are moved. The cells next to it are 10 mm thick.
const PLANE: f64 = 0.03;
const CELL: f64 = 0.01;
/// Cross-section of the blocks in m.
const SECTION: [f64; 2] = [0.06, 0.05];

/// The position of the blocks: sheared, so that the joint is not perpendicular to their sides, and then turned. The unit normal of the joint is
/// (0.397, -0.554, 0.732): no component vanishes and no two are equal.
fn tilted() -> (Affine, Frame) {
    let shear = [[1.0, 0.3, 0.2], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let place = Affine { matrix: product(body_axes(), shear), shift: [0.1, -0.2, 0.3] };
    let [_, y, z] = IDENTITY;
    (place, Frame::new(place.point([PLANE, 0.0, 0.0]), place.direction(y), place.direction(z)))
}

/// Two blocks of distorted elements, `lower` and `upper`, which meet at the split surface `joint`. Their sides are separate surfaces. With `reversed`, the upper block is the first region of the mesh.
fn blocks(degree: Degree, reversed: bool) -> Mesh {
    let x = [0.0, 0.01, 0.02, PLANE, 0.045, 0.06];
    let y = [0.0, 0.02, 0.04, SECTION[0]];
    let z = [0.0, 0.015, 0.03, SECTION[1]];
    let data = distorted_grid(degree, [&x, &y, &z], 0.15, &[PLANE]);
    let mut data = divide(data, ["lower", "upper"], "joint", |x| x[0] > PLANE);
    const SIDES: [&str; 4] = ["y0", "y1", "z0", "z1"];
    for side in SIDES {
        add_part(&mut data, side, &format!("lower_{side}"), |x| x[0] < PLANE);
        add_part(&mut data, side, &format!("upper_{side}"), |x| x[0] > PLANE);
    }
    data.surfaces.retain(|(name, _)| !SIDES.contains(&name.as_str()));
    if reversed {
        data.regions.reverse();
    }
    let (place, _) = tilted();
    split(moved(data, |x| place.point(x)), &["joint"])
}

/// An isotropic lower block and a strongly orthotropic upper one. The smallest Young's modulus is 10 GPa.
fn two_materials() -> [Material; 2] {
    [Material::isotropic(70e9, 0.33), Material::orthotropic(material_axes())]
}
const SOFTEST: f64 = 10e9;

/// Error that rounding may cause, relative to the largest displacement or to the force through the joint.
///
/// The rows of the matrix at a joint contain `k_n A` and the stiffness `E h` of the elements, with the area `A = h²` of a node. Rounding changes their sum by `ε k_n h²`, which acts like a spring to the
/// ground with the force `ε k_n h² u`. The elements yield to it by `δu = ε (k_n h / E) u`, and the jump `t / k_n` changes by some `ε u`, which is `ε k_n u / t = ε (k_n h / E) (E u / (t h))` of itself. For `k_n h / E` = 1e6, one unit of these errors is
/// 2e-10 of the displacement and about 3e-9 of the force, so that no solver can reach 1e-10 there. Up to 1e3, they are a thousand times smaller.
///
/// A separate program reaches 5e-12 and 2e-12 up to 1e3, and 4e-10 and 7e-10 up to 1e6, for all cases of [`check_blocks`].
fn rounding(ratio: f64) -> f64 {
    if ratio > 1.1e3 { 1e-8 } else { SOLVER_PRECISION }
}

/// Solves for a [`Layered`] field with a joint whose normal stiffness `k_n` gives `k_n h / E` from 1e-3 to 1e6, with the thickness h of the cells at the joint and the [smallest modulus](SOFTEST).
/// The tangential stiffness is `share` times as large. `is_held` chooses the surfaces with the exact displacement; the others have the exact traction.
///
/// Compared are the displacement on both sides at every node, its jump at the joint and the force that the joint exerts on its first side. The latter has the sign of the order of the
/// regions. Since the traction is linear, it is the area times the value at the centre.
fn check_blocks(name: &str, degree: Degree, field: Layered, share: f64, is_held: impl Fn(&str) -> bool) {
    let (place, frame) = tilted();
    let n = frame.axes[2];
    let [a, b] = [[0.0, SECTION[0], 0.0], [0.0, 0.0, SECTION[1]]].map(|v| place.direction(v));
    let area = length(cross(a, b));
    let centre = place.point([PLANE, 0.5 * SECTION[0], 0.5 * SECTION[1]]);
    for reversed in [false, true] {
        let mesh = blocks(degree, reversed);
        let (parts, sign): (&'static [usize], f64) = if reversed { (&[1, 0], -1.0) } else { (&[0, 1], 1.0) };
        for exponent in -3..=6 {
            let ratio = 10.0_f64.powi(exponent);
            let normal = ratio * SOFTEST / CELL;
            let stiffness = [normal, share * normal];
            let field = field.with_joint(stiffness).with_sides(parts);
            let setup = Setup { joints: vec![("joint", stiffness)], ..Default::default() };
            let Solved { found, .. } = solve_bonded(&mesh, &field, &setup, |surface| match surface {
                "joint" => None,
                surface if is_held(surface) => Some(Fixed),
                _ => Some(Traction),
            });
            let case = format!("{degree:?}, {name}, reversed: {reversed}, k h / E = 1e{exponent}");

            let (error, size) = largest_error(&mesh, &found.values, |part, x| field.displacement(part, x));
            let of_jump = largest(sides(&mesh, &found.values, "joint").into_iter().map(|(x, [u1, u2])| {
                let expected = difference(field.displacement(0, x), field.displacement(1, x));
                difference(difference(u1, u2), expected)
            }));
            let through = found.forces.joints["joint"];
            let expected = scaled(sign * area, field.traction(centre));
            let force = length(expected);
            let of_force = length(difference(through, expected)) / force;
            println!(
                "{case}: displacement {:.1e}, jump {:.1e}, force {of_force:.1e}",
                error / size,
                of_jump / size
            );
            let limit = rounding(ratio);
            assert!(error <= limit * size, "{case}: {error:e} of {size:e} m");
            assert!(of_jump <= limit * size, "{case}: the jump differs by {of_jump:e} of {size:e} m");
            assert!(of_force <= limit, "{case}: {through:?} instead of {expected:?} N");

            // The force of the joint acts inside the body and is not part of this sum. A linear jump needs large stresses if the joint is soft, and they give the scale.
            let stress = mesh.nodes().iter().flat_map(|&x| (0..2).map(move |part| (part, x)));
            let stress = largest(stress.flat_map(|(part, x)| field.stress(part, x)));
            let rest = length(found.forces.imbalance()) / (stress * area).max(force);
            assert!(rest <= limit, "{case}: {rest:e} of the forces are not in balance");
            assert!(found.backward_error <= MAX_BACKWARD_ERROR, "{case}: {:e}", found.backward_error);
            // Both descriptions of the force agree, so that the sign above follows from the normal of the first side.
            let integral = resultant(&mesh, "joint", |part, x| field.stress(part, x));
            assert!(length(difference(integral, expected)) <= 1e-9 * force, "{case}: {integral:?} N");
        }
        assert!(dot(n, n) > 0.999 && n.iter().all(|c| c.abs() > 0.3), "{n:?}");
    }
}

/// The derivation of [`Layered::with_joint`]: Hooke's law and equilibrium in both parts by differences, and the law of the joint.
#[test]
fn fields_with_a_joint_satisfy_their_equations() {
    let (place, frame) = tilted();
    for degree in DEGREES {
        for stiffness in [[1e12, 3e11], [2e11, 5e12], [1e12, 0.0]] {
            let field = Layered::new(degree, frame, two_materials()).with_joint(stiffness);
            for (part, x) in [(0, 0.01), (1, 0.045)] {
                let points = [[x, 0.02, 0.01], [x, 0.05, 0.03]].map(|x| place.point(x));
                assert_equations(&field, part, &points, 1e-4);
            }
            for x in [[PLANE, 0.0, 0.0], [PLANE, 0.05, 0.01], [PLANE, 0.02, 0.04]] {
                assert_joint(&field, stiffness, place.point(x), frame.axes[2]);
            }
        }
    }
}

/// Uniform tension and shear. In each part the displacement is linear, and it jumps by the same vector everywhere on the joint. Every element contains this field, whatever its shape and material,
/// so only rounding remains, see [`rounding`].
///
/// If the lower block is held at its end and everything else loaded, only the joint holds the upper one.
#[test]
fn uniform_tension_and_shear_across_a_tilted_joint() {
    let (_, frame) = tilted();
    for degree in DEGREES {
        // The field of linear elements for both.
        let field = Layered::new(Degree::Linear, frame, two_materials());
        check_blocks("all held", degree, field, 0.3, |_| true);
        check_blocks("one end held", degree, field, 0.3, |surface| surface == "x0");
    }
}

/// A traction that varies linearly over the joint, and so does the jump. The displacement is quadratic in each part. The forces at the nodes are integrals of degree 4 over each facet; springs between pairs of
/// nodes, which pass the test with a uniform traction, give other ones.
#[test]
fn linear_traction_across_a_tilted_joint() {
    let (_, frame) = tilted();
    let field = Layered::new(Degree::Quadratic, frame, two_materials());
    check_blocks("linear, all held", Degree::Quadratic, field, 0.3, |_| true);
    check_blocks("linear, one end held", Degree::Quadratic, field, 0.3, |surface| surface == "x0");
}

/// Without tangential stiffness, both sides slide on each other without resistance, here by a linear function of the position in the plane of the joint. Only a normal traction passes.
/// The joint then holds only one direction, so that both blocks need supports of their own.
#[test]
fn sides_slide_freely_without_tangential_stiffness() {
    let (_, frame) = tilted();
    for degree in DEGREES {
        let field = Layered::new(degree, frame, two_materials());
        check_blocks("sliding", degree, field, 0.0, |surface| ["x0", "x1"].contains(&surface));
    }
}

/// The field of the first part in all parts.
struct Whole<E>(E);

impl<E: Bonded> Bonded for Whole<E> {
    fn material(&self, _: usize) -> Material {
        self.0.material(0)
    }

    fn displacement(&self, _: usize, x: Vector) -> Vector {
        self.0.displacement(0, x)
    }

    fn stress(&self, _: usize, x: Vector) -> Tensor {
        self.0.stress(0, x)
    }
}

/// A body under uniform tension along z with a slit whose plane contains z and that ends inside the body. Both sides of the slit deform in the same way, so that the joint carries nothing, and the field of the
/// whole body stays exact for any stiffness. Nodes at the end of the slit stay shared: if they opened, the supports at both ends would still hold everything, but the count of nodes would differ.
///
/// The sides are regions of their own, with the same material, because the force of a joint inside one region has no meaning.
#[test]
fn tension_along_a_slit_does_not_notice_it() {
    const SIZE: f64 = 0.04;
    let planes = [0.0, 0.25, 0.5, 0.75, 1.0].map(|v| SIZE * v);
    let half = planes[2];
    let field =
        Whole(Column { planes: vec![0.0, SIZE], young: vec![70e9], across: 0.33 / 70e9, stress: 2e7 });
    for (degree, points) in [(Degree::Linear, 5), (Degree::Quadratic, 9)] {
        let mut data = divide(grid(degree, [&planes; 3]), ["left", "right"], "middle", |x| x[0] > half);
        add_faces(&mut data, "slit", |[x, y, _]| x == half && y <= half);
        let before = data.nodes.len();
        let mesh = split(data, &["slit"]);
        // Nodes of the half plane without those on its edge inside the body.
        assert_eq!(mesh.nodes().len() - before, (points - 1) / 2 * points, "{degree:?}");
        for stiffness in [[1e9, 0.0], [1e12, 4e11], [7e15, 7e15]] {
            let setup = Setup { joints: vec![("slit", stiffness)], ..Default::default() };
            let Solved { found, .. } = solve_bonded(&mesh, &field, &setup, |surface| match surface {
                "slit" | "middle" => None,
                "z0" | "z1" => Some(Fixed),
                _ => Some(Traction),
            });
            let case = format!("{degree:?}, {stiffness:?} N/m³");
            let (error, size) = largest_error(&mesh, &found.values, |part, x| field.displacement(part, x));
            assert!(error <= SOLVER_PRECISION * size, "{case}: {error:e} of {size:e} m");
            let pull = field.0.stress * SIZE * SIZE;
            assert_force(found.forces.joints["slit"], [0.0; 3], pull, &case);
            assert_balanced(&found, pull, &case);
        }
    }
}

// A ball in a shell.

/// Radii in m of the joint and of the outer surface. The shell is thin enough for the fields to change little over one of its elements. With an outer radius of 1 m, even the interpolation of the
/// exact fields at the nodes has only an observed order of 2.7 on these meshes.
const INNER: f64 = 0.5;
const OUTER: f64 = 0.7;
/// Young's modulus in Pa and Poisson's ratio of ball and shell.
const ELASTIC: [(f64, f64); 2] = [(200e9, 0.3), (70e9, 0.33)];
/// Normal and tangential stiffness in N/m³. With `k a / E` near one, the jump is about as large as the displacement of the outer surface.
const AROUND: [f64; 2] = [2e11, 1e11];

fn shear_modulus(part: usize) -> f64 {
    let (young, poisson) = ELASTIC[part];
    0.5 * young / (1.0 + poisson)
}

/// Three times the bulk modulus.
fn triple_bulk(part: usize) -> f64 {
    let (young, poisson) = ELASTIC[part];
    young / (1.0 - 2.0 * poisson)
}

/// Solid ball of the radius a in a shell with the outer radius b under the outer pressure p. All displacements are radial (Lamé):
///
/// ```text
/// u₁ = A x ,   σ_r = 3 K₁ A ;     u₂ = (C + D / r³) x ,   σ_r = 3 K₂ C - 4 G₂ D / r³ .
/// ```
///
/// With the pressure q in the joint, `σ_r(a) = -q` and `σ_r(b) = -p` give
///
/// ```text
/// A = -q / (3 K₁) ,     C = (q a³ - p b³) / (3 K₂ (b³ - a³)) ,     D = (q - p) a³ b³ / (4 G₂ (b³ - a³)) .
/// ```
///
/// The law of the joint is `-q = -k_n (u₁ - u₂)`, so `q = k_n a (A - C - D / a³)`, or
///
/// ```text
/// q [1 / (k_n a) + 1 / (3 K₁) + (a³ / (3 K₂) + b³ / (4 G₂)) / (b³ - a³)] = p b³ [1 / (3 K₂) + 1 / (4 G₂)] / (b³ - a³) .
/// ```
struct Squeezed {
    pressure: f64,
    ball: f64,
    shell: [f64; 2],
    /// q in Pa.
    contact: f64,
}

impl Squeezed {
    fn new(pressure: f64) -> Self {
        let (a3, b3) = (INNER.powi(3), OUTER.powi(3));
        let (inner, outer, shear) = (triple_bulk(0), triple_bulk(1), 4.0 * shear_modulus(1));
        let volume = b3 - a3;
        let compliance = 1.0 / (AROUND[0] * INNER) + 1.0 / inner + (a3 / outer + b3 / shear) / volume;
        let contact = pressure * b3 * (1.0 / outer + 1.0 / shear) / volume / compliance;
        let shell = [
            (contact * a3 - pressure * b3) / (outer * volume),
            (contact - pressure) * a3 * b3 / (shear * volume),
        ];
        Self { pressure, ball: -contact / inner, shell, contact }
    }
}

/// Stress for the displacement `h(r) x`, whose gradient is `h I + h' x ⊗ x / r`.
fn radial_stress(material: &Material, x: Vector, h: f64, slope_by_r: f64) -> Tensor {
    material.stress(tensor(|i, j| slope_by_r * x[i] * x[j] + if i == j { h } else { 0.0 }))
}

impl Bonded for Squeezed {
    fn material(&self, part: usize) -> Material {
        let (young, poisson) = ELASTIC[part];
        Material::isotropic(young, poisson)
    }

    fn displacement(&self, part: usize, x: Vector) -> Vector {
        let [c, d] = self.shell;
        scaled(if part == 0 { self.ball } else { c + d / length(x).powi(3) }, x)
    }

    fn stress(&self, part: usize, x: Vector) -> Tensor {
        let ([c, d], r) = (self.shell, length(x));
        let (h, slope_by_r) =
            if part == 0 { (self.ball, 0.0) } else { (c + d / r.powi(3), -3.0 * d / r.powi(5)) };
        radial_stress(&self.material(part), x, h, slope_by_r)
    }
}

/// Torsion about the z axis: `u = g(r) w` with `w = e_z × x = (-y, x, 0)`, or `u_φ = g r sin θ`. The strain `g' / (2 r) (w ⊗ x + x ⊗ w)` has no volume change, the traction on a sphere is `σ e_r = G g' w`, and
/// equilibrium needs the volume force `b = -G (g'' + 4 g' / r) w`. A ball without load would only turn. Here a volume force twists it, and the rotation φ of the outer surface is given:
///
/// ```text
/// g₁ = α + β r² ,   b₁ = -10 G₁ β w ;     g₂ = A + B / r³ ,   b₂ = 0 .
/// ```
///
/// Equal tractions `s w` at the joint, with `s = 2 β a G₁ = -3 G₂ B / a⁴`, give B, the outer surface `A = φ - B / b³`, and the law of the joint `s w = -k_t (g₁ - g₂) w` gives
/// `α = A + B / a³ - s / k_t - β a²`.
///
/// Only the tangential stiffness of the joint holds the ball against rotation. By symmetry, one eighth is enough: at the planes x = 0 and y = 0, the displacement is normal to them, and at z = 0 it lies in the plane.
struct Twisted {
    twist: f64,
    ball: [f64; 2],
    shell: [f64; 2],
}

impl Twisted {
    fn new(twist: f64, bend: f64) -> Self {
        let shear = 2.0 * bend * INNER * shear_modulus(0);
        let b = -shear * INNER.powi(4) / (3.0 * shear_modulus(1));
        let a = twist - b / OUTER.powi(3);
        let alpha = a + b / INNER.powi(3) - shear / AROUND[1] - bend * INNER * INNER;
        Self { twist, ball: [alpha, bend], shell: [a, b] }
    }

    /// Factor s of the traction at the joint in Pa/m.
    fn shear(&self) -> f64 {
        2.0 * self.ball[1] * INNER * shear_modulus(0)
    }

    /// `g` and `g' / r`.
    fn rotation(&self, part: usize, x: Vector) -> [f64; 2] {
        let r = length(x);
        if part == 0 {
            let [alpha, beta] = self.ball;
            return [alpha + beta * r * r, 2.0 * beta];
        }
        let [a, b] = self.shell;
        [a + b / r.powi(3), -3.0 * b / r.powi(5)]
    }
}

/// `e_z × x`.
fn around_z([x, y, _]: Vector) -> Vector {
    [-y, x, 0.0]
}

impl Bonded for Twisted {
    fn material(&self, part: usize) -> Material {
        let (young, poisson) = ELASTIC[part];
        Material::isotropic(young, poisson)
    }

    fn displacement(&self, part: usize, x: Vector) -> Vector {
        scaled(self.rotation(part, x)[0], around_z(x))
    }

    fn stress(&self, part: usize, x: Vector) -> Tensor {
        let (w, slope_by_r) = (around_z(x), self.rotation(part, x)[1]);
        self.material(part).stress(symmetric(tensor(|i, j| slope_by_r * w[i] * x[j])))
    }

    fn body_force(&self, part: usize, x: Vector) -> Vector {
        let [_, beta] = self.ball;
        scaled(if part == 0 { -10.0 * shear_modulus(0) * beta } else { 0.0 }, around_z(x))
    }
}

const PRESSURE: f64 = 1e8;

fn twisted() -> Twisted {
    Twisted::new(1e-3, 1e-3)
}

/// The derivations of [`Squeezed`] and [`Twisted`]: Hooke's law and equilibrium by differences, the law of the joint, and the conditions at the outer surface.
#[test]
fn fields_in_a_ball_with_a_shell_satisfy_their_equations() {
    let (squeezed, twisted) = (Squeezed::new(PRESSURE), twisted());
    for (part, points) in
        [(0, [[0.1, 0.2, 0.3], [0.3, 0.1, 0.05]]), (1, [[0.3, 0.4, 0.25], [0.05, 0.2, 0.6]])]
    {
        assert_equations(&squeezed, part, &points, 1e-4);
        assert_equations(&twisted, part, &points, 1e-4);
    }
    for direction in [[1.0, 2.0, 2.0], [2.0, -1.0, 2.0], [3.0, 1.0, 0.5]] {
        let n = unit(direction);
        assert_joint(&squeezed, AROUND, scaled(INNER, n), n);
        assert_joint(&twisted, AROUND, scaled(INNER, n), n);
        let outside = scaled(OUTER, n);
        let load = apply(squeezed.stress(1, outside), n);
        assert!(length(difference(load, scaled(-squeezed.pressure, n))) <= 1e-12 * PRESSURE, "{load:?} Pa");
        let turned = twisted.displacement(1, outside);
        assert!(
            length(difference(turned, scaled(twisted.twist, around_z(outside)))) <= 1e-15,
            "{turned:?} m"
        );
    }
    // Values of a separate program, which solves the three conditions as a linear system.
    let [c, d] = squeezed.shell;
    for (found, expected) in [(squeezed.ball, -1.519_522_17e-4), (c, -5.526_222_41e-4), (d, -4.488_638_24e-5)]
    {
        assert!((found / expected - 1.0).abs() < 1e-8, "{found} instead of {expected}");
    }
}

/// One eighth of a ball in a shell: [`cored_octant`] with the outer radius moved to [`OUTER`]. The flat faces of both parts are surfaces of their own, like `core_x0`.
fn ball_in_shell(degree: Degree, cells: usize) -> Mesh {
    let mut data = cored_octant(degree, cells);
    data.surfaces.retain(|(name, _)| ["joint", "outer"].contains(&name.as_str()));
    for (d, plane) in ["x0", "y0", "z0"].into_iter().enumerate() {
        // Rounding of a radius.
        const MARGIN: f64 = 1e-9;
        add_faces(&mut data, &format!("core_{plane}"), |x| x[d] == 0.0 && length(x) < INNER + MARGIN);
        add_faces(&mut data, &format!("shell_{plane}"), |x| x[d] == 0.0 && length(x) > INNER - MARGIN);
    }
    let thinner = |x: Vector| {
        let r = length(x);
        if r <= INNER { x } else { scaled((INNER + (r - INNER) * (OUTER - INNER) / (1.0 - INNER)) / r, x) }
    };
    split(moved(data, thinner), &["joint"])
}

/// Solves one of the fields on meshes with the given numbers of cells and checks the orders on the finest pair: 2 for linear and 3 for quadratic elements in the L2 norm, as without a joint. Flat faces deviate from the
/// sphere by a distance of second order, curved ones of at least third order. Their normals are wrong by one order less, which mixes the normal and the tangential stiffness, but only the square of this error enters.
///
/// The force through the joint is an integral over it, where the trace inequality guarantees half an order less. `through` is the exact one.
///
/// A separate program without common code gives 1.92 and 1.94 for linear elements between 12 and 24 cells, and 2.97 for quadratic ones between 6 and 12 for both fields. The force has the orders 1.96 to
/// 1.99 and 3.8 to 3.9.
fn check_ball(
    name: &str,
    degree: Degree,
    cells: [usize; 2],
    field: &impl Bonded,
    pressure: Option<f64>,
    through: Vector,
    condition: impl Fn(&str) -> Option<Condition>,
) {
    let errors = cells.map(|n| {
        let mesh = ball_in_shell(degree, n);
        let pressures = pressure.map(|p| ("outer", p)).into_iter().collect();
        let setup = Setup { joints: vec![("joint", AROUND)], pressures, ..Default::default() };
        let Solved { found, stresses } = solve_bonded(&mesh, field, &setup, &condition);
        let case = format!("{name}, {degree:?}, {n} cells");
        assert_balanced(&found, length(through), &case);
        let [error, _] = l2_errors(&mesh, field, &found.values, &stresses);
        let [size, _] = l2_errors(&mesh, field, &vec![[0.0; 3]; found.values.len()], &stresses);
        let of_force = length(difference(found.forces.joints["joint"], through)) / length(through);
        [error / size, of_force]
    });
    let [[coarse, rough], [fine, close]] = errors;
    let order = orders(&[coarse, fine], &cells)[0];
    let of_force = orders(&[rough, close], &cells)[0];
    println!(
        "{name}, {degree:?}, {cells:?} cells: displacement {}, order {order:.2}, force {}, order {of_force:.2}",
        short(&[coarse, fine]),
        short(&[rough, close])
    );
    let expected = if degree == Degree::Linear { 2.0 } else { 3.0 };
    assert!((order - expected).abs() < 0.15, "{name}, {degree:?}: order {order}");
    assert!(of_force > expected - 0.5 - 0.15, "{name}, {degree:?}: order {of_force} of the force");
    // A joint that is wrong by 1 % changes the exact displacement by 0.4 %, and the finest meshes of quadratic elements resolve this.
    let limit = if degree == Degree::Linear { 1e-2 } else { 5e-4 };
    assert!(fine <= limit, "{name}, {degree:?}: error {fine:e}");
}

/// The normal stiffness: a ball in a shell under pressure. Three planes of symmetry hold both parts. The pressure q on the eighth of the sphere gives the force `-q π a² / 4` along each axis, because the projection of this
/// surface is a quarter of a disc.
fn check_squeezed(degree: Degree, cells: [usize; 2]) {
    let field = Squeezed::new(PRESSURE);
    let through = [-field.contact * PI * INNER * INNER / 4.0; 3];
    let [x, y, z] = IDENTITY;
    check_ball("pressure", degree, cells, &field, Some(field.pressure), through, |surface| {
        match surface.split_once('_') {
            Some((_, "x0")) => Some(Along(vec![x])),
            Some((_, "y0")) => Some(Along(vec![y])),
            Some((_, "z0")) => Some(Along(vec![z])),
            _ => None,
        }
    });
}

/// The tangential stiffness: see [`Twisted`]. The integral of x or y over the eighth of the sphere is `π a³ / 4`.
fn check_twisted(degree: Degree, cells: [usize; 2]) {
    let field = twisted();
    let through = scaled(field.shear() * PI * INNER.powi(3) / 4.0, [-1.0, 1.0, 0.0]);
    let [x, y, z] = IDENTITY;
    check_ball("torsion", degree, cells, &field, None, through, |surface| match surface.split_once('_') {
        Some((_, "x0")) => Some(Along(vec![y, z])),
        Some((_, "y0")) => Some(Along(vec![x, z])),
        Some((_, "z0")) => Some(Along(vec![z])),
        _ if surface == "outer" => Some(Fixed),
        _ => None,
    });
}

#[test]
fn a_ball_in_a_shell_under_pressure_converges() {
    check_squeezed(Degree::Linear, [12, 24]);
    check_squeezed(Degree::Quadratic, [6, 12]);
}

#[test]
fn a_ball_in_a_shell_under_torsion_converges() {
    check_twisted(Degree::Linear, [12, 24]);
    check_twisted(Degree::Quadratic, [6, 12]);
}

#[test]
#[ignore = "slow: factorizes 30 000 unknowns four times"]
fn orders_around_a_ball_hold_under_further_refinement() {
    check_squeezed(Degree::Quadratic, [9, 18]);
    check_twisted(Degree::Quadratic, [9, 18]);
}

/// The outer surface of a shell moves rigidly, and the ball in it must follow without any force, although only the curved joint holds it. Every element contains a rigid motion, also a curved one. At the joint, both sides have
/// the same displacement, so that a motion is not exact if nodes of different places are connected, or if a side moves with a part of its motion only.
///
/// The force is relative to `k_n A |u|`, that of a joint whose other side does not move. Rounding of the displacement gives some units of `ε` of it.
#[test]
fn rigid_motions_across_a_curved_joint_need_no_force() {
    const AMPLITUDE: f64 = 1e-3;
    let area = 0.5 * PI * INNER * INNER;
    for degree in DEGREES {
        let mesh = ball_in_shell(degree, 6);
        for (name, core) in [
            ("isotropic", Material::isotropic(200e9, 0.3)),
            ("orthotropic", Material::orthotropic(material_axes())),
        ] {
            // k a / E of the shell.
            for ratio in [1.0, 1e3] {
                let normal = ratio * ELASTIC[1].0 / INNER;
                let shell = Material::isotropic(ELASTIC[1].0, ELASTIC[1].1);
                let model = ElasticModel {
                    elasticities: named([("core", core.elasticity()), ("shell", shell.elasticity())]),
                    supports: named([("outer", Support::fixed())]),
                    joints: named([("joint", joint([normal, 0.3 * normal]))]),
                    ..Default::default()
                };
                let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
                for i in 0..6 {
                    let axis = scaled(AMPLITUDE, IDENTITY[i % 3]);
                    let centre = [0.3, -0.2, 0.5];
                    let motion = if i < 3 {
                        Rigid { shift: axis, turn: [0.0; 3], centre }
                    } else {
                        Rigid { shift: [0.0; 3], turn: axis, centre }
                    };
                    let case = format!("{degree:?}, {name}, k a / E = {ratio}, {motion:?}");
                    let exact = |x: Vector| motion.at(x);
                    let displacements = named([("outer", VectorValue::Function(&exact))]);
                    let found = problem
                        .solve(&ElasticLoads { displacements, ..Default::default() })
                        .expect("valid loads");
                    let (error, size) = largest_error(&mesh, &found.values, |_, x| motion.at(x));
                    assert!(error <= SOLVER_PRECISION * size, "{case}: {error:e} of {size:e} m");
                    let scale = normal * area * size;
                    assert_force(found.forces.joints["joint"], [0.0; 3], scale, &case);
                    assert_force(found.forces.supports["outer"], [0.0; 3], scale, &case);
                }
            }
        }
    }
}

// Supports.

/// A block on the planes through the centre of a cube that are perpendicular to the `axes`, and a base around it, which is the first region. Each plane between them is a split surface, `on_x`, `on_y` or `on_z`. The outer faces of the block
/// opposite to them are `push_x`, `push_y` and `push_z`. Everything is turned by `turn`.
struct Seated {
    mesh: Mesh,
    joints: Vec<&'static str>,
}

impl Seated {
    const SIZE: f64 = 0.04;
    /// `k h / E` is 1 for cells of 10 mm.
    const STIFFNESS: f64 = 7e12;

    fn new(degree: Degree, axes: &[usize], turn: Tensor) -> Self {
        let planes = [0.0, 0.25, 0.5, 0.75, 1.0].map(|v| Self::SIZE * v);
        let half = planes[2];
        let is_above = |x: Vector, except: Option<usize>, strict: bool| {
            axes.iter().all(|&d| Some(d) == except || if strict { x[d] > half } else { x[d] >= half })
        };
        let data = grid(degree, [&planes; 3]);
        let mut data = divide(data, ["base", "block"], "joint", |x| is_above(x, None, true));
        data.surfaces.retain(|(name, _)| name != "joint");
        let mut joints = Vec::new();
        for &d in axes {
            let name = ["on_x", "on_y", "on_z"][d];
            add_faces(&mut data, name, |x| x[d] == half && is_above(x, Some(d), false));
            let push = ["push_x", "push_y", "push_z"][d];
            add_part(&mut data, ["x1", "y1", "z1"][d], push, |x| is_above(x, Some(d), true));
            joints.push(name);
        }
        add_part(&mut data, "x0", "clamp", |x| !is_above(x, None, true));
        Self { mesh: split(moved(data, |x| apply(turn, x)), &joints), joints }
    }

    /// The base is fixed at its part of the plane x = 0, `clamp`, and only the joints hold the block.
    fn model(&self, tangential: f64) -> ElasticModel {
        let material = Material::isotropic(70e9, 0.33);
        ElasticModel {
            elasticities: named([("base", material.elasticity()), ("block", material.elasticity())]),
            supports: named([("clamp", Support::fixed())]),
            joints: named(self.joints.iter().map(|&name| (name, joint([Self::STIFFNESS, tangential])))),
            ..Default::default()
        }
    }

    fn check(&self, tangential: f64) -> Result<(), ElasticError> {
        Elastostatics::new(&self.mesh, &self.model(tangential), &SparseCholesky).map(|_| ())
    }
}

/// Without tangential stiffness, a block on one flat face can slide in two directions and turn about the normal. On two perpendicular faces it can slide along their common edge, and three hold it. With tangential stiffness, one face is enough, and
/// how small it is does not matter.
#[test]
fn joints_without_tangential_stiffness_leave_parts_free() {
    for degree in DEGREES {
        for turn in [IDENTITY, body_axes()] {
            let normal = |d: usize| apply(turn, IDENTITY[d]);
            for (axes, count) in [(&[0][..], 3), (&[2], 3), (&[0, 1], 1), (&[1, 2], 1), (&[0, 1, 2], 0)] {
                let case = format!("{degree:?}, faces across the axes {axes:?} of {turn:?}");
                let seated = Seated::new(degree, axes, turn);
                for tangential in [1.0, 1e-6].map(|share| share * Seated::STIFFNESS) {
                    assert_eq!(seated.check(tangential), Ok(()), "{case}, {tangential:e} N/m³");
                }
                let motions = match seated.check(0.0) {
                    Ok(()) => Vec::new(),
                    Err(ElasticError::Free { regions, motions, .. }) => {
                        assert_eq!(regions, ["block"], "{case}");
                        motions
                    }
                    Err(other) => panic!("{case}: {other:?}"),
                };
                assert_eq!(motions.len(), count, "{case}: {motions:?}");
                let mut slides = Vec::new();
                for motion in &motions {
                    match motion {
                        RigidMotion::Translation { direction } => slides.push(*direction),
                        RigidMotion::Rotation { axis, .. } => {
                            let sine = length(cross(*axis, normal(axes[0])));
                            assert!(count == 3 && sine < 1e-9, "{case}: {motion:?}");
                        }
                        other => panic!("{case}: {other:?}"),
                    }
                }
                assert_eq!(slides.len(), [0, 1, 1, 2][count], "{case}: {motions:?}");
                for slide in &slides {
                    assert!((length(*slide) - 1.0).abs() < 1e-12, "{case}: {slide:?} is no unit vector");
                    for &d in axes {
                        assert!(dot(*slide, normal(d)).abs() < 1e-9, "{case}: {slide:?} leaves a face");
                    }
                }
                if let [a, b] = slides[..] {
                    assert!(length(cross(a, b)) > 0.1, "{case}: {a:?} and {b:?} are the same motion");
                }
            }
        }
    }
}

/// A block in a corner of three planes that carry only normal forces is statically determinate: each joint passes the pressure on the opposite face to the base, and nothing else, whatever the deformation. The base
/// is the first region, so that each force is the one that acts on it.
#[test]
fn three_planes_carry_one_force_each() {
    const PRESSURES: Vector = [2e6, 3e6, 5e6];
    for degree in DEGREES {
        for turn in [IDENTITY, body_axes()] {
            let seated = Seated::new(degree, &[0, 1, 2], turn);
            let problem =
                Elastostatics::new(&seated.mesh, &seated.model(0.0), &SparseCholesky).expect("valid model");
            let pressures = ["push_x", "push_y", "push_z"].into_iter().zip(PRESSURES.map(Value::Uniform));
            let found = problem
                .solve(&ElasticLoads { pressures: named(pressures), ..Default::default() })
                .expect("valid loads");
            let area = 0.25 * Seated::SIZE * Seated::SIZE;
            let scale = PRESSURES[2] * area;
            let case = format!("{degree:?}, {turn:?}");
            assert_eq!(found.forces.joints.len(), 3, "{case}");
            for (d, name) in ["on_x", "on_y", "on_z"].into_iter().enumerate() {
                let expected = apply(turn, scaled(-PRESSURES[d] * area, IDENTITY[d]));
                assert_force(found.forces.joints[name], expected, scale, &format!("{case}: {name}"));
            }
            assert_balanced(&found, scale, &case);
        }
    }
}

/// A joint needs a split surface and a stiffness that can hold something. Zero is valid only along the face.
#[test]
fn invalid_joints_are_errors() {
    let data =
        divide(grid(Degree::Linear, [&[0.0, 1.0, 2.0]; 3]), ["lower", "upper"], "glue", |x| x[2] > 1.0);
    let whole = Mesh::new(data.clone()).expect("valid mesh");
    let open = split(data, &["glue"]);
    let check = |mesh: &Mesh, name: &'static str, stiffness: [f64; 2]| {
        let elasticity = Material::isotropic(70e9, 0.33).elasticity();
        let model = ElasticModel {
            elasticities: named([("lower", elasticity.clone()), ("upper", elasticity)]),
            supports: named([("z0", Support::fixed())]),
            joints: named([(name, joint(stiffness))]),
            ..Default::default()
        };
        Elastostatics::new(mesh, &model, &SparseCholesky).map(|_| ())
    };
    assert_eq!(check(&open, "glue", [1e12, 3e11]), Ok(()));
    assert_eq!(check(&whole, "glue", [1e12, 3e11]), Err(ElasticError::NotSplit("glue".into())));
    // A surface on the boundary has only one side.
    assert_eq!(check(&open, "z1", [1e12, 3e11]), Err(ElasticError::NotSplit("z1".into())));
    for stiffness in [
        [0.0, 1e12],
        [-1e12, 1e12],
        [f64::NAN, 1e12],
        [f64::INFINITY, 1e12],
        [1e12, -1.0],
        [1e12, f64::NAN],
        [1e12, f64::INFINITY],
    ] {
        let result = check(&open, "glue", stiffness);
        assert!(matches!(result, Err(ElasticError::JointStiffness { .. })), "{stiffness:?}: {result:?}");
    }
}

// A thin layer.

/// A plate of steel, glued on one of aluminium that is clamped at one end, under a uniform pressure with shear. Displacement of both plates at the nodes of their elements, in the order of the mesh, with the glue as a joint of the given stiffness, or as a layer with elements of
/// its own of the given thickness.
///
/// The layer has the moduli `λ + 2 μ = k_n t` and `μ = k_t t`, so that it is as stiff as the joint for every thickness t.
fn glued_plates(stiffness: [f64; 2], thickness: Option<f64>) -> Vec<Vector> {
    const LENGTH: f64 = 0.04;
    const WIDTH: f64 = 0.02;
    let divided = |size: f64, n: usize| (0..=n).map(|i| size * i as f64 / n as f64).collect::<Vec<_>>();
    let (x, y) = (divided(LENGTH, 12), divided(WIDTH, 6));
    let lift = thickness.unwrap_or(0.0);
    let mut z = vec![-0.006, -0.003, 0.0];
    z.extend(thickness);
    z.extend([0.002, 0.004].map(|z| z + lift));

    let mut data = grid(Degree::Quadratic, [&x, &y, &z]);
    let height = |e: usize| data.elements.nodes(e)[..4].iter().map(|&n| data.nodes[n][2]).sum::<f64>() / 4.0;
    let between = |low: f64, high: f64| -> Vec<usize> {
        (0..data.elements.len()).filter(|&e| (low..high).contains(&height(e))).collect()
    };
    let mut regions =
        vec![("lower".to_owned(), between(-1.0, 0.0)), ("upper".to_owned(), between(lift, 1.0))];
    let mut elasticities = named([
        ("lower", Material::isotropic(70e9, 0.33).elasticity()),
        ("upper", Material::isotropic(200e9, 0.25).elasticity()),
    ]);
    if let Some(t) = thickness {
        regions.push(("layer".to_owned(), between(0.0, t)));
        let shear = stiffness[1] * t;
        let lame = stiffness[0] * t - 2.0 * shear;
        let young = shear * (3.0 * lame + 2.0 * shear) / (lame + shear);
        let layer = Material::isotropic(young, 0.5 * lame / (lame + shear));
        elasticities.insert("layer".to_owned(), layer.elasticity());
    }
    data.regions = regions;
    add_part(&mut data, "x0", "clamp", |x| x[2] < 0.0);
    let mut joints = BTreeMap::new();
    let mesh = if thickness.is_none() {
        add_faces(&mut data, "glue", |x| x[2] == 0.0);
        joints.insert("glue".to_owned(), joint(stiffness));
        split(data, &["glue"])
    } else {
        Mesh::new(data).expect("valid mesh")
    };

    let model = ElasticModel {
        elasticities,
        joints,
        supports: named([("clamp", Support::fixed())]),
        ..Default::default()
    };
    let loads = ElasticLoads {
        tractions: named([("z1", VectorValue::Uniform([2e5, -1e5, -3e5]))]),
        ..Default::default()
    };
    let problem = Elastostatics::new(&mesh, &model, &SparseCholesky).expect("valid model");
    let found = problem.solve(&loads).expect("valid loads");
    let is_plate = |&e: &usize| mesh.regions()[mesh.element_regions()[e]].name() != "layer";
    let plates = (0..mesh.elements().len()).filter(is_plate);
    plates.flat_map(|e| mesh.elements().nodes(e).iter().map(|&n| found.values[n])).collect()
}

/// A joint is the limit of a thin layer between `s = 0` and t whose moduli λ and μ fall in proportion to its thickness t, so that `k_n = (λ + 2 μ) / t` and `k_t = μ / t` stay the same.
///
/// The derivative of the displacement through the layer is the jump over t, and its traction, with the gradient ∇ and the displacement v along the layer,
///
/// ```text
/// σ_s = (λ + 2 μ) ∂u_s/∂s + λ ∇·v = k_n [u_s] + O(t) ,     τ = μ (∂v/∂s + ∇u_s) = k_t [v] + O(t) .
/// ```
///
/// The stress along the layer, such as `λ ∂u_s/∂s`, is finite, and equilibrium changes the traction from one side to the other by t times its derivative along the layer. Near the free edge, this expansion is wrong over a
/// width of about t, which contributes another factor t. Finally, the upper plate lies higher by t. So all differences from the joint are of the first order in t, with second-order remainders, and no other limit than the joint with exactly these stiffnesses is
/// possible: 1 % in the normal and in the tangential stiffness changes the displacement by 5.5e-4 and 1.2e-3.
///
/// Both models have the same elements in the plates. The linear term vanishes in `2 u(t/2) - u(t)`, which has to agree with the joint. What remains is the term in t² and an error that does not depend on t: inside an
/// element of the layer the displacement is quadratic, and cannot follow a jump that is quadratic along the layer and grows through it. It decreases with the size of the elements. A separate program gives orders of 0.94 and 0.96 in t for the
/// thicknesses here, and remainders of 1.8e-3 and 6e-4 of the displacement. On a mesh with cells of 5 instead of 3.3 mm, the latter is 1.1e-3. Linear elements are not useful for this, because they
/// are much too stiff in such a layer.
#[test]
fn a_joint_is_the_limit_of_a_thin_layer() {
    const STIFFNESS: [f64; 2] = [2e12, 4e11];
    let joined = glued_plates(STIFFNESS, None);
    let size = largest(joined.iter().copied());
    let deviation = |values: &[Vector]| {
        assert_eq!(values.len(), joined.len(), "the same elements");
        largest(values.iter().zip(&joined).map(|(&a, &b)| difference(a, b))) / size
    };
    let layers = [8e-4, 4e-4, 2e-4].map(|t| glued_plates(STIFFNESS, Some(t)));
    let deviations = [0, 1, 2].map(|i| deviation(&layers[i]));
    let limits = [0, 1].map(|i| {
        let values = layers[i].iter().zip(&layers[i + 1]);
        deviation(&values.map(|(&a, &b)| difference(scaled(2.0, b), a)).collect::<Vec<_>>())
    });
    let orders = [0, 1].map(|i| (deviations[i] / deviations[i + 1]).log2());
    println!(
        "layer: {}, orders {orders:.2?}, without the linear term {}",
        short(&deviations),
        short(&limits)
    );
    // Far from negligible: with bonded plates, the displacement differs by 63 %.
    let bonded = deviation(&glued_plates(STIFFNESS.map(|k| 1e6 * k), None));
    assert!(bonded > 0.5, "{bonded}");
    assert!(orders.iter().all(|order| (order - 1.0).abs() < 0.15), "{orders:?}");
    assert!(limits[0] <= 3e-3 && limits[1] <= 1e-3, "{limits:?}");
}

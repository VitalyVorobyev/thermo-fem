//! Exact solutions of elasticity in bodies whose parts are tied or connected by elastic joints, and comparisons with them.
//!
//! Every field is given for each part, because stress and strain jump at an interface. Derivations are checked by central differences
//! ([`assert_equations`], [`assert_bond`]), which use only the displacement and Hooke's law.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::BTreeMap;

use thermo_fem::elastic::{
    Displacement, ElasticJoint, ElasticLoads, ElasticModel, Elastostatics, Formulation, Support, VectorValue,
};
use thermo_fem::element::quadrature::{QuadraturePoint, TRI_7};
use thermo_fem::element::{ReferenceElement, Tet4, Tet10, Tri3, Tri6, map_surface, map_volume};
use thermo_fem::linsolve::{MAX_BACKWARD_ERROR, SparseCholesky};
use thermo_fem::material::Expansion;
use thermo_fem::mesh::{Elements, Facet, Mesh, MeshData, MeshError, TiedSurfaces};
use thermo_fem::thermal::Value;

use crate::elasticity::{
    IDENTITY, Material, Tensor, Vector, add_node, along, apply, corner_values, cross, difference, dot,
    length, scaled, stress_points, sum, symmetric, tensor, transposed, voigt,
};
use crate::exact::{Condition, Ring, STRESS_FREE, free_expansion};
use crate::meshes::Degree;
use crate::quadrature::tetrahedron;
use crate::ties::{Frame, unit};

/// Stress in Pa at the points of every element, in Voigt order.
pub type Stresses = Vec<[[f64; 6]; 4]>;
/// Node sets that are held, with the directions.
pub type Points = Vec<(&'static str, Vec<Vector>)>;

/// Solution of the equations of elasticity in a body of several parts, which are the regions of the mesh in their order.
pub trait Bonded: Sync {
    /// Elasticity of a part.
    fn material(&self, part: usize) -> Material;
    /// In m.
    fn displacement(&self, part: usize, x: Vector) -> Vector;
    /// In Pa.
    fn stress(&self, part: usize, x: Vector) -> Tensor;
    /// In N/m³.
    fn body_force(&self, _part: usize, _x: Vector) -> Vector {
        [0.0; 3]
    }
    /// Thermal expansion in 1/K, the same in all directions.
    fn expansion(&self, _part: usize) -> f64 {
        0.0
    }
    /// Temperature above [`STRESS_FREE`] in K, if the field has any.
    fn warming(&self, _x: Vector) -> Option<f64> {
        None
    }
    /// Size of the strains or rotations of a field without stress. With Young's modulus, it gives the scale for errors of the stress.
    fn strain_scale(&self) -> f64 {
        0.0
    }
}

// Solving.

/// Result for one field.
pub struct Solved {
    /// Solution of the library.
    pub found: Displacement,
    /// Its stress.
    pub stresses: Stresses,
}

/// What holds and loads a body besides the conditions of its flat surfaces.
#[derive(Debug, Clone, Default)]
pub struct Setup<'a> {
    /// Formulation of every part. Without any, all are standard.
    pub formulations: &'a [Formulation],
    /// Node sets held with the exact displacement.
    pub points: Points,
    /// Uniform pressures in Pa on surfaces, which may be curved.
    pub pressures: Vec<(&'static str, f64)>,
    /// Normal and tangential stiffness in N/m³ of the joints at split surfaces.
    pub joints: Vec<(&'static str, [f64; 2])>,
}

/// Region to which the first face of a surface belongs, on the side of its normal, or the first node of a node set, or the region itself.
///
/// # Panics
/// If there is no group of this name.
pub fn part_of(mesh: &Mesh, name: &str) -> usize {
    if let Some(surface) = mesh.surface(name) {
        return mesh.element_regions()[surface.facets()[0].face.element];
    }
    if let Some(set) = mesh.node_set(name) {
        let has = |&e: &usize| mesh.elements().nodes(e).contains(&set.nodes()[0]);
        let element = (0..mesh.elements().len()).find(has).expect("every node belongs to an element");
        return mesh.element_regions()[element];
    }
    mesh.regions().iter().position(|region| region.name() == name).expect("existing group")
}

/// Normal out of the body of a flat surface.
///
/// # Panics
/// If there is no such surface on the boundary.
pub fn normal_of(mesh: &Mesh, surface: &str) -> Vector {
    let surface = mesh.surface(surface).expect("existing surface");
    unit(mesh.area_vector(surface).expect("on the boundary"))
}

/// Whether a surface belongs to a tie.
pub fn is_tied(mesh: &Mesh, surface: &str) -> bool {
    mesh.ties().iter().any(|tie| [tie.dependent(), tie.independent()].contains(&surface))
}

/// Solves for an exact field. `condition` tells for each surface that is not tied how it is held or loaded with the values of the field; such a surface must be
/// flat. Surfaces without a condition are free or have a pressure.
///
/// # Panics
/// If the problem cannot be solved.
pub fn solve_bonded(
    mesh: &Mesh,
    exact: &impl Bonded,
    setup: &Setup<'_>,
    condition: impl Fn(&str) -> Option<Condition>,
) -> Solved {
    type Function<'a> = Box<dyn Fn(Vector) -> Vector + Sync + 'a>;
    type Scalar<'a> = Box<dyn Fn(Vector) -> f64 + Sync + 'a>;
    let mut model = ElasticModel::default();
    let mut forces: Vec<Function<'_>> = Vec::new();
    for (p, region) in mesh.regions().iter().enumerate() {
        let name = region.name().to_owned();
        model.elasticities.insert(name.clone(), exact.material(p).elasticity());
        if let Some(&formulation) = setup.formulations.get(p) {
            model.formulations.insert(name.clone(), formulation);
        }
        model
            .expansions
            .insert(name.clone(), Expansion::isotropic(exact.expansion(p)).expect("finite expansion"));
        model.stress_free_temperatures.insert(name, STRESS_FREE);
        forces.push(Box::new(move |x| exact.body_force(p, x)));
    }
    for &(name, [normal, tangential]) in &setup.joints {
        model.joints.insert(name.to_owned(), ElasticJoint { normal, tangential });
    }
    let mut displacements: Vec<(String, Function<'_>)> = Vec::new();
    let mut tractions: Vec<(String, Function<'_>)> = Vec::new();
    let mut pressures: Vec<(String, Scalar<'_>)> = Vec::new();
    for surface in mesh.surfaces().iter().filter(|surface| !is_tied(mesh, surface.name())) {
        let name = surface.name();
        let Some(condition) = condition(name) else { continue };
        let (p, n) = (part_of(mesh, name), normal_of(mesh, name));
        let support = match &condition {
            Condition::Fixed => Some(Support::fixed()),
            Condition::Along(directions) => Some(along(directions)),
            _ => None,
        };
        if let Some(support) = support {
            model.supports.insert(name.to_owned(), support);
            displacements.push((name.to_owned(), Box::new(move |x| exact.displacement(p, x))));
        }
        let traction = move |x| apply(exact.stress(p, x), n);
        match condition {
            Condition::Fixed => {}
            Condition::Pressure => {
                pressures.push((name.to_owned(), Box::new(move |x| -dot(n, traction(x)))));
                let rest = move |x| difference(traction(x), scaled(dot(n, traction(x)), n));
                tractions.push((name.to_owned(), Box::new(rest)));
            }
            condition => {
                let rest = move |x| difference(traction(x), condition.carried(traction(x)));
                tractions.push((name.to_owned(), Box::new(rest)));
            }
        }
    }
    for (name, directions) in &setup.points {
        let p = part_of(mesh, name);
        model.supports.insert((*name).to_owned(), along(directions));
        displacements.push(((*name).to_owned(), Box::new(move |x| exact.displacement(p, x))));
    }
    for &(name, value) in &setup.pressures {
        pressures.push((name.to_owned(), Box::new(move |_| value)));
    }
    let temperature: Option<Vec<f64>> =
        mesh.nodes().iter().map(|&x| exact.warming(x).map(|by| STRESS_FREE + by)).collect();

    fn vectors<'a>(from: &'a [(String, Function<'_>)]) -> BTreeMap<String, VectorValue<'a>> {
        from.iter().map(|(name, value)| (name.clone(), VectorValue::Function(value.as_ref()))).collect()
    }
    let loads = ElasticLoads {
        displacements: vectors(&displacements),
        tractions: vectors(&tractions),
        pressures: pressures.iter().map(|(name, p)| (name.clone(), Value::Function(p.as_ref()))).collect(),
        body_forces: mesh
            .regions()
            .iter()
            .zip(&forces)
            .map(|(region, force)| (region.name().to_owned(), VectorValue::Function(force.as_ref())))
            .collect(),
        temperature: temperature.as_deref(),
        ..Default::default()
    };
    let problem = Elastostatics::new(mesh, &model, &SparseCholesky).expect("valid model");
    let found = problem.solve(&loads).expect("valid loads");
    let stresses = problem.stresses(&found, temperature.as_deref()).expect("a value per node");
    Solved { found, stresses }
}

/// Node sets at three points of a body that prevent its rigid motions and nothing else: the first is held in all directions, the second at right angles to the line from the first one,
/// and the third at right angles to the plane of all three.
pub fn hold_at(data: &mut MeshData, points: [Vector; 3]) -> Points {
    let names = ["point_0", "point_1", "point_2"];
    for (name, x) in names.into_iter().zip(points) {
        add_node(data, name, x);
    }
    let [_, across, n] = axes_of(points);
    names.into_iter().zip([IDENTITY.to_vec(), vec![across, n], vec![n]]).collect()
}

/// Axes along the line from the first to the second point, across it in the plane of all three, and along the normal of this plane.
fn axes_of([a, b, c]: [Vector; 3]) -> [Vector; 3] {
    let t = unit(difference(b, a));
    let n = unit(cross(t, difference(c, a)));
    [t, cross(n, t), n]
}

/// Reactions of the supports of [`hold_at`] to one force at the point `at`, from the balance of forces and moments alone.
///
/// With `p = x₁ - x₀ = L t`, `q = x₂ - x₀` and the axes `t`, `m = n × t` and n, the second point carries `R₁ = a m + b n` and the third `R₂ = c n`. The moments about the first point,
/// `M = (at - x₀) × F`, vanish with them: `L t × (a m + b n) + q × c n + M = 0`. Since `t × m = n`, `t × n = -m` and `q × n = q_m t - q_t m`,
///
/// ```text
/// c = -M_t / q_m ,     a = -M_n / L ,     b = (M_m - q_t c) / L ,     R₀ = -F - R₁ - R₂ .
/// ```
pub fn reactions(points: [Vector; 3], force: Vector, at: Vector) -> [Vector; 3] {
    let [t, m, n] = axes_of(points);
    let span = length(difference(points[1], points[0]));
    let q = difference(points[2], points[0]);
    let moment = cross(difference(at, points[0]), force);
    let c = -dot(moment, t) / dot(q, m);
    let a = -dot(moment, n) / span;
    let b = (dot(moment, m) - dot(q, t) * c) / span;
    let (second, third) = (sum([scaled(a, m), scaled(b, n)]), scaled(c, n));
    [scaled(-1.0, sum([force, second, third])), second, third]
}

// Comparison.

/// `∫ σ dA` over the faces of a surface, with the normals out of their elements, by a rule of degree 5. `stress` takes the index of the region.
///
/// # Panics
/// If there is no such surface.
pub fn resultant(mesh: &Mesh, surface: &str, stress: impl Fn(usize, Vector) -> Tensor) -> Vector {
    fn of_face<T: ReferenceElement<2, N>, const N: usize>(
        mesh: &Mesh,
        facet: &Facet,
        stress: impl Fn(Vector) -> Tensor,
    ) -> Vector {
        let nodes: Vec<_> = mesh.face_nodes(facet.face).map(|n| mesh.nodes()[n]).collect();
        let nodes: [Vector; N] = nodes.try_into().expect("nodes of a face");
        sum(TRI_7.points.iter().map(|point| {
            let x = sum(T::values(point.xi).into_iter().zip(nodes).map(|(share, x)| scaled(share, x)));
            scaled(point.weight, apply(stress(x), map_surface::<T, N>(&nodes, point.xi).area_vector))
        }))
    }
    let facets = mesh.surface(surface).expect("existing surface").facets().iter();
    sum(facets.map(|facet| {
        let part = mesh.element_regions()[facet.face.element];
        match mesh.elements() {
            Elements::Tet4(_) => of_face::<Tri3, 3>(mesh, facet, |x| stress(part, x)),
            Elements::Tet10(_) => of_face::<Tri6, 6>(mesh, facet, |x| stress(part, x)),
        }
    }))
}

/// Number of the body of every region. Regions with common nodes are one body, and so are those on both sides of a split surface, whose nodes have the same tags.
fn bodies(mesh: &Mesh) -> Vec<usize> {
    let mut bodies: Vec<usize> = (0..mesh.regions().len()).collect();
    let mut first: BTreeMap<u64, usize> = BTreeMap::new();
    for (e, &region) in mesh.element_regions().iter().enumerate() {
        for &n in mesh.elements().nodes(e) {
            let other = *first.entry(mesh.node_tags()[n]).or_insert(region);
            let (a, b) = (bodies[other], bodies[region]);
            if a != b {
                bodies.iter_mut().filter(|body| **body == b).for_each(|body| *body = a);
            }
        }
    }
    bodies
}

/// Largest force in N that is left when all forces on a body are added, with those through its ties, and the one that is left of the whole assembly.
///
/// It is zero on every mesh, whatever the error of the solution. A uniform displacement of one body satisfies the equations of its elements, and the
/// condition of a tie only passes forces from one side to the other, because a uniform displacement of both satisfies it.
pub fn imbalance(mesh: &Mesh, found: &Displacement) -> f64 {
    let (bodies, forces) = (bodies(mesh), &found.forces);
    let mut rest = vec![[0.0; 3]; mesh.regions().len()];
    let mut add = |part: usize, force: Vector| rest[bodies[part]] = sum([rest[bodies[part]], force]);
    let outside = [
        &forces.supports,
        &forces.pressures,
        &forces.tractions,
        &forces.forces,
        &forces.body_forces,
        &forces.gravity,
    ];
    for (name, &force) in outside.into_iter().flatten() {
        add(part_of(mesh, name), force);
    }
    for tie in mesh.ties() {
        let through = forces.ties[tie.name()];
        add(part_of(mesh, tie.dependent()), through);
        add(part_of(mesh, tie.independent()), scaled(-1.0, through));
    }
    rest.into_iter().map(length).fold(length(forces.imbalance()), f64::max)
}

/// Checks a field that the elements contain, all up to `precision`: the displacement at every node of every element, which reads both sides of each tie, relative to the largest one; the stress
/// relative to the largest one of the same part; the forces through the ties; and the balance of each body.
///
/// # Panics
/// If a result is wrong.
#[track_caller]
pub fn assert_bonded(mesh: &Mesh, exact: &impl Bonded, solved: &Solved, precision: f64, case: &str) {
    let Solved { found, stresses, .. } = solved;
    let (mut error, mut size) = (0.0_f64, 0.0_f64);
    for (e, &part) in mesh.element_regions().iter().enumerate() {
        for &n in mesh.elements().nodes(e) {
            let value = exact.displacement(part, mesh.nodes()[n]);
            size = size.max(length(value));
            error = error.max(length(difference(found.values[n], value)));
        }
    }
    let displacement = error / size;

    let parts = mesh.regions().len();
    let (mut errors, mut scales) = (vec![0.0_f64; parts], vec![0.0_f64; parts]);
    for (p, scale) in scales.iter_mut().enumerate() {
        *scale = exact.strain_scale() * exact.material(p).constants.young[0];
    }
    for ((found, x), &p) in stresses.iter().zip(stress_points(mesh)).zip(mesh.element_regions()) {
        for (found, x) in found.iter().zip(x) {
            for (found, exact) in found.iter().zip(voigt(exact.stress(p, x))) {
                errors[p] = errors[p].max((found - exact).abs());
                scales[p] = scales[p].max(exact.abs());
            }
        }
    }
    let stress = errors.iter().zip(&scales).map(|(e, scale)| e / scale).fold(0.0, f64::max);

    let highest = scales.iter().copied().fold(0.0, f64::max);
    let area =
        |tie: &thermo_fem::mesh::Tie| mesh.area(mesh.surface(tie.dependent()).expect("surface of a tie"));
    let scale = highest * mesh.ties().iter().map(area).fold(0.0, f64::max);
    let mut force = imbalance(mesh, found) / scale;
    assert!(force <= precision, "{case}: imbalance of {force:e}");
    assert_eq!(found.forces.ties.len(), mesh.ties().len(), "{case}");
    for tie in mesh.ties() {
        let expected = resultant(mesh, tie.dependent(), |part, x| exact.stress(part, x));
        let through = found.forces.ties[tie.name()];
        let error = length(difference(through, expected)) / scale;
        assert!(error <= precision, "{case}: {through:?} N, not {expected:?} N, at {}", tie.name());
        force = force.max(error);
    }
    println!("{case}: displacement {displacement:.1e}, stress {stress:.1e}, force {force:.1e}");
    assert!(displacement <= precision, "{case}: displacement error {displacement:e}");
    assert!(stress <= precision, "{case}: stress error {stress:e}");
    assert!(found.backward_error <= MAX_BACKWARD_ERROR, "{case}: {:e}", found.backward_error);
}

/// Errors in the L2 norm with the displacement given by `values` at the nodes: `(∫ |u_h - u|² dV)^½` in m^(5/2), and `(∫ |σ_h - σ|² dV)^½` with all nine components in Pa m^(3/2). The stress is linear in the reference
/// coordinates of each element and has the given values at its points. In straight elements, this is the stress of the solution, and in curved ones an approximation of the same order.
///
/// The rule is exact for the squares of the leading errors, whose degree is 4 for linear and 6 for quadratic elements.
pub fn l2_errors(
    mesh: &Mesh,
    exact: &impl Bonded,
    values: &[Vector],
    stresses: &[[[f64; 6]; 4]],
) -> [f64; 2] {
    fn of_element<E: ReferenceElement<3, N>, const N: usize>(
        nodes: [Vector; N],
        values: [Vector; N],
        rule: &[QuadraturePoint<3>],
        at_corners: &[[f64; 6]; 4],
        exact: impl Fn(Vector) -> (Vector, Tensor),
    ) -> [f64; 2] {
        let mut squares = [0.0; 2];
        for point in rule {
            let map = map_volume::<E, N>(&nodes, point.xi).expect("elements of a checked mesh");
            let shape = E::values(point.xi);
            let interpolate = |at: [Vector; N]| sum(shape.into_iter().zip(at).map(|(n, v)| scaled(n, v)));
            let (displacement, stress) = exact(interpolate(nodes));
            let (stress, shares) = (voigt(stress), Tet4::values(point.xi));
            let weight = point.weight * map.determinant;
            squares[0] += weight * length(difference(interpolate(values), displacement)).powi(2);
            for c in 0..6 {
                let found: f64 = shares.iter().zip(at_corners).map(|(share, s)| share * s[c]).sum();
                // Shear components occur twice in the tensor.
                squares[1] += weight * if c < 3 { 1.0 } else { 2.0 } * (found - stress[c]).powi(2);
            }
        }
        squares
    }
    let rule = tetrahedron(if matches!(mesh.elements(), Elements::Tet4(_)) { 5 } else { 7 });
    let mut total = [0.0; 2];
    for (e, stress) in stresses.iter().enumerate() {
        let (part, at_corners) = (mesh.element_regions()[e], corner_values(stress));
        let exact = |x| (exact.displacement(part, x), exact.stress(part, x));
        let squares = match mesh.elements() {
            Elements::Tet4(all) => {
                let (x, u) = (all[e].map(|n| mesh.nodes()[n]), all[e].map(|n| values[n]));
                of_element::<Tet4, 4>(x, u, &rule, &at_corners, exact)
            }
            Elements::Tet10(all) => {
                let (x, u) = (all[e].map(|n| mesh.nodes()[n]), all[e].map(|n| values[n]));
                of_element::<Tet10, 10>(x, u, &rule, &at_corners, exact)
            }
        };
        total = [total[0] + squares[0], total[1] + squares[1]];
    }
    total.map(f64::sqrt)
}

/// One part of a field, for the mesh of this part [`alone`](crate::ties::alone).
pub struct Alone<'a, B> {
    /// The field.
    pub field: &'a B,
    /// Index of the part.
    pub part: usize,
}

impl<B: Bonded> Bonded for Alone<'_, B> {
    fn material(&self, _: usize) -> Material {
        self.field.material(self.part)
    }

    fn displacement(&self, _: usize, x: Vector) -> Vector {
        self.field.displacement(self.part, x)
    }

    fn stress(&self, _: usize, x: Vector) -> Tensor {
        self.field.stress(self.part, x)
    }

    fn body_force(&self, _: usize, x: Vector) -> Vector {
        self.field.body_force(self.part, x)
    }

    fn expansion(&self, _: usize) -> f64 {
        self.field.expansion(self.part)
    }

    fn warming(&self, x: Vector) -> Option<f64> {
        self.field.warming(x)
    }

    fn strain_scale(&self) -> f64 {
        self.field.strain_scale()
    }
}

// Checks of derivations.

/// Checks a field at some points of a part by central differences with a `step` in m: its stress against Hooke's law for the strain of the displacement less the
/// thermal strain, and its volume force against the divergence of the stress.
///
/// # Panics
/// If one of them is wrong by more than 1e-5.
#[track_caller]
pub fn assert_equations(exact: &impl Bonded, part: usize, points: &[Vector], step: f64) {
    let material = exact.material(part);
    for &x in points {
        let shifted = |d: usize, by: f64| std::array::from_fn(|i| if i == d { x[i] + by } else { x[i] });
        let slope = |d: usize| {
            let [up, down] = [step, -step].map(|by| exact.displacement(part, shifted(d, by)));
            scaled(0.5 / step, difference(up, down))
        };
        let strain = symmetric(transposed([slope(0), slope(1), slope(2)]));
        let thermal = exact.expansion(part) * exact.warming(x).unwrap_or(0.0);
        let elastic = tensor(|i, j| strain[i][j] - if i == j { thermal } else { 0.0 });
        let (hooke, stress) = (material.stress(elastic), exact.stress(part, x));
        let largest = stress.into_iter().map(length).fold(0.0, f64::max);
        let error = (0..3).map(|i| length(difference(hooke[i], stress[i]))).fold(0.0, f64::max);
        let scale = largest.max(material.constants.young[0] * exact.strain_scale());
        assert!(error <= 1e-5 * scale, "part {part}: {hooke:?}, not {stress:?} Pa");

        let by_axis = [0, 1, 2].map(|d| {
            let [up, down] = [step, -step].map(|by| exact.stress(part, shifted(d, by))[d]);
            scaled(0.5 / step, difference(up, down))
        });
        let force = exact.body_force(part, x);
        // Without any change of the stress, the scale is one over 0.1 m.
        let scale = by_axis.into_iter().map(length).fold(length(force).max(10.0 * scale), f64::max);
        let rest = length(sum([sum(by_axis), force]));
        assert!(rest <= 1e-5 * scale, "part {part}: {rest} of {scale} N/m³ left at {x:?}");
    }
}

/// Checks that the displacement and the traction on the plane with the unit normal `n` are the same in the parts `a` and `b` at the point `x`.
///
/// # Panics
/// If one of them is not.
#[track_caller]
pub fn assert_bond(exact: &impl Bonded, [a, b]: [usize; 2], x: Vector, n: Vector) {
    let [before, after] = [a, b].map(|part| exact.displacement(part, x));
    assert!(length(difference(before, after)) <= 1e-12 * length(before), "{before:?}, {after:?} m at {x:?}");
    let [below, above] = [a, b].map(|part| exact.stress(part, x));
    let scale = below.into_iter().chain(above).map(length).fold(0.0, f64::max);
    let jump = length(difference(apply(below, n), apply(above, n)));
    // Rounding in nearly incompressible materials grows with K/G.
    assert!(jump <= 1e-9 * scale, "{jump} of {scale} Pa at {x:?}");
}

// Fields.

/// The vector v with `σ(v ⊗ n) n = t`: the slope of the displacement along n that gives the traction t on a plane with the normal n. By Cramer's rule, whose cross products lose as many digits as K/G has. Corrections
/// for the remaining traction restore them.
pub fn slope_for_traction(material: &Material, n: Vector, t: Vector) -> Vector {
    let through = |v: Vector| apply(material.stress(symmetric(outer(v, n))), n);
    let [a, b, c] = IDENTITY.map(through);
    let determinant = dot(a, cross(b, c));
    let rows = [cross(b, c), cross(c, a), cross(a, b)];
    (0..3).fold([0.0; 3], |v, _| {
        let rest = difference(t, through(v));
        sum([v, rows.map(|row| dot(row, rest) / determinant)])
    })
}

/// `a ⊗ b`.
fn outer(a: Vector, b: Vector) -> Tensor {
    tensor(|i, j| a[i] * b[j])
}

/// Stress for the derivatives of the displacement along three orthonormal axes, less a thermal strain.
fn stress_from(material: &Material, axes: &[Vector; 3], derivatives: [Vector; 3], thermal: f64) -> Tensor {
    let gradient = tensor(|i, j| (0..3).map(|a| derivatives[a][i] * axes[a][j]).sum());
    let strain = symmetric(gradient);
    material.stress(tensor(|i, j| strain[i][j] - if i == j { thermal } else { 0.0 }))
}

/// Two materials that meet at the plane `s = 0` of a [`Frame`] with the coordinates `ξ`, `η` and `s` and the normal n. For a displacement `U(ξ, η)` and a traction `t(ξ, η)` of the plane,
///
/// ```text
/// u_i = U + s b_i(ξ, η) + s² c_i ,     σ_i(∂U/∂ξ ⊗ t₁ + ∂U/∂η ⊗ t₂ + b_i ⊗ n) n = t .
/// ```
///
/// The second equation gives `b_i` ([`slope_for_traction`]), so that both the displacement and the traction are the same on both sides, whatever the two materials and their thermal expansions. If U is
/// quadratic and t and the temperature are linear, `b_i` is linear, the displacement quadratic and the stress linear in each part. The divergence of this stress is uniform, and
/// `c_i` follows from a given uniform volume force `f_i`, again by [`slope_for_traction`]: `σ(2 c_i ⊗ n) n = -f_i - (all other terms of div σ)`.
///
/// Since t and `f_i` are finite, so is the pressure, also in a nearly incompressible material.
///
/// **Why a tie must reproduce these fields.** A tie demands `∫ λ (u₁ - u₂) dA = 0` for all multipliers λ. The field satisfies this, and it satisfies the discrete equations if its traction t is one of the
/// multipliers, because `∫ t·(v₁ - v₂) dA` then vanishes for all admitted v. For linear elements t is uniform, for quadratic ones linear. Where supports take multipliers away, those of the neighbours
/// must continue them linearly.
///
/// [With an elastic joint](Self::with_joint), the displacement of the plane is `U` on the lower side and `U + g` on the upper one, and the same equations with `U + g` give `b₂` and `c₂`. An
/// elastic joint has no multipliers: its virtual work `∫ (v₁ - v₂)·K (u₁ - u₂) dA` is that of the traction `t = K g` for every v, so that the discrete equations hold.
#[derive(Debug, Clone, Copy)]
pub struct Layered {
    /// Plane of the interface.
    pub frame: Frame,
    /// Of the lower and the upper side.
    pub materials: [Material; 2],
    /// Side of the plane on which each part lies.
    pub sides: &'static [usize],
    /// `U = u[0] + u[1] ξ + u[2] η + u[3] ξ² + u[4] ξ η + u[5] η²` in m.
    surface: [Vector; 6],
    /// `g = g[0] + g[1] ξ + g[2] η` in m, by which the displacement of the upper side is larger.
    gap: [Vector; 3],
    /// `t = t[0] + t[1] ξ + t[2] η` in Pa, on the lower side.
    traction: [Vector; 3],
    /// In N/m³.
    forces: [Vector; 2],
    /// In 1/K, and the temperature `w[0] + w[1] ξ + w[2] η + w[3] s` above the stress-free one in K.
    expansions: [f64; 2],
    warming: Option<[f64; 4]>,
    /// `b = b[0] + b[1] ξ + b[2] η`, and c.
    slopes: [[Vector; 3]; 2],
    bends: [Vector; 2],
}

impl Layered {
    /// Uniform stress for linear elements, linear stress with volume forces for quadratic ones.
    pub fn new(degree: Degree, frame: Frame, materials: [Material; 2]) -> Self {
        let zero = [0.0; 3];
        let mut field = Self {
            frame,
            materials,
            sides: &[0, 1],
            surface: [[2e-5, -1e-5, 3e-5], [3e-4, -2e-4, 1.5e-4], [1e-4, -2.5e-4, 3.5e-4], zero, zero, zero],
            gap: [zero; 3],
            traction: [[6e6, -4e6, 9e6], zero, zero],
            forces: [zero; 2],
            expansions: [0.0; 2],
            warming: None,
            slopes: [[zero; 3]; 2],
            bends: [zero; 2],
        };
        if degree == Degree::Quadratic {
            field.surface[3..].copy_from_slice(&[
                [2e-3, -3e-3, 1e-3],
                [-4e-3, 1e-3, 2e-3],
                [1e-3, 2e-3, -3e-3],
            ]);
            field.traction[1..].copy_from_slice(&[[5e7, 8e7, -6e7], [-7e7, 4e7, 9e7]]);
            field.forces = [[1e8, -6e7, 4e7], [-5e7, 7e7, 9e7]];
        }
        field.solved()
    }

    /// Without traction on the plane, so that parts of it may also be free surfaces.
    pub fn free(mut self) -> Self {
        self.traction = [[0.0; 3]; 3];
        self.solved()
    }

    /// With an elastic joint at the plane, whose stiffness in N/m³ is `normal` along n and `tangential` at right angles to it. The joint exerts the traction `-K (u₁ - u₂) = K g` on the lower side,
    /// which has to be t. So `g = (t·n) n / normal + (t - (t·n) n) / tangential`.
    ///
    /// Without tangential stiffness, t must be normal to the plane, and both sides may slide on each other in any way, here linearly in ξ and η. This needs supports on both sides.
    pub fn with_joint(mut self, [normal, tangential]: [f64; 2]) -> Self {
        const SLIDE: [Vector; 3] = [[4e-5, -2e-5, 1e-5], [3e-4, 2e-4, -5e-4], [-2e-4, 6e-4, 1e-4]];
        let n = self.frame.axes[2];
        let along = |v: Vector| scaled(dot(n, v), n);
        let across = |v: Vector| difference(v, along(v));
        if tangential == 0.0 {
            self.traction = self.traction.map(along);
        }
        self.gap = std::array::from_fn(|i| {
            let t = self.traction[i];
            let slide =
                if tangential == 0.0 { across(SLIDE[i]) } else { scaled(1.0 / tangential, across(t)) };
            sum([scaled(1.0 / normal, along(t)), slide])
        });
        self.solved()
    }

    /// Displacement of the plane on one side, with the coefficients of `U`.
    fn surface_of(&self, side: usize) -> [Vector; 6] {
        let mut surface = self.surface;
        if side == 1 {
            surface.iter_mut().zip(self.gap).for_each(|(u, g)| *u = sum([*u, g]));
        }
        surface
    }

    /// With the expansions of both sides in 1/K and a temperature above the stress-free one in K, `w[0] + w[1] ξ + w[2] η + w[3] s`. For linear elements, it has to be uniform.
    pub fn heated(mut self, expansions: [f64; 2], warming: [f64; 4]) -> Self {
        (self.expansions, self.warming) = (expansions, Some(warming));
        self.solved()
    }

    /// With each part on the given side.
    pub fn with_sides(mut self, sides: &'static [usize]) -> Self {
        self.sides = sides;
        self
    }

    /// Traction on the lower side at a point of the plane in Pa.
    pub fn traction(&self, x: Vector) -> Vector {
        let [xi, eta, _] = self.frame.local(x);
        let [t, along, across] = self.traction;
        sum([t, scaled(xi, along), scaled(eta, across)])
    }

    /// Determines b and c.
    fn solved(mut self) -> Self {
        let ([e, f, n], zero) = (self.frame.axes, [0.0; 3]);
        let (twice, warming) = (|v: Vector| scaled(2.0, v), self.warming.unwrap_or_default());
        for side in 0..2 {
            let [_, u1, u2, u3, u4, u5] = self.surface_of(side);
            // Derivatives of ∂U/∂ξ and ∂U/∂η: their values at the origin, and their slopes along ξ and η.
            let along = [[u1, u2], [twice(u3), u4], [u4, twice(u5)]];
            let (material, expansion) = (self.materials[side], self.expansions[side]);
            let stress = |d: [Vector; 3], warming: f64| {
                stress_from(&material, &self.frame.axes, d, expansion * warming)
            };
            let b: [Vector; 3] = std::array::from_fn(|i| {
                let others = apply(stress([along[i][0], along[i][1], zero], warming[i]), n);
                slope_for_traction(&material, n, difference(self.traction[i], others))
            });
            let divergence = sum([
                apply(stress([along[1][0], along[1][1], b[1]], warming[1]), e),
                apply(stress([along[2][0], along[2][1], b[2]], warming[2]), f),
                apply(stress([b[1], b[2], zero], warming[3]), n),
            ]);
            let rest = scaled(-0.5, sum([self.forces[side], divergence]));
            (self.slopes[side], self.bends[side]) = (b, slope_for_traction(&material, n, rest));
        }
        self
    }
}

impl Bonded for Layered {
    fn material(&self, part: usize) -> Material {
        self.materials[self.sides[part]]
    }

    fn displacement(&self, part: usize, x: Vector) -> Vector {
        let (side, [xi, eta, s]) = (self.sides[part], self.frame.local(x));
        let ([b0, b1, b2], c) = (self.slopes[side], self.bends[side]);
        let terms = self.surface_of(side).into_iter().zip([1.0, xi, eta, xi * xi, xi * eta, eta * eta]);
        let through = [(b0, s), (b1, s * xi), (b2, s * eta), (c, s * s)];
        sum(terms.chain(through).map(|(v, factor)| scaled(factor, v)))
    }

    fn stress(&self, part: usize, x: Vector) -> Tensor {
        let (side, [xi, eta, s]) = (self.sides[part], self.frame.local(x));
        let ([b0, b1, b2], c) = (self.slopes[side], self.bends[side]);
        let [_, u1, u2, u3, u4, u5] = self.surface_of(side);
        let derivatives = [
            sum([u1, scaled(2.0 * xi, u3), scaled(eta, u4), scaled(s, b1)]),
            sum([u2, scaled(xi, u4), scaled(2.0 * eta, u5), scaled(s, b2)]),
            sum([b0, scaled(xi, b1), scaled(eta, b2), scaled(2.0 * s, c)]),
        ];
        let thermal = self.expansions[side] * self.warming(x).unwrap_or(0.0);
        stress_from(&self.materials[side], &self.frame.axes, derivatives, thermal)
    }

    fn body_force(&self, part: usize, _: Vector) -> Vector {
        self.forces[self.sides[part]]
    }

    fn expansion(&self, part: usize) -> f64 {
        self.expansions[self.sides[part]]
    }

    fn warming(&self, x: Vector) -> Option<f64> {
        let [xi, eta, s] = self.frame.local(x);
        self.warming.map(|[w, along, across, up]| w + along * xi + across * eta + up * s)
    }
}

/// Smooth field that no element contains, in two materials that meet at the plane `s = 0` of a [`Frame`]. With any smooth displacement U and traction t of the plane,
///
/// ```text
/// u_i = U(ξ, η) cos(w s) + b_i(ξ, η) sin(w s) / w ,     σ_i(∂U/∂ξ ⊗ t₁ + ∂U/∂η ⊗ t₂ + b_i ⊗ n) n = t .
/// ```
///
/// At `s = 0`, the displacement is U, its slope along n is `b_i`, and so the traction is t on both sides. Each component of U and t is a product of sines with phases of its own. All equations are
/// linear, so that derivatives of `b_i` follow from the same equation with those of U and t. The volume force follows from the second derivatives ([`Material::body_force`]).
#[derive(Debug, Clone, Copy)]
pub struct Wavy {
    /// Plane of the interface.
    pub frame: Frame,
    /// Of the lower and the upper part.
    pub materials: [Material; 2],
}

impl Wavy {
    /// Wave numbers along ξ, η and s in 1/m.
    const WAVES: Vector = [20.0, 25.0, 22.0];
    /// Amplitudes in m and Pa.
    const DISPLACEMENT: Vector = [2e-5, -3e-5, 2.5e-5];
    const TRACTION: Vector = [8e6, 6e6, -9e6];

    /// Derivative of U or t, `m` times along ξ and `n` times along η. Each one adds a quarter of a period to the phase.
    fn wave(amplitudes: Vector, phases: [Vector; 2], [xi, eta]: [f64; 2], [m, n]: [i32; 2]) -> Vector {
        let quarter = std::f64::consts::FRAC_PI_2;
        std::array::from_fn(|k| {
            let along = (Self::WAVES[0] * xi + phases[0][k] + quarter * f64::from(m)).sin();
            let across = (Self::WAVES[1] * eta + phases[1][k] + quarter * f64::from(n)).sin();
            amplitudes[k] * Self::WAVES[0].powi(m) * Self::WAVES[1].powi(n) * along * across
        })
    }

    fn surface(at: [f64; 2], order: [i32; 2]) -> Vector {
        Self::wave(Self::DISPLACEMENT, [[0.4, 1.1, -0.8], [0.9, -0.5, 0.2]], at, order)
    }

    /// Derivative of `b_i`.
    fn slope(&self, part: usize, at: [f64; 2], [m, n]: [i32; 2]) -> Vector {
        let (material, normal) = (&self.materials[part], self.frame.axes[2]);
        let traction = Self::wave(Self::TRACTION, [[-0.3, 0.7, 1.3], [0.6, 1.0, -0.4]], at, [m, n]);
        let along = [Self::surface(at, [m + 1, n]), Self::surface(at, [m, n + 1]), [0.0; 3]];
        let others = apply(stress_from(material, &self.frame.axes, along, 0.0), normal);
        slope_for_traction(material, normal, difference(traction, others))
    }

    /// Derivative of the displacement, `order` times along each axis of the frame.
    fn derivative(&self, part: usize, x: Vector, [m, n, k]: [i32; 3]) -> Vector {
        let ([xi, eta, s], w) = (self.frame.local(x), Self::WAVES[2]);
        let phase = w * s + std::f64::consts::FRAC_PI_2 * f64::from(k);
        let (sin, cos) = phase.sin_cos();
        let at = [xi, eta];
        sum([
            scaled(w.powi(k) * cos, Self::surface(at, [m, n])),
            scaled(w.powi(k - 1) * sin, self.slope(part, at, [m, n])),
        ])
    }
}

impl Bonded for Wavy {
    fn material(&self, part: usize) -> Material {
        self.materials[part]
    }

    fn displacement(&self, part: usize, x: Vector) -> Vector {
        self.derivative(part, x, [0; 3])
    }

    fn stress(&self, part: usize, x: Vector) -> Tensor {
        let derivatives = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(|order| self.derivative(part, x, order));
        stress_from(&self.materials[part], &self.frame.axes, derivatives, 0.0)
    }

    fn body_force(&self, part: usize, x: Vector) -> Vector {
        let axes = &self.frame.axes;
        let second: [[Vector; 3]; 3] = std::array::from_fn(|a| {
            std::array::from_fn(|b| {
                let order = std::array::from_fn(|d| i32::from(d == a) + i32::from(d == b));
                self.derivative(part, x, order)
            })
        });
        let global = |k: usize, l: usize, j: usize| {
            (0..3).map(|a| (0..3).map(|b| second[a][b][k] * axes[a][l] * axes[b][j]).sum::<f64>()).sum()
        };
        self.materials[part].body_force(std::array::from_fn(|k| tensor(|l, j| global(k, l, j))))
    }
}

/// Motion `u = a + ω × (x - x₀)` of the whole assembly, without stress.
#[derive(Debug, Clone, Copy)]
pub struct Rigid {
    /// a in m.
    pub shift: Vector,
    /// ω in rad.
    pub turn: Vector,
    /// x₀ in m.
    pub centre: Vector,
}

impl Rigid {
    /// Displacement in m.
    pub fn at(&self, x: Vector) -> Vector {
        sum([self.shift, cross(self.turn, difference(x, self.centre))])
    }
}

/// Parts of different elasticity but the same thermal expansion α, with the temperature difference `θ = θ₀ + g·(x - x₀)`. [`free_expansion`] of the whole assembly leaves every part without
/// stress. It is continuous, so that it satisfies every tie, and there is no traction that a tie would have to pass. With a uniform temperature, the displacement is linear in x, which
/// the elements contain even if they are curved.
#[derive(Debug, Clone)]
pub struct Expanding {
    /// Of each part.
    pub materials: Vec<Material>,
    /// α in 1/K.
    pub expansion: f64,
    /// θ₀ in K.
    pub start: f64,
    /// g in K/m.
    pub slope: Vector,
    /// x₀ in m.
    pub centre: Vector,
}

impl Bonded for Expanding {
    fn material(&self, part: usize) -> Material {
        self.materials[part]
    }

    fn displacement(&self, _: usize, x: Vector) -> Vector {
        let expansion = tensor(|i, j| if i == j { self.expansion } else { 0.0 });
        free_expansion(expansion, self.start, self.slope, difference(x, self.centre))
    }

    fn stress(&self, _: usize, _: Vector) -> Tensor {
        [[0.0; 3]; 3]
    }

    fn expansion(&self, _: usize) -> f64 {
        self.expansion
    }

    fn warming(&self, x: Vector) -> Option<f64> {
        Some(self.start + dot(self.slope, difference(x, self.centre)))
    }

    fn strain_scale(&self) -> f64 {
        self.expansion * self.start
    }
}

/// Layers between the planes `z = planes[i]` and `planes[i + 1]` under the stress σ along z alone. A layer has the strain `σ / E_i` along z and `-ν_i σ / E_i` across. If `ν_i / E_i` is the same in all layers, they fit
/// without further stress:
///
/// ```text
/// u_x = -(ν/E) σ x ,     u_y = -(ν/E) σ y ,     u_z = Σ_(j<i) σ h_j / E_j + σ (z - planes[i]) / E_i .
/// ```
#[derive(Debug, Clone)]
pub struct Column {
    /// In m, in ascending order.
    pub planes: Vec<f64>,
    /// In Pa.
    pub young: Vec<f64>,
    /// `ν / E` in 1/Pa.
    pub across: f64,
    /// σ in Pa.
    pub stress: f64,
}

impl Bonded for Column {
    fn material(&self, part: usize) -> Material {
        Material::isotropic(self.young[part], self.across * self.young[part])
    }

    fn displacement(&self, part: usize, [x, y, z]: Vector) -> Vector {
        let below = (0..part).map(|j| (self.planes[j + 1] - self.planes[j]) / self.young[j]).sum::<f64>();
        let along = below + (z - self.planes[part]) / self.young[part];
        [-self.across * x, -self.across * y, along].map(|v| self.stress * v)
    }

    fn stress(&self, _: usize, _: Vector) -> Tensor {
        tensor(|i, j| if (i, j) == (2, 2) { self.stress } else { 0.0 })
    }
}

/// Layers like those of [`Column`] with a free top, that are warmer by θ and cannot expand sideways. With `ε_x = ε_y = 0` and `σ_z = 0`, Hooke's law
/// `0 = σ_x (1 - ν) / E + α θ` and `ε_z = -2 ν σ_x / E + α θ` gives in each layer
///
/// ```text
/// σ_x = σ_y = -E α θ / (1 - ν) ,     ε_z = α θ (1 + ν) / (1 - ν) .
/// ```
#[derive(Debug, Clone)]
pub struct Confined {
    /// In m, in ascending order.
    pub planes: Vec<f64>,
    /// Of each layer.
    pub materials: Vec<Material>,
    /// α of each layer in 1/K.
    pub expansions: Vec<f64>,
    /// θ in K.
    pub warming: f64,
}

impl Confined {
    fn strain(&self, part: usize) -> f64 {
        let poisson = self.materials[part].constants.poisson[0];
        self.expansions[part] * self.warming * (1.0 + poisson) / (1.0 - poisson)
    }
}

impl Bonded for Confined {
    fn material(&self, part: usize) -> Material {
        self.materials[part]
    }

    fn displacement(&self, part: usize, x: Vector) -> Vector {
        let below = (0..part).map(|j| (self.planes[j + 1] - self.planes[j]) * self.strain(j)).sum::<f64>();
        [0.0, 0.0, below + (x[2] - self.planes[part]) * self.strain(part)]
    }

    fn stress(&self, part: usize, _: Vector) -> Tensor {
        let constants = self.materials[part].constants;
        let across =
            -constants.young[0] * self.expansions[part] * self.warming / (1.0 - constants.poisson[0]);
        tensor(|i, j| if i == j && i < 2 { across } else { 0.0 })
    }

    fn expansion(&self, part: usize) -> f64 {
        self.expansions[part]
    }

    fn warming(&self, _: Vector) -> Option<f64> {
        Some(self.warming)
    }
}

/// Two bonded [`Ring`]s, held between two planes across the axis and warmer by θ. A free ring without axial strain grows by `u_r = (1 + ν) α θ r`, with the stress `σ_z = -E α θ` alone, which is added to the solution
/// for pressures.
#[derive(Debug, Clone, Copy)]
pub struct BondedRings {
    /// Inner and outer ring.
    pub rings: [Ring; 2],
    /// Of both rings in 1/K.
    pub expansions: [f64; 2],
    /// θ in K.
    pub warming: f64,
}

impl BondedRings {
    /// The rings between the radii a, b and c, which are warmer by θ and have no other load. The free radii at the interface differ by
    /// `b Δ` with `Δ = (1 + ν₁) α₁ θ - (1 + ν₂) α₂ θ`, which a contact pressure q closes. From Lamé's solution (see [`crate::exact::under_pressure`]),
    ///
    /// ```text
    /// inner ring, σ_r(a) = 0 and σ_r(b) = -q:   A₁ = -q b² / (b² - a²) ,   B₁ = a² A₁
    /// outer ring, σ_r(b) = -q and σ_r(c) = 0:   A₂ =  q b² / (c² - b²) ,   B₂ = c² A₂ .
    /// ```
    ///
    /// With `u_r(b) = (1 + ν)/E ((1 - 2 ν) A b + B / b)`, the radii agree if
    ///
    /// ```text
    /// Δ = q [(1 + ν₁)/E₁ ((1 - 2 ν₁) b² + a²) / (b² - a²) + (1 + ν₂)/E₂ ((1 - 2 ν₂) b² + c²) / (c² - b²)] .
    /// ```
    pub fn shrunk(rings: [Ring; 2], expansions: [f64; 2], warming: f64) -> Self {
        let [inner, outer] = rings;
        let ([a, b], [_, c]) = (inner.radii, outer.radii);
        let free = |ring: &Ring, expansion: f64| (1.0 + ring.poisson) * expansion * warming;
        let compliance = |ring: &Ring, other: f64, span: f64| {
            (1.0 + ring.poisson) / ring.young * ((1.0 - 2.0 * ring.poisson) * b * b + other * other) / span
        };
        let (inside, outside) = (b * b - a * a, c * c - b * b);
        let gap = free(&inner, expansions[0]) - free(&outer, expansions[1]);
        let q = gap / (compliance(&inner, a, inside) + compliance(&outer, c, outside));
        let (first, second) = (-q * b * b / inside, q * b * b / outside);
        let rings =
            [Ring { a: first, b: a * a * first, ..inner }, Ring { a: second, b: c * c * second, ..outer }];
        Self { rings, expansions, warming }
    }

    /// Radial stress at the interface in Pa.
    pub fn at_interface(&self) -> f64 {
        self.rings[0].radial(self.rings[0].radii[1])[1]
    }
}

impl Bonded for BondedRings {
    fn material(&self, part: usize) -> Material {
        Material::isotropic(self.rings[part].young, self.rings[part].poisson)
    }

    fn displacement(&self, part: usize, x: Vector) -> Vector {
        let free = (1.0 + self.rings[part].poisson) * self.expansions[part] * self.warming;
        sum([self.rings[part].displacement(x), [free * x[0], free * x[1], 0.0]])
    }

    fn stress(&self, part: usize, x: Vector) -> Tensor {
        let mut stress = self.rings[part].stress(x);
        stress[2][2] -= self.rings[part].young * self.expansions[part] * self.warming;
        stress
    }

    fn expansion(&self, part: usize) -> f64 {
        self.expansions[part]
    }

    fn warming(&self, _: Vector) -> Option<f64> {
        Some(self.warming)
    }
}

/// Builds a mesh whose parts are tied.
///
/// # Panics
/// If the mesh or a tie is not valid.
pub fn tied(data: MeshData, ties: &[TiedSurfaces]) -> Mesh {
    let mesh: Result<Mesh, MeshError> = Mesh::with_ties(data, ties);
    mesh.expect("surfaces that touch")
}

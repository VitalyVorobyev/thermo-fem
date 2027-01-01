//! Meshes of bodies whose parts are meshed separately, and the evaluation of results on them.
//!
//! Each part has one region. Its surfaces and node sets carry the name of the region in front: the face `x0` of the part `lower` is `lower_x0`. This tells
//! for every boundary condition to which part it belongs.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

use thermo_fem::element::{ReferenceElement, TET4_FACES, Tet4, Tet10, map_volume};
use thermo_fem::mesh::{Elements, Mesh, MeshData, TiedSurfaces, Triangles};

use crate::meshes::{Degree, add_faces, distorted_grid, divide, grid, hollow_cylinder};
use crate::quadrature::tetrahedron;

/// Position or direction.
pub type Vector = [f64; 3];

/// Largest shift of a node as a fraction of the size of its cells, see [`distorted_grid`].
pub const DISTORTION: f64 = 0.15;

/// Affine map `x → M x + shift`. Planes stay planes and straight edges stay straight, with their middles in the middle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine {
    /// The matrix `M` by rows.
    pub matrix: [Vector; 3],
    /// Image of the origin in m.
    pub shift: Vector,
}

impl Affine {
    /// The map that moves nothing.
    pub const IDENTITY: Self =
        Self { matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], shift: [0.0; 3] };

    /// Tilts the planes `z = const` by the shear `z → z + slopes[0] x + slopes[1] y`, and then turns everything by `angles` in rad, first around
    /// z and then around x. With slopes, the interface is not perpendicular to the sides of the body; with angles, no face is parallel to an axis.
    pub fn tilt(slopes: [f64; 2], angles: [f64; 2]) -> Self {
        let [(sin_z, cos_z), (sin_x, cos_x)] = angles.map(f64::sin_cos);
        let turn = [
            [cos_z, -sin_z, 0.0],
            [cos_x * sin_z, cos_x * cos_z, -sin_x],
            [sin_x * sin_z, sin_x * cos_z, cos_x],
        ];
        let shear = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [slopes[0], slopes[1], 1.0]];
        let product = |row: Vector, j: usize| (0..3).map(|k| row[k] * shear[k][j]).sum();
        let matrix = turn.map(|row| std::array::from_fn(|j| product(row, j)));
        Self { matrix, shift: [0.0; 3] }
    }

    /// Image of a point.
    pub fn point(&self, x: Vector) -> Vector {
        let moved = self.direction(x);
        std::array::from_fn(|i| moved[i] + self.shift[i])
    }

    /// Image of a difference between two points.
    pub fn direction(&self, v: Vector) -> Vector {
        self.matrix.map(|row| dot(row, v))
    }
}

/// Scalar product.
pub fn dot(a: Vector, b: Vector) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Vector product.
pub fn cross(a: Vector, b: Vector) -> Vector {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Euclidean length.
pub fn length(v: Vector) -> f64 {
    dot(v, v).sqrt()
}

/// The vector of length 1 with the same direction.
pub fn unit(v: Vector) -> Vector {
    v.map(|c| c / length(v))
}

/// Makes the only region of a mesh the part `name`.
///
/// # Panics
/// If there is more than one region.
pub fn part(mut mesh: MeshData, name: &str) -> MeshData {
    assert_eq!(mesh.regions.len(), 1, "a part is one region");
    mesh.regions[0].0 = name.to_owned();
    let surfaces = mesh.surfaces.iter_mut().map(|(surface, _)| surface);
    for group in surfaces.chain(mesh.node_sets.iter_mut().map(|(set, _)| set)) {
        *group = format!("{name}_{group}");
    }
    mesh
}

/// Moves all nodes, also those in the middle of edges.
pub fn moved(mut mesh: MeshData, place: impl Fn(Vector) -> Vector) -> MeshData {
    mesh.nodes.iter_mut().for_each(|x| *x = place(*x));
    mesh
}

/// Puts meshes into one without connecting them. Nodes and elements follow in the order of the parts, and tags are numbered from one. The names of
/// all groups have to differ.
///
/// # Panics
/// If there is no mesh, or the meshes have elements of different degrees.
pub fn join(parts: impl IntoIterator<Item = MeshData>) -> MeshData {
    let mut parts = parts.into_iter();
    let mut all = parts.next().expect("at least one part");
    for part in parts {
        let (nodes, elements) = (all.nodes.len(), all.elements.len());
        let shifted = |mut members: Vec<usize>, by: usize| {
            members.iter_mut().for_each(|n| *n += by);
            members
        };
        match (&mut all.elements, part.elements) {
            (Elements::Tet4(all), Elements::Tet4(more)) => {
                all.extend(more.into_iter().map(|tet| tet.map(|n| n + nodes)));
            }
            (Elements::Tet10(all), Elements::Tet10(more)) => {
                all.extend(more.into_iter().map(|tet| tet.map(|n| n + nodes)));
            }
            _ => panic!("parts with elements of different degrees"),
        }
        all.nodes.extend(part.nodes);
        all.regions.extend(part.regions.into_iter().map(|(name, e)| (name, shifted(e, elements))));
        all.surfaces.extend(part.surfaces.into_iter().map(|(name, triangles)| {
            let triangles = match triangles {
                Triangles::Tri3(all) => {
                    Triangles::Tri3(all.into_iter().map(|t| t.map(|n| n + nodes)).collect())
                }
                Triangles::Tri6(all) => {
                    Triangles::Tri6(all.into_iter().map(|t| t.map(|n| n + nodes)).collect())
                }
            };
            (name, triangles)
        }));
        all.node_sets.extend(part.node_sets.into_iter().map(|(name, n)| (name, shifted(n, nodes))));
    }
    all.node_tags = (1..=all.nodes.len() as u64).collect();
    all.element_tags = (1..=all.elements.len() as u64).collect();
    all
}

/// The mesh without the elements whose centroid (of the corners) `is_removed` accepts, without surfaces and with one region `body`.
pub fn without(data: &MeshData, is_removed: impl Fn(Vector) -> bool) -> MeshData {
    let centre = |e: usize| -> Vector {
        std::array::from_fn(|d| {
            data.elements.nodes(e)[..4].iter().map(|&n| data.nodes[n][d]).sum::<f64>() / 4.0
        })
    };
    let kept: Vec<_> = (0..data.elements.len()).filter(|&e| !is_removed(centre(e))).collect();
    let mut nodes = Vec::new();
    let mut index = HashMap::new();
    let mut own = |n: usize| {
        *index.entry(n).or_insert_with(|| {
            nodes.push(data.nodes[n]);
            nodes.len() - 1
        })
    };
    let elements = match &data.elements {
        Elements::Tet4(all) => Elements::Tet4(kept.iter().map(|&e| all[e].map(&mut own)).collect()),
        Elements::Tet10(all) => Elements::Tet10(kept.iter().map(|&e| all[e].map(&mut own)).collect()),
    };
    MeshData {
        node_tags: (1..=nodes.len() as u64).collect(),
        nodes,
        elements,
        element_tags: (1..=kept.len() as u64).collect(),
        regions: vec![("body".into(), (0..kept.len()).collect())],
        surfaces: Vec::new(),
        node_sets: Vec::new(),
    }
}

/// A chip of 4 x 3 cells on a plate of 7 x 6 cells of 2 mm in one piece, with distorted elements. The plane x = 4 mm between the regions `plate` and `chip` is the surface `top`, also beside the chip. The faces `base` of the plate and `end` of the chip are opposite it.
pub fn chip_in_one_piece(degree: Degree) -> MeshData {
    const CELL: f64 = 0.002;
    let planes = |n: usize| (0..=n).map(|i| CELL * i as f64).collect::<Vec<_>>();
    let top = 2.0 * CELL;
    let data = distorted_grid(degree, [&planes(4), &planes(7), &planes(6)], DISTORTION, &[top]);
    let is_beside = |[x, y, z]: Vector| {
        let is_inside = |v: f64, low: f64, high: f64| v > low * CELL && v < high * CELL;
        x > top && !(is_inside(y, 2.0, 6.0) && is_inside(z, 1.0, 4.0))
    };
    let mut data = divide(without(&data, is_beside), ["plate", "chip"], "contact", |x| x[0] > top);
    add_faces(&mut data, "top", |x| x[0] == top);
    add_faces(&mut data, "base", |x| x[0] == 0.0);
    add_faces(&mut data, "end", |x| x[0] == 2.0 * top);
    data
}

/// Gives every region of a mesh its own nodes, so that the regions are separate parts, as [`part`] makes them, whose meshes match. Each part gets the triangles that
/// are faces of its elements: a surface `joint` between the regions `a` and `b` becomes `a_joint` and `b_joint`. Node sets are left out.
pub fn separate(mesh: &MeshData) -> MeshData {
    join(mesh.regions.iter().map(|(name, members)| {
        let mut index = HashMap::new();
        let mut nodes = Vec::new();
        let mut own = |n: usize| {
            *index.entry(n).or_insert_with(|| {
                nodes.push(mesh.nodes[n]);
                nodes.len() - 1
            })
        };
        let corners = |e: usize, face: [usize; 3]| sorted(face.map(|c| mesh.elements.nodes(e)[c]));
        let faces: HashSet<_> =
            members.iter().flat_map(|&e| TET4_FACES.map(|face| corners(e, face))).collect();
        let elements = match &mesh.elements {
            Elements::Tet4(all) => Elements::Tet4(members.iter().map(|&e| all[e].map(&mut own)).collect()),
            Elements::Tet10(all) => Elements::Tet10(members.iter().map(|&e| all[e].map(&mut own)).collect()),
        };
        let has = |a, b, c| faces.contains(&sorted([a, b, c]));
        let surfaces = mesh.surfaces.iter().filter_map(|(surface, triangles)| {
            let (triangles, count) = match triangles {
                Triangles::Tri3(all) => {
                    let of_part = all.iter().filter(|t| has(t[0], t[1], t[2]));
                    let triangles: Vec<_> = of_part.map(|t| t.map(&mut own)).collect();
                    let count = triangles.len();
                    (Triangles::Tri3(triangles), count)
                }
                Triangles::Tri6(all) => {
                    let of_part = all.iter().filter(|t| has(t[0], t[1], t[2]));
                    let triangles: Vec<_> = of_part.map(|t| t.map(&mut own)).collect();
                    let count = triangles.len();
                    (Triangles::Tri6(triangles), count)
                }
            };
            (count > 0).then(|| (surface.clone(), triangles))
        });
        let surfaces = surfaces.collect();
        let data = MeshData {
            node_tags: Vec::new(),
            nodes,
            elements,
            element_tags: Vec::new(),
            regions: vec![(name.clone(), (0..members.len()).collect())],
            surfaces,
            node_sets: Vec::new(),
        };
        part(data, name)
    }))
}

/// The part with the given index alone: its elements, its nodes and its surfaces, without the other parts of a mesh that [`join`] has made. Node sets are left out.
pub fn alone(mesh: &MeshData, index: usize) -> MeshData {
    let (name, members) = &mesh.regions[index];
    // The elements and nodes of a part follow each other.
    let first = members.iter().flat_map(|&e| mesh.elements.nodes(e)).copied().min().expect("elements");
    let last = members.iter().flat_map(|&e| mesh.elements.nodes(e)).copied().max().expect("elements");
    let own = |n: usize| n - first;
    let elements = match &mesh.elements {
        Elements::Tet4(all) => Elements::Tet4(members.iter().map(|&e| all[e].map(own)).collect()),
        Elements::Tet10(all) => Elements::Tet10(members.iter().map(|&e| all[e].map(own)).collect()),
    };
    let of_part = mesh.surfaces.iter().filter(|(surface, _)| surface.starts_with(&format!("{name}_")));
    let surfaces = of_part.map(|(surface, triangles)| {
        let triangles = match triangles {
            Triangles::Tri3(all) => Triangles::Tri3(all.iter().map(|t| t.map(own)).collect()),
            Triangles::Tri6(all) => Triangles::Tri6(all.iter().map(|t| t.map(own)).collect()),
        };
        (surface.clone(), triangles)
    });
    MeshData {
        node_tags: (1..=(last - first + 1) as u64).collect(),
        nodes: mesh.nodes[first..=last].to_vec(),
        elements,
        element_tags: (1..=members.len() as u64).collect(),
        regions: vec![(name.clone(), (0..members.len()).collect())],
        surfaces: surfaces.collect(),
        node_sets: Vec::new(),
    }
}

/// The [`part`] `name`: a cuboid between the corners `low` and `high` in m, with distorted elements. Nodes on its faces are also shifted, but stay in
/// these faces, and those on its edges stay there.
pub fn cuboid(degree: Degree, name: &str, low: Vector, high: Vector, cells: [usize; 3]) -> MeshData {
    let planes: [Vec<f64>; 3] = std::array::from_fn(|d| {
        let inner = (1..cells[d]).map(|i| low[d] + (high[d] - low[d]) * i as f64 / cells[d] as f64);
        std::iter::once(low[d]).chain(inner).chain([high[d]]).collect()
    });
    part(distorted_grid(degree, [&planes[0], &planes[1], &planes[2]], DISTORTION, &[]), name)
}

/// Two cuboids `lower` and `upper` with the cross-section `section` in x and y, on both sides of the plane z = 0, moved by `place`. The faces
/// `lower_z1` and `upper_z0` cover each other completely and have different meshes, unless `cells` along x and y agree.
pub fn stacked(
    degree: Degree,
    section: [f64; 2],
    heights: [f64; 2],
    cells: [[usize; 3]; 2],
    place: &Affine,
) -> MeshData {
    let [x, y] = section;
    let lower = cuboid(degree, "lower", [0.0, 0.0, -heights[0]], [x, y, 0.0], cells[0]);
    let upper = cuboid(degree, "upper", [0.0; 3], [x, y, heights[1]], cells[1]);
    moved(join([lower, upper]), |x| place.point(x))
}

/// Body like [`stacked`], whose elements are distorted by a smooth map, another one in each part. Refined meshes then consist of elements of the same shapes, and observed
/// orders are not disturbed by single bad elements. The lines of both meshes cross each other in the interface at varying angles.
pub fn stacked_smoothly(
    degree: Degree,
    section: [f64; 2],
    heights: [f64; 2],
    cells: [[usize; 3]; 2],
    place: &Affine,
) -> MeshData {
    let half = |name, cells: [usize; 3], [low, height]: [f64; 2], sign: f64| {
        let size = [section[0], section[1], height];
        let planes: [Vec<f64>; 3] =
            std::array::from_fn(|d| (0..=cells[d]).map(|i| i as f64 / cells[d] as f64).collect());
        let bend = |[x, y, z]: Vector| {
            let wave = |v: f64| (PI * v).sin();
            let bent = [
                x + 0.05 * sign * wave(x) * wave(2.0 * y + 0.2),
                y - 0.06 * sign * wave(y) * wave(1.5 * x + 0.4),
                z + 0.06 * wave(z) * wave(x + y),
            ];
            // Exact at both ends, so that faces stay flat.
            let at = |d: usize, v: f64| if [0.0, 1.0].contains(&v) { v } else { bent[d] };
            [size[0] * at(0, x), size[1] * at(1, y), low + size[2] * at(2, z)]
        };
        part(straightened(moved(grid(degree, [&planes[0], &planes[1], &planes[2]]), bend)), name)
    };
    let lower = half("lower", cells[0], [-heights[0], heights[0]], 1.0);
    let upper = half("upper", cells[1], [0.0, heights[1]], -1.0);
    moved(join([lower, upper]), |x| place.point(x))
}

/// Puts the nodes of all edges in their middle, so that edges are straight.
fn straightened(mut mesh: MeshData) -> MeshData {
    const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];
    if let Elements::Tet10(elements) = &mesh.elements {
        for nodes in elements {
            for (edge, &middle) in EDGES.iter().zip(&nodes[4..]) {
                let [a, b] = edge.map(|c| mesh.nodes[nodes[c]]);
                mesh.nodes[middle] = std::array::from_fn(|d| 0.5 * (a[d] + b[d]));
            }
        }
    }
    mesh
}

/// Cuboid `chip` on the larger cuboid `plate`, whose upper face lies in the plane z = 0.
#[derive(Debug, Clone, Copy)]
pub struct Mounted {
    /// Lengths of the plate along x, y and z in m. Its corner lies at x = y = 0.
    pub plate: Vector,
    /// Lengths of the chip along its own axes in m.
    pub chip: Vector,
    /// Centre of the face `chip_z0` in m.
    pub centre: [f64; 2],
    /// Angle in rad by which the chip is turned around z.
    pub angle: f64,
}

impl Mounted {
    /// Coordinates of a point along the axes of the chip, from the centre of its lower face.
    pub fn in_chip(&self, [x, y, z]: Vector) -> Vector {
        let (sin, cos) = self.angle.sin_cos();
        let [x, y] = [x - self.centre[0], y - self.centre[1]];
        [cos * x + sin * y, cos * y - sin * x, z]
    }

    /// The mesh with the given cells in the plate and in the chip. `chip_z0` covers only some faces of `plate_z1`, and others in part.
    pub fn mesh(&self, degree: Degree, cells: [[usize; 3]; 2]) -> MeshData {
        let [x, y, z] = self.plate;
        let plate = cuboid(degree, "plate", [0.0, 0.0, -z], [x, y, 0.0], cells[0]);
        let [a, b, c] = self.chip;
        let chip = cuboid(degree, "chip", [-0.5 * a, -0.5 * b, 0.0], [0.5 * a, 0.5 * b, c], cells[1]);
        let (sin, cos) = self.angle.sin_cos();
        let turned =
            |[x, y, z]: Vector| [self.centre[0] + cos * x - sin * y, self.centre[1] + sin * x + cos * y, z];
        join([plate, moved(chip, turned)])
    }
}

/// Quarters of two hollow cylinders `inside` and `outside` around the z axis that touch at `radii[1]`, with `cells` along the radius, around the
/// axis and along z, see [`hollow_cylinder`]. `inside_outer` and `outside_inner` approximate the same cylinder with different faces.
pub fn shells(degree: Degree, radii: [f64; 3], height: f64, cells: [[usize; 3]; 2]) -> MeshData {
    let shell =
        |name, i: usize| part(hollow_cylinder(degree, [radii[i], radii[i + 1]], height, cells[i]), name);
    join([shell("inside", 0), shell("outside", 1)])
}

/// Tie with the given name, dependent and independent surface.
pub fn tie(name: &str, dependent: &str, independent: &str) -> TiedSurfaces {
    TiedSurfaces {
        name: name.into(),
        dependent: dependent.into(),
        independent: independent.into(),
        max_gap: None,
    }
}

/// Coordinates with the axes `t₁`, `t₂` and `n`, of which the last one is the normal of an interface through the origin.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    /// Point of the plane in m.
    pub origin: Vector,
    /// Unit vectors `t₁`, `t₂` and `n`.
    pub axes: [Vector; 3],
}

impl Frame {
    /// The interface contains `origin` and the directions `a` and `b`; its normal is that of `a × b`.
    pub fn new(origin: Vector, a: Vector, b: Vector) -> Self {
        let (t, n) = (unit(a), unit(cross(a, b)));
        Self { origin, axes: [t, cross(n, t), n] }
    }

    /// Coordinates `ξ`, `η` and `s` of a point in m.
    pub fn local(&self, x: Vector) -> Vector {
        let from_origin = std::array::from_fn(|i| x[i] - self.origin[i]);
        self.axes.map(|axis| dot(axis, from_origin))
    }

    /// Global components of a vector with the components `v` along the axes.
    pub fn global(&self, v: Vector) -> Vector {
        std::array::from_fn(|i| (0..3).map(|a| v[a] * self.axes[a][i]).sum())
    }
}

/// Cross-section and heights of both parts of a [`stacked`] body in m.
pub const SECTION: [f64; 2] = [0.06, 0.05];
/// See [`SECTION`].
pub const HEIGHTS: [f64; 2] = [0.025, 0.03];

/// An interface that is not perpendicular to the sides of the body, in a body whose faces are not parallel to any axis.
pub fn tilted() -> (Affine, Frame) {
    let place = Affine { shift: [0.1, -0.2, 0.3], ..Affine::tilt([0.3, -0.2], [0.5, 0.7]) };
    let [a, b] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].map(|v| place.direction(v));
    (place, Frame::new(place.shift, a, b))
}

/// Both choices of the dependent side for the surfaces `a` and `b`, as the tie `tie`.
pub fn both_ways(a: &str, b: &str) -> [TiedSurfaces; 2] {
    [tie("tie", a, b), tie("tie", b, a)]
}

/// Cells of the lower and the upper part for a tie of `m` by `n` cells of the same area.
pub fn ratio(m: usize, n: usize) -> [[usize; 3]; 2] {
    [[m, m, m.div_ceil(4)], [n, n, n.div_ceil(4)]]
}

/// Applies each choice of the dependent sides, and both orders of the ties.
pub fn for_all_directions(pairs: &[[&str; 2]], mut check: impl FnMut(&[TiedSurfaces], &str)) {
    for choice in 0..1 << pairs.len() {
        let directed = pairs.iter().enumerate().map(|(i, &[a, b])| match choice >> i & 1 {
            0 => tie(&format!("tie_{i}"), a, b),
            _ => tie(&format!("tie_{i}"), b, a),
        });
        let mut ties: Vec<_> = directed.collect();
        for order in ["in order", "reversed"] {
            check(&ties, &format!("directions {choice:b} {order}"));
            ties.reverse();
        }
    }
}

/// `(∫ |∇T_h - g|² dV)^½` over the mesh, for the field `T_h` with the given `values` at the nodes and the exact gradient `g`, a function of the index
/// of the region and the position.
///
/// # Panics
/// If `values` does not have one entry per node.
pub fn gradient_error_by_region(mesh: &Mesh, values: &[f64], exact: impl Fn(usize, Vector) -> Vector) -> f64 {
    let mut sum = 0.0;
    at_points(mesh, |region, x, nodes, _, gradients, volume| {
        let g = exact(region, x);
        let squares = (0..3).map(|d| {
            let slope: f64 = nodes.iter().zip(gradients).map(|(&n, gradient)| values[n] * gradient[d]).sum();
            (slope - g[d]).powi(2)
        });
        sum += volume * squares.sum::<f64>();
    });
    sum.sqrt()
}

/// `∫ w T_h dV` over each region, in their order, for the field `T_h` with the given `values` at the nodes and the weight `w`, a function of the index of the region and
/// the position.
///
/// # Panics
/// If `values` does not have one entry per node.
pub fn integrals_by_region(mesh: &Mesh, values: &[f64], weight: impl Fn(usize, Vector) -> f64) -> Vec<f64> {
    assert_eq!(values.len(), mesh.nodes().len(), "one value per node");
    let mut sums = vec![0.0; mesh.regions().len()];
    at_points(mesh, |region, x, nodes, shape, _, volume| {
        let value = nodes.iter().zip(shape).map(|(&n, shape)| values[n] * shape).sum::<f64>();
        sums[region] += volume * weight(region, x) * value;
    });
    sums
}

/// Calls `each` at the points of a rule of degree 7 with the region, the position, and the nodes of the element with their shape functions and
/// the gradients of these, and with the volume of the point.
fn at_points(mesh: &Mesh, each: impl FnMut(usize, Vector, &[usize], &[f64], &[Vector], f64)) {
    match mesh.elements() {
        Elements::Tet4(elements) => at_points_of::<Tet4, 4>(mesh, elements, each),
        Elements::Tet10(elements) => at_points_of::<Tet10, 10>(mesh, elements, each),
    }
}

fn at_points_of<E: ReferenceElement<3, N>, const N: usize>(
    mesh: &Mesh,
    elements: &[[usize; N]],
    mut each: impl FnMut(usize, Vector, &[usize], &[f64], &[Vector], f64),
) {
    let rule: Vec<_> = tetrahedron(7).into_iter().map(|p| (p, E::values(p.xi))).collect();
    for (nodes, &region) in elements.iter().zip(mesh.element_regions()) {
        let corners = nodes.map(|n| mesh.nodes()[n]);
        for (point, shape) in &rule {
            let map = map_volume::<E, N>(&corners, point.xi).expect("elements of a checked mesh");
            let x = std::array::from_fn(|d| shape.iter().zip(&corners).map(|(n, x)| n * x[d]).sum());
            each(region, x, nodes, shape, &map.gradients, point.weight * map.determinant);
        }
    }
}

fn sorted(mut nodes: [usize; 3]) -> [usize; 3] {
    nodes.sort_unstable();
    nodes
}

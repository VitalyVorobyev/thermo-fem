//! Meshes generated in code, for exact solutions and convergence studies.

use std::collections::HashMap;
use std::f64::consts::PI;

use thermo_fem::element::{TET4_FACES, TET10_FACES};
use thermo_fem::mesh::{Elements, MeshData, Triangles};

/// Corners joined by the mid-edge nodes of a quadratic tetrahedron, in node order.
const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];
/// Corners of the four faces, seen from outside.
const FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];

/// Polynomial degree of the elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Degree {
    /// Tet4 with Tri3 surfaces.
    Linear,
    /// Tet10 with Tri6 surfaces.
    Quadratic,
}

/// Block `[0, size]` of straight-sided elements, `cells` per direction with six tetrahedra each.
///
/// `distortion` moves each node by up to this fraction of the cell size, without leaving the faces and
/// edges of the block; 0.15 is safe. Region `body`; surfaces `x0`, `x1`, `y0`, `y1`, `z0`, `z1`.
pub fn block(degree: Degree, size: [f64; 3], cells: [usize; 3], distortion: f64) -> MeshData {
    let mut random = 0_u64;
    lattice(degree, cells, |grid| {
        std::array::from_fn(|d| {
            let on_boundary = grid[d] == 0 || grid[d] == cells[d];
            let shift = if on_boundary { 0.0 } else { distortion * noise(&mut random) };
            // Exact at both ends, so that coordinates identify the faces.
            if grid[d] == cells[d] { size[d] } else { size[d] * (grid[d] as f64 + shift) / cells[d] as f64 }
        })
    })
}

/// Block like [`block`], whose cells lie between the planes at the ascending coordinates `planes[d]` across each axis.
pub fn grid(degree: Degree, planes: [&[f64]; 3]) -> MeshData {
    lattice(degree, planes.map(|p| p.len() - 1), |grid| std::array::from_fn(|d| planes[d][grid[d]]))
}

/// Block like [`grid`] in the curvilinear coordinates of a body, with the names of the surfaces in the order `x0`, `x1`, `y0`, `y1`, `z0`, `z1`.
/// `place` gives the position of a point from its coordinates and must keep their orientation. It also moves the mid-edge nodes, so that the
/// edges follow the coordinate lines.
pub fn mapped(
    degree: Degree,
    planes: [&[f64]; 3],
    surfaces: [&str; 6],
    place: impl Fn([f64; 3]) -> [f64; 3],
) -> MeshData {
    let mut mesh = grid(degree, planes);
    mesh.nodes.iter_mut().for_each(|x| *x = place(*x));
    for ((name, _), new) in mesh.surfaces.iter_mut().zip(surfaces) {
        *name = new.to_owned();
    }
    mesh
}

/// Names of the surfaces of a quarter of a body around the z axis, from the inside to the outside, from the plane y = 0 to x = 0, and upwards.
const QUARTER: [&str; 6] = ["inner", "outer", "y0", "x0", "bottom", "top"];

/// `cells` equal parts of the interval from `start` to `end`.
fn divided(start: f64, end: f64, cells: usize) -> Vec<f64> {
    (0..=cells).map(|i| start + (end - start) * i as f64 / cells as f64).collect()
}

/// Quarter of a hollow cylinder around the z axis, from `z = 0` to `height`, with `cells` along the radius, around the axis and along z. The
/// surfaces are `inner`, `outer`, `bottom`, `top`, and `y0` and `x0` in the planes y = 0 and x = 0.
pub fn hollow_cylinder(degree: Degree, radii: [f64; 2], height: f64, cells: [usize; 3]) -> MeshData {
    let planes = [
        divided(radii[0], radii[1], cells[0]),
        divided(0.0, 0.5 * PI, cells[1]),
        divided(0.0, height, cells[2]),
    ];
    mapped(degree, [&planes[0], &planes[1], &planes[2]], QUARTER, |[r, angle, z]| {
        [r * angle.cos(), r * angle.sin(), z]
    })
}

/// Quarter of a plate of 0.6 m between the ellipses `(x/2)² + y² = 1` and `(x/3.25)² + (y/2.75)² = 1` in m, with `cells` between the ellipses,
/// around the z axis and along z. Cells at the inner ellipse and at the plane y = 0 are smaller by the factor `ratio` than those at the other
/// end. The surfaces have the names of [`hollow_cylinder`], and the node set `rim` is the line halfway up the outer surface.
///
/// # Panics
/// If the number of cells along z is odd.
pub fn elliptic_plate(degree: Degree, cells: [usize; 3], ratio: f64) -> MeshData {
    assert!(cells[2].is_multiple_of(2), "a layer of nodes lies halfway up");
    const HEIGHT: f64 = 0.6;
    let across = graded(1.0, cells[0], ratio);
    let around = graded(0.5 * PI, cells[1], ratio);
    let along = divided(0.0, HEIGHT, cells[2]);
    let planes: [&[f64]; 3] = [&across, &around, &along];
    let flat = grid(degree, planes);
    let is_on_rim = |&n: &usize| flat.nodes[n][0] == 1.0 && flat.nodes[n][2] == along[cells[2] / 2];
    let rim = (0..flat.nodes.len()).filter(is_on_rim).collect();
    let mut mesh = mapped(degree, planes, QUARTER, |[s, angle, z]| {
        [(2.0 + 1.25 * s) * angle.cos(), (1.0 + 1.75 * s) * angle.sin(), z]
    });
    mesh.node_sets.push(("rim".to_owned(), rim));
    mesh
}

/// Quarter of a body of revolution around the z axis, with lengths in m: a hollow sphere that becomes a cone outside and a cylinder inside. In
/// the plane of r and z, its inner side is an arc of radius 1 from (1, 0) to 45 degrees and a vertical line to z = 1.79. The outer side is an arc of
/// radius 1.4 from (1.4, 0) to 30 degrees, a straight line to (1, 1.39) and a vertical line to (1, 1.79).
///
/// There are `cells` between both sides, around the axis, and in each of five sections along z. Cells at the inner edge of the bottom are smaller
/// by the factor `ratio` than those at the outer side and at the end of the first section. The surfaces have the names of [`hollow_cylinder`].
pub fn tapered_cylinder(degree: Degree, cells: [usize; 3], ratio: f64) -> MeshData {
    const TOP: f64 = 1.79;
    const SHOULDER: f64 = 1.39;
    // Kinks lie between two sections, so that no element contains one.
    let section = |level: f64| (PI / 12.0 * level).sin_cos();
    let inner = |level: f64| {
        let (sin, cos) = section(level.min(3.0));
        [cos, sin + (TOP - sin) * (0.5 * (level - 3.0)).max(0.0)]
    };
    let outer = |level: f64| {
        let (sin, cos) = section(level.min(2.0));
        let [r, z] = [1.4 * cos, 1.4 * sin];
        let share = (0.5 * (level - 2.0)).clamp(0.0, 1.0);
        [r + (1.0 - r) * share, z + (SHOULDER - z) * share + (TOP - SHOULDER) * (level - 4.0).max(0.0)]
    };
    let mut levels = graded(1.0, cells[2], ratio);
    levels.extend(&divided(1.0, 5.0, 4 * cells[2])[1..]);
    let planes = [graded(1.0, cells[0], ratio), divided(0.0, 0.5 * PI, cells[1]), levels];
    mapped(degree, [&planes[0], &planes[1], &planes[2]], QUARTER, |[s, angle, level]| {
        let (inner, outer) = (inner(level), outer(level));
        let [r, z] = [0, 1].map(|d| inner[d] + s * (outer[d] - inner[d]));
        [r * angle.cos(), r * angle.sin(), z]
    })
}

/// Coordinates from 0 to `length` of `cells` cells, each longer than the one before by the same factor. The last
/// is `ratio` times as long as the first.
pub fn graded(length: f64, cells: usize, ratio: f64) -> Vec<f64> {
    let sizes: Vec<_> =
        (0..cells).map(|i| ratio.powf(i as f64 / cells.saturating_sub(1).max(1) as f64)).collect();
    let total: f64 = sizes.iter().sum();
    let mut planes = vec![0.0];
    let mut sum = 0.0;
    for size in &sizes[..cells - 1] {
        sum += size;
        planes.push(length * sum / total);
    }
    planes.push(length);
    planes
}

/// Splits the only region of a mesh into the regions `names`; the second gets the elements whose centroid (of the
/// corners) `in_second` accepts. The faces between them become the surface `joint`.
pub fn divide(
    mut mesh: MeshData,
    names: [&str; 2],
    joint: &str,
    in_second: impl Fn([f64; 3]) -> bool,
) -> MeshData {
    let (second, first): (Vec<_>, Vec<_>) = (0..mesh.elements.len())
        .partition(|&e| in_second(centroid(&mesh.nodes, &mesh.elements.nodes(e)[..4])));
    let corners = |e: usize, face: [usize; 3]| sorted(face.map(|c| mesh.elements.nodes(e)[c]));
    let faces_of_second: std::collections::HashSet<_> =
        second.iter().flat_map(|&e| TET4_FACES.map(|face| corners(e, face))).collect();
    let common: Vec<_> = first
        .iter()
        .flat_map(|&e| (0..4).map(move |local| (e, local)))
        .filter(|&(e, local)| faces_of_second.contains(&corners(e, TET4_FACES[local])))
        .collect();
    let triangles = match &mesh.elements {
        Elements::Tet4(tets) => {
            Triangles::Tri3(common.iter().map(|&(e, local)| TET4_FACES[local].map(|n| tets[e][n])).collect())
        }
        Elements::Tet10(tets) => {
            Triangles::Tri6(common.iter().map(|&(e, local)| TET10_FACES[local].map(|n| tets[e][n])).collect())
        }
    };
    mesh.surfaces.push((joint.to_owned(), triangles));
    mesh.regions = names.into_iter().map(str::to_owned).zip([first, second]).collect();
    mesh
}

/// Grid like [`grid`], whose nodes are moved by up to the fraction `distortion` of the size of their cells, without
/// leaving the faces and edges of the block. Nodes at the coordinates `flat` across the x axis also stay in their plane.
pub fn distorted_grid(degree: Degree, planes: [&[f64]; 3], distortion: f64, flat: &[f64]) -> MeshData {
    let mut random = 0_u64;
    lattice(degree, planes.map(|p| p.len() - 1), |grid| {
        std::array::from_fn(|d| {
            let (i, p) = (grid[d], planes[d]);
            // Drawn for every coordinate, so that `flat` does not change the other ones.
            let shift = distortion * noise(&mut random);
            if i == 0 || i == p.len() - 1 || (d == 0 && flat.contains(&p[i])) {
                return p[i];
            }
            p[i] + shift * (p[i + 1] - p[i]).min(p[i] - p[i - 1])
        })
    })
}

/// Adds the surface `name`: every element face, inside the body or on its boundary, whose three corners `select`
/// accepts.
pub fn add_faces(mesh: &mut MeshData, name: &str, select: impl Fn([f64; 3]) -> bool) {
    let mut found = std::collections::HashSet::new();
    let mut is_new =
        |corners: [usize; 3]| corners.iter().all(|&n| select(mesh.nodes[n])) && found.insert(sorted(corners));
    let triangles = match &mesh.elements {
        Elements::Tet4(tets) => Triangles::Tri3(
            tets.iter()
                .flat_map(|tet| TET4_FACES.map(|face| face.map(|n| tet[n])))
                .filter(|&t| is_new(t))
                .collect(),
        ),
        Elements::Tet10(tets) => Triangles::Tri6(
            tets.iter()
                .flat_map(|tet| TET10_FACES.map(|face| face.map(|n| tet[n])))
                .filter(|&[a, b, c, ..]| is_new([a, b, c]))
                .collect(),
        ),
    };
    mesh.surfaces.push((name.to_owned(), triangles));
}

/// Adds the surface `name`: the triangles of the surface `whole` whose centroid (of the corners) `select` accepts.
///
/// # Panics
/// If there is no surface `whole`.
pub fn add_part(mesh: &mut MeshData, whole: &str, name: &str, select: impl Fn([f64; 3]) -> bool) {
    let (_, triangles) = mesh.surfaces.iter().find(|(name, _)| name == whole).expect("existing surface");
    let part = match triangles {
        Triangles::Tri3(all) => {
            Triangles::Tri3(all.iter().filter(|t| select(centroid(&mesh.nodes, &t[..]))).copied().collect())
        }
        Triangles::Tri6(all) => {
            Triangles::Tri6(all.iter().filter(|t| select(centroid(&mesh.nodes, &t[..3]))).copied().collect())
        }
    };
    mesh.surfaces.push((name.to_owned(), part));
}

/// Adds the surface `name`: every face on the boundary of the body whose three corners `select` accepts. Unlike [`add_faces`], it leaves out the faces
/// inside the body in the same plane.
pub fn add_outer_faces(mesh: &mut MeshData, name: &str, select: impl Fn([f64; 3]) -> bool) {
    add_faces(mesh, name, select);
    let mut count = HashMap::new();
    for e in 0..mesh.elements.len() {
        for face in TET4_FACES {
            *count.entry(sorted(face.map(|c| mesh.elements.nodes(e)[c]))).or_insert(0) += 1;
        }
    }
    let is_outer = |a, b, c| count[&sorted([a, b, c])] == 1;
    match mesh.surfaces.last_mut() {
        Some((_, Triangles::Tri3(all))) => all.retain(|&[a, b, c]| is_outer(a, b, c)),
        Some((_, Triangles::Tri6(all))) => all.retain(|&[a, b, c, ..]| is_outer(a, b, c)),
        None => {}
    }
}

/// Body between surfaces that are divided into the same triangles: `levels[k][i]` is the position of point `i` in surface `k`. Every prism between two
/// neighbouring levels becomes three tetrahedra with straight edges. The first surface is called `bottom`, the last one `top`, and the rest of the boundary
/// `side`; that one is missing if the surfaces are closed.
pub fn layered(degree: Degree, triangles: &[[usize; 3]], levels: &[Vec<[f64; 3]>]) -> MeshData {
    let points = levels[0].len();
    let mut mesh = Corners { nodes: levels.concat(), tets: Vec::new() };
    for low in (0..levels.len() - 1).map(|k| k * points) {
        for &triangle in triangles {
            // The diagonal of every side starts below at the point with the smaller number, so that neighbours agree.
            let [a, b, c] = sorted(triangle).map(|n| n + low);
            let [d, e, f] = [a, b, c].map(|n| n + points);
            for mut tet in [[a, b, c, f], [a, b, e, f], [a, d, e, f]] {
                if volume(tet.map(|n| mesh.nodes[n])) < 0.0 {
                    tet.swap(1, 2);
                }
                mesh.tets.push(tet);
            }
        }
    }
    let last = points * (levels.len() - 1);
    let mut groups = [("bottom", Vec::new()), ("top", Vec::new()), ("side", Vec::new())];
    for face in mesh.boundary() {
        let group = if face.iter().all(|&n| n < points) {
            0
        } else if face.iter().all(|&n| n >= last) {
            1
        } else {
            2
        };
        groups[group].1.push(face);
    }
    let surfaces = groups.into_iter().filter(|(_, faces)| !faces.is_empty()).collect();
    mesh.finish(degree, "body", surfaces, |x| x)
}

/// Solid cylinder around the z axis with nodes at the ascending `radii` and `heights`, for surfaces see [`layered`]. Circles are regular polygons with `sectors` corners and
/// **the area of the circle**, so their corners lie slightly outside. View factors then converge much faster than with corners on the circle: with 24 sectors, that of two discs
/// is wrong by 1e-5 instead of 2.4e-3.
pub fn cylinder(degree: Degree, radii: &[f64], heights: &[f64], sectors: usize) -> MeshData {
    let angle = 2.0 * PI / sectors as f64;
    let stretch = (angle / angle.sin()).sqrt();
    let mut points = vec![[0.0; 2]];
    for r in radii {
        points.extend((0..sectors).map(|i| {
            let (sin, cos) = (angle * i as f64).sin_cos();
            [stretch * r * cos, stretch * r * sin]
        }));
    }
    let mut triangles = Vec::new();
    for i in 0..sectors {
        let at = |ring: usize, i: usize| 1 + ring * sectors + i % sectors;
        triangles.push([0, at(0, i), at(0, i + 1)]);
        for ring in 1..radii.len() {
            let [a, b, c, d] = [at(ring - 1, i), at(ring, i), at(ring, i + 1), at(ring - 1, i + 1)];
            triangles.extend([[a, b, c], [a, c, d]]);
        }
    }
    let levels: Vec<Vec<_>> =
        heights.iter().map(|&z| points.iter().map(|&[x, y]| [x, y, z]).collect()).collect();
    layered(degree, &triangles, &levels)
}

/// Hollow sphere around the origin with one layer of elements. Both surfaces, `bottom` inside and `top` outside, are octahedra whose triangles are divided `level` times into four.
/// Corners on both spheres, and for quadratic elements also the mid-edge nodes between them, lie exactly there.
pub fn hollow_sphere(degree: Degree, radii: [f64; 2], level: usize) -> MeshData {
    let on_sphere = |x: [f64; 3], radius: f64| {
        let length = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        x.map(|v| v / length * radius)
    };
    let middle = |a: [f64; 3], b: [f64; 3]| std::array::from_fn(|d| 0.5 * (a[d] + b[d]));
    let mut points: Vec<[f64; 3]> = vec![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut triangles: Vec<[usize; 3]> =
        (0..4).flat_map(|i| [[i, (i + 1) % 4, 4], [(i + 1) % 4, i, 5]]).collect();
    for _ in 0..level {
        let mut mid_nodes = MidNodes::new();
        triangles = triangles
            .into_iter()
            .flat_map(|[a, b, c]| {
                let [d, e, f] = [[a, b], [b, c], [a, c]].map(|edge| {
                    *mid_nodes.entry(sorted(edge)).or_insert_with(|| {
                        points.push(on_sphere(middle(points[edge[0]], points[edge[1]]), 1.0));
                        points.len() - 1
                    })
                });
                [[a, d, f], [d, b, e], [f, e, c], [d, e, f]]
            })
            .collect();
    }
    let levels = radii.map(|r| points.iter().map(|&x| on_sphere(x, r)).collect());
    let mut mesh = layered(degree, &triangles, &levels);
    if let Elements::Tet10(tets) = &mesh.elements {
        // The corners are the first nodes, level by level.
        let radius = |n: usize| radii[n / points.len()];
        for tet in tets {
            for (edge, &n) in EDGES.iter().zip(&tet[4..]) {
                let [a, b] = edge.map(|c| tet[c]);
                // Edges between the spheres are curved too, or coarse elements would fold over.
                let direction = middle(points[a % points.len()], points[b % points.len()]);
                mesh.nodes[n] = on_sphere(direction, 0.5 * (radius(a) + radius(b)));
            }
        }
    }
    mesh
}

fn centroid(nodes: &[[f64; 3]], corners: &[usize]) -> [f64; 3] {
    std::array::from_fn(|d| corners.iter().map(|&n| nodes[n][d]).sum::<f64>() / corners.len() as f64)
}

/// Block of `cells` with six tetrahedra each. `position` is called for the grid points in order, x first.
fn lattice(degree: Degree, cells: [usize; 3], mut position: impl FnMut([usize; 3]) -> [f64; 3]) -> MeshData {
    let [nx, ny, nz] = cells;
    let index = |[i, j, k]: [usize; 3]| i + (nx + 1) * (j + (ny + 1) * k);
    let mut mesh = Corners::default();
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..=nx {
                mesh.nodes.push(position([i, j, k]));
            }
        }
    }
    // One tetrahedron per order of the three axis steps from the first to the last corner of a cell.
    // Odd permutations are mirror images and swap two nodes to keep a positive volume.
    const PATHS: [([usize; 3], bool); 6] = [
        ([0, 1, 2], true),
        ([1, 2, 0], true),
        ([2, 0, 1], true),
        ([0, 2, 1], false),
        ([2, 1, 0], false),
        ([1, 0, 2], false),
    ];
    for cell in (0..nx * ny * nz).map(|c| [c % nx, c / nx % ny, c / nx / ny]) {
        for (path, even) in PATHS {
            let mut corner = cell;
            let mut tet = [index(cell); 4];
            for (step, axis) in path.into_iter().enumerate() {
                corner[axis] += 1;
                tet[step + 1] = index(corner);
            }
            if !even {
                tet.swap(1, 2);
            }
            mesh.tets.push(tet);
        }
    }
    let (low, high) = (mesh.nodes[0], mesh.nodes[mesh.nodes.len() - 1]);
    let groups = [
        ("x0", 0, low[0]),
        ("x1", 0, high[0]),
        ("y0", 1, low[1]),
        ("y1", 1, high[1]),
        ("z0", 2, low[2]),
        ("z1", 2, high[2]),
    ];
    let boundary = mesh.boundary();
    let surfaces = groups.map(|(name, axis, value)| {
        let on_face = |t: &&[usize; 3]| t.iter().all(|&n| mesh.nodes[n][axis] == value);
        (name, boundary.iter().filter(on_face).copied().collect())
    });
    mesh.finish(degree, "body", surfaces.to_vec(), |x| x)
}

/// Ball of radius 1 around the origin: eight tetrahedra, refined `level` times into eight each.
///
/// Corners on the surface, and for quadratic elements also mid-edge nodes, lie on the sphere. Region
/// `ball`, surface `sphere`.
pub fn ball(degree: Degree, level: usize) -> MeshData {
    let project = |x: [f64; 3]| {
        let r = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        x.map(|v| v / r)
    };
    let mut mesh = Corners {
        nodes: vec![
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        tets: Vec::new(),
    };
    for (a, b) in [(1, 2), (2, 3), (3, 4), (4, 1)] {
        mesh.tets.extend([[0, a, b, 5], [0, b, a, 6]]);
    }
    for _ in 0..level {
        mesh = mesh.refine(project);
    }
    let boundary = mesh.boundary();
    mesh.finish(degree, "ball", vec![("sphere", boundary)], project)
}

/// The octahedron with the corners `±e_d`, divided at its centre into eight quadratic tetrahedra with straight edges. Each one is a region of its own, `t0` to `t7`. The
/// surface is `sphere`, and `inside` has the twelve faces between the elements.
pub fn octahedron() -> MeshData {
    let mut mesh = ball(Degree::Quadratic, 0);
    let Elements::Tet10(elements) = &mesh.elements else { unreachable!("quadratic elements requested") };
    for nodes in elements {
        for (edge, &middle) in EDGES.iter().zip(&nodes[4..]) {
            let [a, b] = edge.map(|c| mesh.nodes[nodes[c]]);
            mesh.nodes[middle] = std::array::from_fn(|d| 0.5 * (a[d] + b[d]));
        }
    }
    mesh.regions = (0..8).map(|e| (format!("t{e}"), vec![e])).collect();
    add_faces(&mut mesh, "inside", |_| true);
    let Triangles::Tri6(all) = &mut mesh.surfaces[1].1 else { unreachable!("quadratic elements requested") };
    // Faces inside contain the centre, the first node.
    all.retain(|face| face.contains(&0));
    mesh
}

/// The part of the ball of radius 1 with positive coordinates, around a core of radius 1/2, with `cells` elements along
/// the radius: two thirds in the core and one third in the shell.
///
/// The regions are `core` and `shell`, and `joint` lies between them. `core_base` and `shell_base` are their faces at
/// z = 0, and `outer` lies on the sphere. Corners on both spheres, and for quadratic elements also mid-edge nodes, are
/// exactly there; all other edges are straight.
///
/// # Panics
/// If `cells` is not a multiple of 3.
pub fn cored_octant(degree: Degree, cells: usize) -> MeshData {
    assert!(cells.is_multiple_of(3), "the core ends between two layers of elements");
    // The lattice also divides the simplex x ≥ y ≥ z of the cube. With a = x - y, b = y - z and c = z, this becomes the
    // simplex a, b, c ≥ 0, a + b + c ≤ cells, and the lattice planes across x become layers a + b + c = const.
    let cube = lattice(Degree::Linear, [cells; 3], |grid| grid.map(|i| i as f64));
    let Elements::Tet4(tets) = cube.elements else { unreachable!("linear elements requested") };
    let mut index = HashMap::new();
    let mut simplex = Corners::default();
    for tet in tets {
        let [x, y, z] = centroid(&cube.nodes, &tet);
        if x > y && y > z {
            simplex.tets.push(tet.map(|n| {
                *index.entry(n).or_insert_with(|| {
                    let [x, y, z] = cube.nodes[n];
                    simplex.nodes.push([x - y, y - z, z]);
                    simplex.nodes.len() - 1
                })
            }));
        }
    }
    let layer = |x: [f64; 3]| x[0] + x[1] + x[2];
    let (middle, last) = ((2 * cells / 3) as f64, cells as f64);
    let boundary = simplex.boundary();
    let surfaces = [("base", 2, 0.0), ("outer", 3, last)].map(|(name, axis, value)| {
        let coordinate = |n: usize| if axis == 3 { layer(simplex.nodes[n]) } else { simplex.nodes[n][axis] };
        (name, boundary.iter().filter(|t| t.iter().all(|&n| coordinate(n) == value)).copied().collect())
    });
    let mesh = simplex.finish(degree, "body", surfaces.to_vec(), |x| x);
    let mut mesh = divide(mesh, ["core", "shell"], "joint", |x| layer(x) > middle);
    add_part(&mut mesh, "base", "core_base", |x| layer(x) < middle);
    add_part(&mut mesh, "base", "shell_base", |x| layer(x) > middle);
    mesh.surfaces.retain(|(name, _)| name != "base");

    // Moves the layers onto spheres. Those of the shell are twice as thick, because elements that stand on the curved
    // joint would fold over if they were much lower than wide.
    let place = |x: [f64; 3], layer: f64| {
        let radius =
            if layer <= middle { 0.5 * layer / middle } else { 1.0 - 0.5 * (last - layer) / (last - middle) };
        let length = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        x.map(|v| if length == 0.0 { 0.0 } else { v / length * radius })
    };
    let layers: Vec<_> = mesh.nodes.iter().map(|&x| layer(x)).collect();
    if let Elements::Tet10(tets) = &mesh.elements {
        for tet in tets {
            for (edge, &n) in EDGES.iter().zip(&tet[4..]) {
                let [a, b] = edge.map(|c| tet[c]);
                let [p, q] = [a, b].map(|n| place(mesh.nodes[n], layers[n]));
                let straight = std::array::from_fn(|d| 0.5 * (p[d] + q[d]));
                let on_sphere = layers[a] == layers[b] && [middle, last].contains(&layers[a]);
                mesh.nodes[n] = if on_sphere { place(straight, layers[a]) } else { straight };
            }
        }
        let corners: std::collections::HashSet<_> = tets.iter().flat_map(|tet| tet[..4].to_vec()).collect();
        for n in corners {
            mesh.nodes[n] = place(mesh.nodes[n], layers[n]);
        }
    } else {
        for (x, &layer) in mesh.nodes.iter_mut().zip(&layers) {
            *x = place(*x, layer);
        }
    }
    mesh
}

/// Linear tetrahedra during construction.
#[derive(Debug, Clone, Default)]
struct Corners {
    nodes: Vec<[f64; 3]>,
    tets: Vec<[usize; 4]>,
}

type MidNodes = HashMap<[usize; 2], usize>;

impl Corners {
    /// Faces that belong to a single tetrahedron, seen from outside.
    fn boundary(&self) -> Vec<[usize; 3]> {
        let faces = || self.tets.iter().flat_map(|tet| FACES.map(|face| face.map(|c| tet[c])));
        let mut count = HashMap::new();
        for face in faces() {
            *count.entry(sorted(face)).or_insert(0) += 1;
        }
        faces().filter(|&face| count[&sorted(face)] == 1).collect()
    }

    /// Adds a node on every edge; `project` moves those on the boundary.
    fn add_mid_nodes(&mut self, project: impl Fn([f64; 3]) -> [f64; 3]) -> MidNodes {
        let edges = |[a, b, c]: [usize; 3]| [[a, b], [b, c], [a, c]].map(sorted);
        let on_boundary: std::collections::HashSet<_> = self.boundary().into_iter().flat_map(edges).collect();
        let mut mid_nodes = MidNodes::new();
        for tet in &self.tets {
            for edge in EDGES.map(|e| sorted(e.map(|c| tet[c]))) {
                mid_nodes.entry(edge).or_insert_with(|| {
                    let [a, b] = edge.map(|n| self.nodes[n]);
                    let middle = std::array::from_fn(|d| 0.5 * (a[d] + b[d]));
                    self.nodes.push(if on_boundary.contains(&edge) { project(middle) } else { middle });
                    self.nodes.len() - 1
                });
            }
        }
        mid_nodes
    }

    /// Cuts off the four corners of each tetrahedron and splits the remaining octahedron along its
    /// shortest diagonal, which keeps the element shapes from degenerating.
    fn refine(mut self, project: impl Fn([f64; 3]) -> [f64; 3]) -> Self {
        let mid_nodes = self.add_mid_nodes(project);
        let mut tets = Vec::with_capacity(8 * self.tets.len());
        for &tet in &self.tets {
            let mid = |a: usize, b: usize| mid_nodes[&sorted([tet[a], tet[b]])];
            for corner in 0..4 {
                tets.push(std::array::from_fn(|c| if c == corner { tet[c] } else { mid(corner, c) }));
            }
            let length = |(a, b): (usize, usize)| {
                let (a, b) = (self.nodes[a], self.nodes[b]);
                a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f64>()
            };
            // Each diagonal joins opposite edges; the other four mid-edge nodes form a ring around it.
            let (m01, m12, m02, m03, m13, m23) =
                (mid(0, 1), mid(1, 2), mid(0, 2), mid(0, 3), mid(1, 3), mid(2, 3));
            let choices = [
                ((m01, m23), [m02, m12, m13, m03]),
                ((m02, m13), [m01, m03, m23, m12]),
                ((m03, m12), [m01, m13, m23, m02]),
            ];
            let shortest = choices.into_iter().min_by(|a, b| length(a.0).total_cmp(&length(b.0)));
            let ((a, b), ring) = shortest.expect("three diagonals");
            for i in 0..4 {
                let mut child = [a, b, ring[i], ring[(i + 1) % 4]];
                if volume(child.map(|n| self.nodes[n])) < 0.0 {
                    child.swap(2, 3);
                }
                tets.push(child);
            }
        }
        Self { nodes: self.nodes, tets }
    }

    /// Adds mid-edge nodes if needed, and one-based tags.
    fn finish(
        mut self,
        degree: Degree,
        region: &str,
        surfaces: Vec<(&str, Vec<[usize; 3]>)>,
        project: impl Fn([f64; 3]) -> [f64; 3],
    ) -> MeshData {
        let surfaces = surfaces.into_iter().map(|(name, triangles)| (name.to_owned(), triangles));
        let count = self.tets.len();
        let (elements, surfaces) = match degree {
            Degree::Linear => {
                (Elements::Tet4(self.tets), surfaces.map(|(name, t)| (name, Triangles::Tri3(t))).collect())
            }
            Degree::Quadratic => {
                let mid_nodes = self.add_mid_nodes(project);
                let mid = |a, b| mid_nodes[&sorted([a, b])];
                let elements = self.tets.iter().map(|tet| {
                    std::array::from_fn(|n| match n.checked_sub(4) {
                        None => tet[n],
                        Some(e) => mid(tet[EDGES[e][0]], tet[EDGES[e][1]]),
                    })
                });
                let quadratic = |[a, b, c]: [usize; 3]| [a, b, c, mid(a, b), mid(b, c), mid(a, c)];
                let surfaces = surfaces.map(|(name, triangles)| {
                    (name, Triangles::Tri6(triangles.into_iter().map(quadratic).collect()))
                });
                (Elements::Tet10(elements.collect()), surfaces.collect())
            }
        };
        MeshData {
            node_tags: (1..=self.nodes.len() as u64).collect(),
            nodes: self.nodes,
            elements,
            element_tags: (1..=count as u64).collect(),
            regions: vec![(region.to_owned(), (0..count).collect())],
            surfaces,
            node_sets: Vec::new(),
        }
    }
}

fn sorted<const N: usize>(mut nodes: [usize; N]) -> [usize; N] {
    nodes.sort_unstable();
    nodes
}

/// Six times the signed volume of a tetrahedron.
fn volume([o, a, b, c]: [[f64; 3]; 4]) -> f64 {
    let [a, b, c] = [a, b, c].map(|p| [p[0] - o[0], p[1] - o[1], p[2] - o[2]]);
    (a[1] * b[2] - a[2] * b[1]) * c[0]
        + (a[2] * b[0] - a[0] * b[2]) * c[1]
        + (a[0] * b[1] - a[1] * b[0]) * c[2]
}

/// Reproducible pseudo-random number in [-1, 1) (SplitMix64).
fn noise(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) as f64 / 2.0_f64.powi(63) - 1.0
}

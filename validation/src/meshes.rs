//! Meshes generated in code, for exact solutions and convergence studies.

use std::collections::HashMap;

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
    let [nx, ny, nz] = cells;
    let index = |[i, j, k]: [usize; 3]| i + (nx + 1) * (j + (ny + 1) * k);
    let mut mesh = Corners::default();
    let mut random = 0_u64;
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..=nx {
                let grid = [i, j, k];
                mesh.nodes.push(std::array::from_fn(|d| {
                    let on_boundary = grid[d] == 0 || grid[d] == cells[d];
                    let shift = if on_boundary { 0.0 } else { distortion * noise(&mut random) };
                    // Exact at both ends, so that coordinates identify the faces.
                    if grid[d] == cells[d] {
                        size[d]
                    } else {
                        size[d] * (grid[d] as f64 + shift) / cells[d] as f64
                    }
                }));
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
    let groups = [
        ("x0", 0, 0.0),
        ("x1", 0, size[0]),
        ("y0", 1, 0.0),
        ("y1", 1, size[1]),
        ("z0", 2, 0.0),
        ("z1", 2, size[2]),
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

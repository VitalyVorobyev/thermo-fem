//! Outer surface of a mesh as flat triangles and lines.

use std::collections::HashMap;

use thermo_fem::mesh::{Elements, Mesh};

/// A node seen from one region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Vertex {
    pub node: usize,
    pub region: usize,
}

/// Faces that belong to one element only, and the lines that show the shape.
pub(crate) struct Skin {
    pub vertices: Vec<Vertex>,
    pub triangles: Vec<[u32; 3]>,
    pub lines: Vec<[u32; 2]>,
}

/// A face beside an edge.
struct Side {
    normal: [f64; 3],
    region: usize,
    /// Vertices of the face along the edge.
    along: Vec<u32>,
}

/// Corners of the faces of a tetrahedron, which turn right-handed about the outward normal.
const FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
/// Nodes of a tetrahedron on the edges between two corners.
const MIDDLES: [[usize; 4]; 4] = [[0, 4, 6, 7], [4, 0, 5, 8], [6, 5, 0, 9], [7, 8, 9, 0]];
/// Cosine of the angle between two faces above which their common edge is not drawn: 30°.
const SMOOTH: f64 = 0.866;

impl Skin {
    pub fn new(mesh: &Mesh) -> Self {
        let tetrahedra: Vec<&[usize]> = match mesh.elements() {
            Elements::Tet4(all) => all.iter().map(|nodes| &nodes[..]).collect(),
            Elements::Tet10(all) => all.iter().map(|nodes| &nodes[..]).collect(),
        };
        let corners = |nodes: &[usize], face: [usize; 3]| {
            let mut corners = face.map(|i| nodes[i]);
            corners.sort_unstable();
            corners
        };
        let mut uses = HashMap::new();
        for nodes in &tetrahedra {
            for face in FACES {
                *uses.entry(corners(nodes, face)).or_insert(0) += 1;
            }
        }
        let mut skin = Self { vertices: Vec::new(), triangles: Vec::new(), lines: Vec::new() };
        let mut indices = HashMap::new();
        let mut edges: HashMap<[usize; 2], Vec<Side>> = HashMap::new();
        for (nodes, &region) in tetrahedra.iter().zip(mesh.element_regions()) {
            for face in FACES {
                if uses[&corners(nodes, face)] > 1 {
                    continue;
                }
                let mut vertex = |local: usize| {
                    let vertex = Vertex { node: nodes[local], region };
                    *indices.entry(vertex).or_insert_with(|| {
                        skin.vertices.push(vertex);
                        skin.vertices.len() as u32 - 1
                    })
                };
                let [a, b, c] = face;
                let [p, q, r] = face.map(&mut vertex);
                let middles =
                    (nodes.len() == 10).then(|| [[a, b], [b, c], [c, a]].map(|[i, j]| vertex(MIDDLES[i][j])));
                match middles {
                    Some([pq, qr, rp]) => {
                        skin.triangles.extend([[p, pq, rp], [pq, q, qr], [rp, qr, r], [pq, qr, rp]]);
                    }
                    None => skin.triangles.push([p, q, r]),
                }
                let normal = normal(face.map(|i| mesh.nodes()[nodes[i]]));
                for (k, [(i, first), (j, last)]) in
                    [[(a, p), (b, q)], [(b, q), (c, r)], [(c, r), (a, p)]].into_iter().enumerate()
                {
                    let mut ends = [nodes[i], nodes[j]];
                    ends.sort_unstable();
                    let between = middles.map(|middles| middles[k]);
                    let along = [Some(first), between, Some(last)].into_iter().flatten().collect();
                    edges.entry(ends).or_default().push(Side { normal, region, along });
                }
            }
        }
        for beside in edges.values() {
            let smooth = matches!(&beside[..], [a, b] if a.region == b.region
                && a.normal.iter().zip(b.normal).map(|(a, b)| a * b).sum::<f64>() > SMOOTH);
            if !smooth {
                skin.lines.extend(beside[0].along.windows(2).map(|ends| [ends[0], ends[1]]));
            }
        }
        // The order of a map differs from run to run.
        skin.lines.sort_unstable();
        skin
    }
}

/// Unit normal of a triangle.
fn normal([a, b, c]: [[f64; 3]; 3]) -> [f64; 3] {
    let [u, v]: [[f64; 3]; 2] = [b, c].map(|x| std::array::from_fn(|i| x[i] - a[i]));
    let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let length = n.iter().map(|n| n * n).sum::<f64>().sqrt();
    n.map(|n| n / length)
}

#[cfg(test)]
mod tests {
    use thermo_fem::mesh::MeshData;

    use super::*;

    const BOARD: &[u8] = include_bytes!("../../../validation/reference/bonded_board/mesh.msh");

    fn board() -> Mesh {
        let data: MeshData = thermo_fem_io::parse_msh_data(BOARD).expect("valid mesh");
        Mesh::new(data).expect("valid mesh")
    }

    /// The triangles enclose the volume of the parts, as their drawing gives it: V = ∮ x·n / 3 dA.
    #[test]
    fn triangles_enclose_the_volume() {
        let mesh = board();
        let skin = Skin::new(&mesh);
        let volume: f64 = skin
            .triangles
            .iter()
            .map(|corners| {
                let [a, b, c] = corners.map(|i| mesh.nodes()[skin.vertices[i as usize].node]);
                let cross = [b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]];
                (a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2]) / 6.0
            })
            .sum();
        let housing = 0.06 * 0.04 * 0.004 + (0.008 + 0.01) * 0.04 * 0.006;
        let others = (0.008 + 0.01) * 0.04 * 0.0008 + 0.066 * 0.04 * 0.0016 + 0.016 * 0.012 * 0.002;
        assert!((volume - housing - others).abs() < 1e-12 * volume, "{volume:e}");
    }

    /// All parts are boxes. Every line lies on an edge of one, and none crosses a face.
    #[test]
    fn lines_follow_the_edges_of_the_boxes() {
        let mesh = board();
        let skin = Skin::new(&mesh);
        // Planes of the boxes along each axis.
        let planes = [
            &[0.0, 0.008, 0.022, 0.038, 0.05, 0.06, 0.066][..],
            &[0.0, 0.01, 0.022, 0.04],
            &[0.0, 0.004, 0.01, 0.0108, 0.0124, 0.0144],
        ];
        assert!(!skin.lines.is_empty());
        for line in &skin.lines {
            let [a, b] = line.map(|i| mesh.nodes()[skin.vertices[i as usize].node]);
            let fixed = (0..3).filter(|&i| {
                (a[i] - b[i]).abs() < 1e-9 && planes[i].iter().any(|plane| (a[i] - plane).abs() < 1e-9)
            });
            assert_eq!(fixed.count(), 2, "{a:?} to {b:?}");
        }
    }
}

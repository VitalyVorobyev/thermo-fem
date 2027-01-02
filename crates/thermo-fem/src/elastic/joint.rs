//! Joints that give way (book chapter "Thermo-elasticity", section "Joints that give way").
//!
//! Both sides of such a joint have displacements of their own, and springs spread over its area connect them.

use std::collections::{BTreeMap, HashMap};

use super::motion::cross;
use super::support::{HeldNode, unit};
use super::{ElasticError, Formulation, add};
use crate::assembly::SymmetricMatrix;
use crate::element::quadrature::TRI_7;
use crate::element::{ReferenceElement, Tri3, Tri6, map_surface};
use crate::integrate::{dot, face_array, length};
use crate::mesh::{Elements, Face, Facet, Mesh, Surface};

/// Stiffness per area of a joint between two parts, in N/m³: the stress in Pa for each metre by which its sides move against each other.
///
/// A layer of thickness `t`, much thinner than wide, with Young's modulus `E` and shear modulus `G` has about `E/t` to
/// `(1-ν) E / ((1+ν) (1-2ν) t)` along the normal, depending on whether it can contract sideways, and `G/t` along the face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticJoint {
    /// Along the normal, for tension and pressure alike. Must be positive.
    pub normal: f64,
    /// In all directions along the face. With zero, the parts slide without friction.
    pub tangential: f64,
}

impl ElasticJoint {
    /// Stress in Pa for a displacement `u` in m at a place with the unit normal `n`.
    fn stress(self, u: [f64; 3], n: [f64; 3]) -> [f64; 3] {
        let along = (self.normal - self.tangential) * dot(n, u);
        std::array::from_fn(|i| self.tangential * u[i] + along * n[i])
    }
}

/// Joints of a model with the places that they connect.
pub(super) struct Joints<'a> {
    mesh: &'a Mesh,
    all: Vec<Joint<'a>>,
    /// For each node that the other side of a joint does not share, the position of this joint in `all`.
    open: BTreeMap<usize, usize>,
}

struct Joint<'a> {
    surface: &'a Surface,
    stiffness: ElasticJoint,
    /// Nodes on the first side of every facet, then those opposite in the same order.
    nodes: Vec<Vec<usize>>,
}

/// Part of a joint around an integration point.
struct Patch<const N: usize> {
    shape: [f64; N],
    position: [f64; 3],
    normal: [f64; 3],
    /// In m².
    area: f64,
}

/// What a facet of a joint prevents if the elements on its sides do not deform.
pub(super) struct Contact {
    /// Position of the joint among all.
    pub joint: usize,
    /// Elements on both sides.
    pub elements: [usize; 2],
    /// Whether only displacements along the normal count.
    pub slides: bool,
    /// Position, unit normal and area in m² of the integration points.
    pub points: [([f64; 3], [f64; 3], f64); TRI_7.points.len()],
    /// Largest sine of the angle to the normals of its neighbours, if they look like parts of the same smooth surface. The facets leave the normal uncertain by about this much.
    pub uncertainty: f64,
}

/// Unit normals of a facet at the ends of one of its edges.
struct AtEdge {
    facet: usize,
    normals: [[f64; 3]; 2],
}

/// Sine of the largest angle between the normals of neighbouring facets that stand for a smooth surface. Beyond 30°, the edge between them is taken for a real one.
const SMOOTH: f64 = 0.5;

fn patches<S: ReferenceElement<2, N>, const N: usize>(x: [[f64; 3]; N]) -> [Patch<N>; TRI_7.points.len()] {
    std::array::from_fn(|i| {
        let point = &TRI_7.points[i];
        let shape = S::values(point.xi);
        let normal = map_surface::<S, N>(&x, point.xi).area_vector;
        let position = std::array::from_fn(|i| x.iter().zip(shape).map(|(x, shape)| x[i] * shape).sum());
        Patch { shape, position, normal: unit(normal), area: length(normal) * point.weight }
    })
}

impl<'a> Joints<'a> {
    /// Checks the joints, and returns them with the node whose displacement each node shares.
    pub fn new(
        mesh: &'a Mesh,
        model: &BTreeMap<String, ElasticJoint>,
        formulations: &[Formulation],
    ) -> Result<(Self, Vec<usize>), ElasticError> {
        let mut joint_of: HashMap<(usize, usize), &String> = HashMap::new();
        let mut surfaces = Vec::new();
        for (name, stiffness) in model {
            let ElasticJoint { normal, tangential } = *stiffness;
            if !(normal > 0.0 && normal.is_finite() && tangential >= 0.0 && tangential.is_finite()) {
                return Err(ElasticError::JointStiffness { name: name.clone(), normal, tangential });
            }
            let surface = mesh.find_surface(name)?;
            if !mesh.is_split(surface) {
                return Err(ElasticError::NotSplit(name.clone()));
            }
            for face in sides(surface) {
                if let Some(first) = joint_of.insert((face.element, face.local), name) {
                    let (first, second) = (first.clone(), name.clone());
                    return Err(ElasticError::OverlappingJoints { first, second });
                }
                let region = mesh.element_regions()[face.element];
                if formulations[region] == Formulation::NearlyIncompressible {
                    let region = mesh.regions()[region].name().to_owned();
                    return Err(ElasticError::IncompressibleJoint { joint: name.clone(), region });
                }
            }
            surfaces.push((surface, *stiffness));
        }
        let owners = mesh.joined_nodes(|face| joint_of.contains_key(&(face.element, face.local)));
        let (mut all, mut open) = (Vec::new(), BTreeMap::new());
        for (position, (surface, stiffness)) in surfaces.into_iter().enumerate() {
            if !mesh.opens(surface, |node| owners[node]) {
                return Err(ElasticError::ClosedJoint(surface.name().into()));
            }
            let of_facet = |facet: &Facet| {
                let nodes = mesh.face_nodes(facet.face).chain(mesh.opposite_nodes(*facet)?);
                Some(nodes.map(|node| owners[node]).collect::<Vec<_>>())
            };
            // The mesh is split at the surface, so every facet has two sides.
            let nodes: Vec<_> = surface.facets().iter().filter_map(of_facet).collect();
            for nodes in &nodes {
                let (first, second) = nodes.split_at(nodes.len() / 2);
                let apart = first.iter().zip(second).filter(|(a, b)| a != b);
                open.extend(apart.flat_map(|(&a, &b)| [(a, position), (b, position)]));
            }
            all.push(Joint { surface, stiffness, nodes });
        }
        let joints = Self { mesh, all, open };
        joints.check_ties(&owners)?;
        Ok((joints, owners))
    }

    /// The conditions of ties join the sides of all split surfaces.
    fn check_ties(&self, owners: &[usize]) -> Result<(), ElasticError> {
        for tie in self.mesh.ties() {
            let nodes = tie.pairs.iter().flat_map(|pair| pair.faces).flat_map(|f| self.mesh.face_nodes(f));
            if let Some(joint) = nodes.map(|node| owners[node]).find_map(|node| self.at(node)) {
                return Err(ElasticError::JointAtTie { joint: joint.into(), tie: tie.name().into() });
            }
        }
        Ok(())
    }

    /// Name of a joint whose sides have displacements of their own at a node.
    pub fn at(&self, node: usize) -> Option<&str> {
        self.open.get(&node).map(|&joint| self.all[joint].surface.name())
    }

    /// Name of a joint that has a face in common with a surface.
    pub fn on(&self, surface: &Surface) -> Option<&str> {
        let faces: std::collections::HashSet<_> =
            sides(surface).map(|face| (face.element, face.local)).collect();
        let meets = |joint: &&Joint<'_>| sides(joint.surface).any(|f| faces.contains(&(f.element, f.local)));
        self.all.iter().find(meets).map(|joint| joint.surface.name())
    }

    /// Nodes that each facet connects.
    pub fn groups(&self) -> impl Iterator<Item = &[usize]> {
        self.all.iter().flat_map(|joint| joint.nodes.iter().map(|nodes| &nodes[..]))
    }

    /// Adds `∫ Δv · k Δu dA` with the jump `Δu` of the displacement, in the axes of supported nodes.
    pub fn add_to(&self, matrix: &mut SymmetricMatrix, held: &BTreeMap<usize, HeldNode>) {
        match self.mesh.elements() {
            Elements::Tet4(_) => self.add_facets::<Tri3, 3, 18>(matrix, held),
            Elements::Tet10(_) => self.add_facets::<Tri6, 6, 36>(matrix, held),
        }
    }

    /// `M` is the number of unknowns on both sides, `6 N`.
    fn add_facets<S: ReferenceElement<2, N>, const N: usize, const M: usize>(
        &self,
        matrix: &mut SymmetricMatrix,
        held: &BTreeMap<usize, HeldNode>,
    ) {
        for Joint { stiffness, nodes, .. } in &self.all {
            let unknowns: Vec<[usize; M]> =
                nodes.iter().map(|nodes| std::array::from_fn(|i| 3 * nodes[i / 3] + i % 3)).collect();
            let of_facet = |facet: usize| {
                let nodes = &nodes[facet];
                let axes: [[[f64; 3]; 3]; M] = std::array::from_fn(|i| match nodes.get(i) {
                    Some(node) => held.get(node).map_or_else(HeldNode::fixed_axes, |held| held.axes),
                    None => [[0.0; 3]; 3],
                });
                let mut local = [[0.0; M]; M];
                for Patch { shape, normal, area, .. } in patches::<S, N>(self.corners(nodes)) {
                    // Jump of the displacement by a unit of each unknown.
                    let jump: [[f64; 3]; M] = std::array::from_fn(|unknown| {
                        let (node, axis) = (unknown / 3, unknown % 3);
                        let size = if node < N { -shape[node] } else { shape[node - N] };
                        axes[node][axis].map(|v| size * v)
                    });
                    for b in 0..M {
                        let force = stiffness.stress(jump[b], normal).map(|stress| stress * area);
                        for a in 0..=b {
                            local[a][b] += dot(jump[a], force);
                        }
                    }
                }
                Ok::<_, std::convert::Infallible>(local)
            };
            let Ok(()) = matrix.add(&unknowns, of_facet);
        }
    }

    fn corners<const N: usize>(&self, nodes: &[usize]) -> [[f64; 3]; N] {
        std::array::from_fn(|i| self.mesh.nodes()[nodes[i]])
    }

    /// Force in N through every joint on the side whose normal is that of the surface, for the displacement in m of each node.
    pub fn forces(&self, displacement: &[[f64; 3]]) -> BTreeMap<String, [f64; 3]> {
        fn run<S: ReferenceElement<2, N>, const N: usize>(
            joints: &Joints<'_>,
            joint: &Joint<'_>,
            displacement: &[[f64; 3]],
        ) -> [f64; 3] {
            let mut sum = [0.0; 3];
            for nodes in &joint.nodes {
                for Patch { shape, normal, area, .. } in patches::<S, N>(joints.corners(nodes)) {
                    let mut jump = [0.0; 3];
                    for (a, shape) in shape.into_iter().enumerate() {
                        let [first, second] = [nodes[a], nodes[a + N]].map(|node| displacement[node]);
                        add(&mut jump, std::array::from_fn(|i| shape * (second[i] - first[i])));
                    }
                    add(&mut sum, joint.stiffness.stress(jump, normal).map(|stress| stress * area));
                }
            }
            sum
        }
        let force = |joint: &Joint<'_>| match self.mesh.elements() {
            Elements::Tet4(_) => run::<Tri3, 3>(self, joint, displacement),
            Elements::Tet10(_) => run::<Tri6, 6>(self, joint, displacement),
        };
        self.all.iter().map(|joint| (joint.surface.name().to_owned(), force(joint))).collect()
    }

    /// The facets of all joints, for the check of rigid motions.
    pub fn contacts(&self) -> Vec<Contact> {
        match self.mesh.elements() {
            Elements::Tet4(_) => self.contacts_of::<Tri3, 3>(),
            Elements::Tet10(_) => self.contacts_of::<Tri6, 6>(),
        }
    }

    fn contacts_of<S: ReferenceElement<2, N>, const N: usize>(&self) -> Vec<Contact> {
        const CORNERS: [[f64; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let mut contacts = Vec::new();
        // By joint and the tags of the ends. Faces of different joints do not stand for one smooth surface.
        let mut edges: HashMap<(usize, [u64; 2]), Vec<AtEdge>> = HashMap::new();
        for (position, Joint { surface, stiffness, .. }) in self.all.iter().enumerate() {
            let slides = stiffness.tangential == 0.0;
            for facet in surface.facets() {
                let Some(opposite) = facet.opposite else { continue };
                let nodes = face_array::<N>(self.mesh, facet.face);
                let x = nodes.map(|node| self.mesh.nodes()[node]);
                if slides {
                    let normals = CORNERS.map(|xi| unit(map_surface::<S, N>(&x, xi).area_vector));
                    for [a, b] in [[0, 1], [1, 2], [2, 0]] {
                        let tag = |corner: usize| self.mesh.node_tags()[nodes[corner]];
                        let [a, b] = if tag(a) < tag(b) { [a, b] } else { [b, a] };
                        let facet = AtEdge { facet: contacts.len(), normals: [normals[a], normals[b]] };
                        edges.entry((position, [tag(a), tag(b)])).or_default().push(facet);
                    }
                }
                contacts.push(Contact {
                    joint: position,
                    elements: [facet.face.element, opposite.element],
                    slides,
                    points: patches::<S, N>(x).map(|patch| (patch.position, patch.normal, patch.area)),
                    uncertainty: 0.0,
                });
            }
        }
        for facets in edges.values() {
            for (i, a) in facets.iter().enumerate() {
                for b in &facets[i + 1..] {
                    let sine = |end: usize| length(cross(a.normals[end], b.normals[end]));
                    let largest = sine(0).max(sine(1));
                    if largest <= SMOOTH {
                        for facet in [a.facet, b.facet] {
                            let uncertainty = &mut contacts[facet].uncertainty;
                            *uncertainty = uncertainty.max(largest);
                        }
                    }
                }
            }
        }
        contacts
    }
}

/// Faces on both sides of a surface inside the body.
fn sides(surface: &Surface) -> impl Iterator<Item = Face> + '_ {
    surface.facets().iter().flat_map(|facet| std::iter::once(facet.face).chain(facet.opposite))
}

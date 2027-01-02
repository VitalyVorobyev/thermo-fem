//! Joints that give way (book chapter "Joints that give way").
//!
//! The sides of a joint have nodes of their own. Side 1 is that of the element whose outward normal `n` the surface has. The joint pulls on it with the traction
//! `-K (u₁ - u₂)`, `K = kₙ n nᵀ + kₜ (I - n nᵀ)`, and with the opposite on side 2. Its energy `½ ∫ (u₁ - u₂)·K (u₁ - u₂) dA` adds a symmetric positive
//! semidefinite matrix to that of the parts.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::convert::Infallible;

use super::motion::Groups;
use super::seat::{self, Kinks, Shape};
use super::support::HeldNode;
use super::{ElasticError, ElasticModel, Formulation, add};
use crate::assembly::SymmetricMatrix;
use crate::integrate::{self, dot};
use crate::mesh::{Elements, Facet, Mesh, Surface};

/// Stress in Pa that the two sides of a surface exert on each other for each metre by which they are displaced against each other, that is, in N/m³.
///
/// The joint is linear: it pulls as well as it pushes, and neither opens nor slips. It does not expand with temperature.
///
/// For a thin layer of soft glue with Lamé's constants `λ` and `μ` and the thickness `t`, `normal` is `(λ + 2 μ) / t` and `tangential` is `μ / t`. See the book chapter
/// "Joints that give way" for the limits of this.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticJoint {
    /// Resistance to opening and closing, above zero.
    pub normal: f64,
    /// Resistance to sliding in any direction. With zero, the sides slide on each other without friction.
    pub tangential: f64,
}

/// The joints of a model, by name.
pub(super) struct Joints<'a> {
    mesh: &'a Mesh,
    all: BTreeMap<String, Joint>,
    /// For every node the one whose displacement it shares.
    pub owners: Vec<usize>,
    /// Tags of the places whose copies of a node do not all move together.
    divided: HashSet<u64>,
}

struct Joint {
    stiffness: ElasticJoint,
    /// Faces with their nodes on side 1, followed by those at the same places on side 2.
    facets: Vec<(Facet, Vec<usize>)>,
    /// For each of them the shape of the seat, if the sides slide on each other.
    shapes: Vec<Option<Shape>>,
}

/// Curved face of a joint without tangential stiffness.
pub(super) struct CurvedFacet<'j> {
    pub joint: &'j str,
    pub facet: &'j Facet,
    /// Number of the smooth surface that it belongs to, also across joints.
    pub patch: usize,
    pub kinks: &'j Kinks,
}

/// Point of integration on a joint.
struct JointPoint<'p> {
    /// Nodes of both sides and the factors with which their displacements add up to `u₁ - u₂`.
    jump: &'p [(usize, f64)],
    normal: [f64; 3],
    /// Area in m².
    area: f64,
}

impl<'a> Joints<'a> {
    pub fn new(mesh: &'a Mesh, model: &ElasticModel) -> Result<Self, ElasticError> {
        let mut all = BTreeMap::new();
        let mut joint_of = HashMap::new();
        for (name, &stiffness) in &model.joints {
            let ElasticJoint { normal, tangential } = stiffness;
            let (is_normal, is_tangential) = (normal > 0.0, tangential >= 0.0);
            for (direction, value, is_valid) in
                [("normal", normal, is_normal), ("tangential", tangential, is_tangential)]
            {
                if !(is_valid && value.is_finite()) {
                    return Err(ElasticError::JointStiffness { name: name.clone(), direction, value });
                }
            }
            let surface = mesh.find_surface(name)?;
            if !mesh.is_split(surface) {
                return Err(ElasticError::NotSplit(name.clone()));
            }
            for face in surface.facets().iter().flat_map(|f| [Some(f.face), f.opposite]).flatten() {
                if let Some(first) = joint_of.insert((face.element, face.local), name)
                    && first != name
                {
                    let (first, second) = (first.clone(), name.clone());
                    return Err(ElasticError::OverlappingJoints { first, second });
                }
                let region = mesh.regions()[mesh.element_regions()[face.element]].name();
                if model.formulations.get(region) == Some(&Formulation::NearlyIncompressible) {
                    let (joint, region) = (name.clone(), region.to_owned());
                    return Err(ElasticError::JointFormulation { joint, region });
                }
            }
            let sides = |&facet: &Facet| {
                let opposite = mesh.opposite_nodes(facet).unwrap_or_default();
                (facet, mesh.face_nodes(facet.face).chain(opposite).collect())
            };
            let facets: Vec<_> = surface.facets().iter().map(sides).collect();
            let shapes = vec![None; facets.len()];
            all.insert(name.clone(), Joint { stiffness, facets, shapes });
        }
        let is_joint = |facet: &Facet| joint_of.contains_key(&(facet.face.element, facet.face.local));
        let owners = owners(mesh, &all, is_joint);
        let sliding = all.values_mut().filter(|joint| joint.stiffness.tangential == 0.0);
        let sliding = sliding.flat_map(|joint| joint.facets.iter().zip(&mut joint.shapes));
        let (facets, places): (Vec<_>, Vec<_>) = sliding.map(|((facet, _), shape)| (*facet, shape)).unzip();
        if !facets.is_empty() {
            let shapes = seat::shapes(mesh, &owners, &facets);
            places.into_iter().zip(shapes).for_each(|(place, shape)| *place = Some(shape));
        }
        let mut first = HashMap::new();
        let copies = mesh.node_tags().iter().zip(&owners);
        let divided =
            copies.filter(|&(tag, owner)| first.entry(tag).or_insert(owner) != &owner).map(|(tag, _)| *tag);
        let divided = divided.collect();
        let joints = Self { mesh, owners, divided, all };
        joints.check_open()?;
        joints.check_ties()?;
        Ok(joints)
    }

    /// Checks that the sides of every patch have some nodes of their own. With other surfaces at which the mesh is split, they can have them in the mesh but
    /// not here, because those are bonded.
    fn check_open(&self) -> Result<(), ElasticError> {
        for (name, joint) in &self.all {
            let is_open = |nodes: &[usize]| {
                let (first, second) = nodes.split_at(nodes.len() / 2);
                first.iter().zip(second).any(|(&a, &b)| self.owners[a] != self.owners[b])
            };
            let open: Vec<_> = joint.facets.iter().map(|(_, nodes)| is_open(nodes)).collect();
            if !self.mesh.find_surface(name)?.has_in_every_patch(self.mesh, |facet| open[facet]) {
                return Err(ElasticError::ClosedJoint(name.clone()));
            }
        }
        Ok(())
    }

    /// Checks that no tie holds a node whose copies move separately: the conditions of a tie count them as one, with the number that the node had before the mesh was split.
    fn check_ties(&self) -> Result<(), ElasticError> {
        for tie in self.mesh.ties() {
            if let Some(joint) = self.between(tie.nodes_in_conditions(self.mesh)) {
                let (joint, tie) = (joint.to_owned(), tie.name().to_owned());
                return Err(ElasticError::JointAtTie { joint, tie });
            }
        }
        Ok(())
    }

    /// Name of the joint that divides the place of one of these nodes, if there is one. The node itself may lie on none of its faces, if it belongs to a part that is bonded
    /// to one side or touches the joint only at an edge.
    pub fn between(&self, nodes: impl IntoIterator<Item = usize>) -> Option<&str> {
        let tags = self.mesh.node_tags();
        let places: HashSet<_> =
            nodes.into_iter().map(|node| tags[node]).filter(|tag| self.divided.contains(tag)).collect();
        let is_there = |nodes: &[usize]| nodes.iter().any(|&node| places.contains(&tags[node]));
        let mut joints = self.all.iter().filter(|_| !places.is_empty());
        joints
            .find(|(_, joint)| joint.facets.iter().any(|(_, nodes)| is_there(nodes)))
            .map(|(name, _)| name.as_str())
    }

    /// Name of the joint that has a face in common with this surface, if there is one.
    pub fn at(&self, surface: &Surface) -> Option<&str> {
        let faces = |facet: &Facet| [Some(facet.face), facet.opposite].into_iter().flatten();
        let key = |face: crate::mesh::Face| (face.element, face.local);
        let on_surface: BTreeSet<_> = surface.facets().iter().flat_map(faces).map(key).collect();
        let is_common = |(facet, _): &(Facet, _)| on_surface.contains(&key(facet.face));
        self.all.iter().find(|(_, joint)| joint.facets.iter().any(is_common)).map(|(name, _)| name.as_str())
    }

    /// The nodes that share displacements with those of each face, on both sides.
    pub fn groups(&self) -> Vec<Vec<usize>> {
        let facets = self.all.values().flat_map(|joint| &joint.facets);
        facets.map(|(_, nodes)| nodes.iter().map(|&node| self.owners[node]).collect()).collect()
    }

    /// Adds `∫ ΔNᵀ K ΔN dA` in the axes of supported nodes, with the shape functions `ΔN` of the jump.
    pub fn add_stiffness(&self, matrix: &mut SymmetricMatrix, held: &BTreeMap<usize, HeldNode>) {
        match self.mesh.elements() {
            Elements::Tet4(_) => self.add_facets::<18>(matrix, held),
            Elements::Tet10(_) => self.add_facets::<36>(matrix, held),
        }
    }

    /// For faces with `M` unknowns on both sides together.
    fn add_facets<const M: usize>(&self, matrix: &mut SymmetricMatrix, held: &BTreeMap<usize, HeldNode>) {
        for Joint { stiffness: ElasticJoint { normal, tangential }, facets, .. } in self.all.values() {
            let of_facet = |(_, nodes): &(Facet, Vec<usize>)| -> [usize; M] {
                std::array::from_fn(|i| 3 * self.owners[nodes[i / 3]] + i % 3)
            };
            let unknowns: Vec<_> = facets.iter().map(of_facet).collect();
            let stiffness = |index: usize| {
                let axes = |i: usize| {
                    let held = held.get(&(unknowns[index][i] / 3));
                    held.map_or_else(HeldNode::fixed_axes, |held| held.axes)[i % 3]
                };
                let along: [[f64; 3]; M] = std::array::from_fn(axes);
                let mut local = [[0.0; M]; M];
                self.at_points(&facets[index], |JointPoint { jump, normal: n, area }| {
                    let across = along.map(|axis| dot(axis, n));
                    for b in 0..M {
                        for a in 0..=b {
                            let of_normal = across[a] * across[b];
                            let of_tangent = dot(along[a], along[b]) - of_normal;
                            local[a][b] += area
                                * jump[a / 3].1
                                * jump[b / 3].1
                                * (normal * of_normal + tangential * of_tangent);
                        }
                    }
                });
                Ok::<_, Infallible>(local)
            };
            let Ok(()) = matrix.add(&unknowns, stiffness);
        }
    }

    /// Nodes whose displacement matters for a joint.
    pub fn nodes(&self) -> impl Iterator<Item = usize> + '_ {
        let facets = self.all.values().flat_map(|joint| &joint.facets);
        facets.flat_map(|(_, nodes)| nodes).map(|&node| self.owners[node])
    }

    /// Conditions for motions that do not deform a joint: sums of the displacements of nodes along vectors that are zero. Without those of
    /// [`curved`](Self::curved) faces.
    pub fn for_each_condition(&self, mut each: impl FnMut(&[(usize, [f64; 3])])) {
        for Joint { facets, shapes, .. } in self.all.values() {
            for (facet, shape) in facets.iter().zip(shapes) {
                let directions = match shape {
                    None => &HeldNode::fixed_axes()[..],
                    Some(Shape::Flat(normal)) => std::slice::from_ref(normal),
                    Some(Shape::Curved { .. }) => continue,
                };
                self.at_points(facet, |JointPoint { jump, .. }| {
                    for direction in directions {
                        let along = |&(node, factor): &(usize, f64)| {
                            (self.owners[node], direction.map(|d| factor * d))
                        };
                        each(&jump.iter().map(along).collect::<Vec<_>>());
                    }
                });
            }
        }
    }

    /// Faces that hold a part only as well as their normals are known.
    pub fn curved(&self) -> impl Iterator<Item = CurvedFacet<'_>> {
        self.all.iter().flat_map(|(joint, Joint { facets, shapes, .. })| {
            facets.iter().zip(shapes).filter_map(move |((facet, _), shape)| match shape {
                Some(Shape::Curved { patch, kinks }) => {
                    Some(CurvedFacet { joint, facet, patch: *patch, kinks })
                }
                _ => None,
            })
        })
    }

    /// Force in N of every joint on its side 1, by the displacement of every node in m. Without those that have the same region on both sides, where side 1 is another one for each facet.
    pub fn forces(&self, displacement: &[[f64; 3]]) -> BTreeMap<String, [f64; 3]> {
        let of_joint = |Joint { stiffness: ElasticJoint { normal, tangential }, facets, .. }: &Joint| {
            let mut force = [0.0; 3];
            for facet in facets {
                self.at_points(facet, |JointPoint { jump, normal: n, area }| {
                    let mut opening = [0.0; 3];
                    for &(node, factor) in jump {
                        add(&mut opening, displacement[node].map(|u| factor * u));
                    }
                    let across = dot(opening, n);
                    add(
                        &mut force,
                        std::array::from_fn(|i| {
                            let along = opening[i] - across * n[i];
                            -area * (normal * across * n[i] + tangential * along)
                        }),
                    );
                });
            }
            force
        };
        let has_sides =
            |name: &str| self.mesh.surface(name).is_some_and(|s| self.mesh.area_vector(s).is_some());
        let joints = self.all.iter().filter(|(name, _)| has_sides(name));
        joints.map(|(name, joint)| (name.clone(), of_joint(joint))).collect()
    }

    fn at_points(&self, (facet, nodes): &(Facet, Vec<usize>), mut each: impl FnMut(JointPoint<'_>)) {
        let Ok(()) = integrate::over_facets(self.mesh, std::slice::from_ref(facet), |point, area| {
            let count = point.shape.len();
            let mut jump = [(0, 0.0); 12];
            for (i, slot) in jump[..2 * count].iter_mut().enumerate() {
                let shape = point.shape[i % count];
                *slot = (nodes[i], if i < count { shape } else { -shape });
            }
            let normal = area.map(|a| a / point.measure);
            each(JointPoint { jump: &jump[..2 * count], normal, area: point.measure });
            Ok::<_, Infallible>(())
        });
    }
}

/// For every node the first one that shares its displacement, as if the mesh had been split at the joints only.
///
/// Splitting gives every part its own copy of a node, and the copies keep the tag. Away from joints, all copies move together, also those of parts that
/// touch the split surface only at an edge. At a joint, only those do that face each other across another split surface.
fn owners(mesh: &Mesh, joints: &BTreeMap<String, Joint>, is_joint: impl Fn(&Facet) -> bool) -> Vec<usize> {
    let tags = mesh.node_tags();
    let on_joints = joints.values().flat_map(|joint| &joint.facets).flat_map(|(_, nodes)| nodes);
    let on_joints: BTreeSet<_> = on_joints.map(|&node| tags[node]).collect();
    let mut groups = Groups::new(tags.len());
    let mut first = HashMap::new();
    for (node, tag) in tags.iter().enumerate().filter(|(_, tag)| !on_joints.contains(tag)) {
        groups.join(*first.entry(tag).or_insert(node), node);
    }
    if !on_joints.is_empty() {
        let bonded = mesh.surfaces().iter().filter(|surface| mesh.is_split(surface));
        for facet in bonded.flat_map(Surface::facets).filter(|facet| !is_joint(facet)) {
            let opposite = mesh.opposite_nodes(*facet).unwrap_or_default();
            mesh.face_nodes(facet.face).zip(opposite).for_each(|(a, b)| groups.join(a, b));
        }
    }
    (0..tags.len()).map(|node| groups.find(node)).collect()
}

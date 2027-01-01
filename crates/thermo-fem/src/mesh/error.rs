use crate::element::GeometryError;

/// The mesh is not usable. Elements and nodes are named by their file tags.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MeshError {
    /// The mesh has no volume elements.
    #[error("mesh has no volume elements")]
    NoElements,
    /// Two arrays that describe the same items differ in length.
    #[error("{found} {what} given for {expected} items")]
    LengthMismatch {
        /// What the tags or indices describe.
        what: &'static str,
        /// Number of items described.
        expected: usize,
        /// Number of entries given.
        found: usize,
    },
    /// A tag occurs twice.
    #[error("{what} tag {tag} occurs twice")]
    DuplicateTag {
        /// "node" or "element".
        what: &'static str,
        /// The repeated tag.
        tag: u64,
    },
    /// A coordinate is infinite or not a number.
    #[error("node {node} has a coordinate that is not finite")]
    CoordinateNotFinite {
        /// Node tag.
        node: u64,
    },
    /// An index points outside the array it refers to.
    #[error("{context} refers to {what} index {index}, but there are only {count}")]
    IndexOutOfRange {
        /// The element or group holding the index.
        context: String,
        /// "node" or "element".
        what: &'static str,
        /// The invalid index.
        index: usize,
        /// Number of valid indices.
        count: usize,
    },
    /// No element uses the node, so its unknowns would have no equation.
    #[error("node {node} belongs to no element")]
    UnusedNode {
        /// Node tag.
        node: u64,
    },
    /// An element is flat, inverted or folded somewhere.
    #[error("element {element} in region `{region}`: {source}")]
    BadElement {
        /// Element tag.
        element: u64,
        /// Region name.
        region: String,
        /// The failing mapping.
        source: GeometryError,
    },
    /// Neighbouring elements do not share their nodes.
    #[error("element {element} does not match its neighbours at node {node}: {reason}")]
    NotConforming {
        /// Element tag.
        element: u64,
        /// Node tag.
        node: u64,
        /// What is wrong at the node.
        reason: &'static str,
    },
    /// Two elements lie on the same side of a common face.
    #[error("elements {} and {} overlap: they lie on the same side of a common face", .elements[0], .elements[1])]
    OverlappingElements {
        /// Tags of the two elements.
        elements: [u64; 2],
    },
    /// Two parts touch without being connected, which would act as an insulating crack.
    #[error(
        "nodes {} and {} are at the same place but not connected; merge the parts in the mesher, for \
         example with BooleanFragments in Gmsh", .nodes[0], .nodes[1]
    )]
    CoincidentNodes {
        /// Tags of the two nodes.
        nodes: [u64; 2],
    },
    /// A group has no name.
    #[error("a {kind} has an empty name")]
    EmptyName {
        /// Kind of group.
        kind: GroupKind,
    },
    /// Two groups of the same kind share a name.
    #[error("{kind} `{name}` is defined twice")]
    DuplicateName {
        /// Kind of group.
        kind: GroupKind,
        /// The repeated name.
        name: String,
    },
    /// A group has no members.
    #[error("{kind} `{name}` is empty")]
    EmptyGroup {
        /// Kind of group.
        kind: GroupKind,
        /// Name of the group.
        name: String,
    },
    /// A group lists the same member twice, which would count its load twice.
    #[error("{kind} `{name}` contains {member} more than once")]
    DuplicateMember {
        /// Kind of group.
        kind: GroupKind,
        /// Name of the group.
        name: String,
        /// The repeated member.
        member: String,
    },
    /// An element has no region and therefore no material.
    #[error("element {element} belongs to no region")]
    NoRegion {
        /// Element tag.
        element: u64,
    },
    /// An element has two regions and therefore two materials.
    #[error("element {element} belongs to both region `{first}` and region `{second}`")]
    TwoRegions {
        /// Element tag.
        element: u64,
        /// First region.
        first: String,
        /// Second region.
        second: String,
    },
    /// Parts with linear and with quadratic elements are joined.
    #[error("one part has linear and another one quadratic tetrahedra")]
    MixedParts,
    /// Surface triangles and volume elements differ in polynomial degree.
    #[error("surface `{surface}` has triangles of a different degree than the volume elements")]
    MixedDegree {
        /// Surface name.
        surface: String,
    },
    /// A surface triangle is not a face of any element.
    #[error("surface `{surface}`: the triangle with nodes {nodes:?} is not a face of any element")]
    FacetNotOnElement {
        /// Surface name.
        surface: String,
        /// Node tags of the triangle.
        nodes: Vec<u64>,
    },
    /// The mesh cannot be split at a surface that does not exist.
    #[error("the mesh has no surface `{0}` at which it could be split")]
    NoSuchSurface(String),
    /// The mesh cannot be split at the boundary of the body.
    #[error("surface `{0}` lies on the boundary of the body, so there is nothing to split")]
    SplitAtBoundary(String),
    /// Every node of the surface, or of a separate patch of it, lies at an edge inside the body, where nodes stay shared, so that
    /// its sides cannot separate.
    #[error(
        "surface `{0}` or a separate patch of it has no node away from its edge at which the mesh could be split; use smaller elements there"
    )]
    CannotOpen(String),
    /// The name of a tie is empty or belongs to another tie, a surface or a node set.
    #[error("the name `{0}` of a tie is empty or already used")]
    TieName(String),
    /// A tie refers to a surface that does not exist.
    #[error("tie `{tie}`: the mesh has no surface `{surface}`")]
    TieSurface {
        /// Name of the tie.
        tie: String,
        /// Name given.
        surface: String,
    },
    /// A face of a tied surface lies inside the body or belongs to two ties.
    #[error("tie `{tie}`: surface `{surface}` lies inside the body or has a face that is already tied")]
    TiedFace {
        /// Name of the tie.
        tie: String,
        /// Name of the surface.
        surface: String,
    },
    /// Both surfaces of a tie are the same.
    #[error("tie `{tie}`: surface `{surface}` cannot be tied to itself")]
    TiedToItself {
        /// Name of the tie.
        tie: String,
        /// Name of the surface.
        surface: String,
    },
    /// A face lies opposite several layers of the other surface, which would all be tied to it.
    #[error(
        "tie `{tie}`: a face of element {element} on surface `{surface}` lies opposite several faces that cover each other; \
         only the surface that touches it may belong to the tie"
    )]
    TiedTwice {
        /// Name of the tie.
        tie: String,
        /// Name of the surface.
        surface: String,
        /// Element tag.
        element: u64,
    },
    /// The dependent surface has so much larger elements that the equations would need too much memory.
    #[error(
        "tie `{tie}`: a single vertex of the dependent surface would connect {nodes} nodes with each other; exchange the surfaces"
    )]
    TieTooUneven {
        /// Name of the tie.
        tie: String,
        /// Number of nodes.
        nodes: usize,
    },
    /// The gap between tied surfaces cannot be closed without moving a node much farther than the gap is wide.
    #[error(
        "tie `{tie}`: closing the gap would move node {node} by far more than its width; use smaller elements there or exchange the surfaces"
    )]
    TieGap {
        /// Name of the tie.
        tie: String,
        /// Node tag.
        node: u64,
    },
    /// Parts of the surfaces are farther apart than usual for the smaller elements, but not for the larger ones.
    #[error(
        "tie `{tie}`: it is not clear whether distances from {:.1e} to {:.1e} m are gaps or belong to large elements that follow a curve; set `max_gap`, beyond which the surfaces are not tied",
        .gaps[0], .gaps[1]
    )]
    TieUnclear {
        /// Name of the tie.
        tie: String,
        /// Smallest distance in m of these parts, and the largest one of all. A larger `max_gap` ties them all.
        gaps: [f64; 2],
    },
    /// The largest gap of a tie is not a length.
    #[error("tie `{tie}`: `max_gap` must be positive and finite, not {gap}")]
    TieMaxGap {
        /// Name of the tie.
        tie: String,
        /// Value given in m.
        gap: f64,
    },
    /// Two surfaces that are tied share a node, so they are already connected there.
    #[error("tie `{tie}`: both surfaces contain node {node}; only parts with nodes of their own can be tied")]
    TieSharesNodes {
        /// Name of the tie.
        tie: String,
        /// Node tag.
        node: u64,
    },
    /// No faces of the two surfaces lie opposite each other.
    #[error(
        "tie `{tie}`: no part of surface `{}` lies opposite surface `{}` and close enough, which means within `max_gap` or a tenth of the size of the elements",
        .surfaces[0], .surfaces[1]
    )]
    TieDoesNotTouch {
        /// Name of the tie.
        tie: String,
        /// Names of the dependent and the independent surface.
        surfaces: [String; 2],
    },
    /// Some common part of the surfaces has too few vertices of the dependent one that are away from prescribed values, other ties and the edge of the part.
    #[error(
        "tie `{0}`: where the surfaces touch, every vertex near some part of the dependent one has a prescribed value, belongs to another tie, or is \
         not covered by the other surface; exchange the surfaces, or use smaller elements if only the covered area is too small"
    )]
    TieTooCoarse(String),
    /// A curved face cannot be projected onto its plane.
    #[error("tie `{tie}`: a face of element {element} is curved too much; use smaller elements there")]
    TieTooCurved {
        /// Name of the tie.
        tie: String,
        /// Element tag.
        element: u64,
    },
    /// Closing the gap at a tie would invert an element.
    #[error(
        "element {element} would fold when the gap at a tie is closed; use smaller elements at curved surfaces"
    )]
    TieFoldsElement {
        /// Element tag.
        element: u64,
    },
}

/// Kind of a named group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupKind {
    /// Elements sharing a material.
    Region,
    /// Triangles carrying boundary conditions.
    Surface,
    /// Individual nodes.
    NodeSet,
}

impl std::fmt::Display for GroupKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Region => "region",
            Self::Surface => "surface",
            Self::NodeSet => "node set",
        })
    }
}

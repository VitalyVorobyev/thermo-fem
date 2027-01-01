//! Stress at the nodes, from given stress inside the elements (book chapter "Thermo-elasticity", section "Stress recovery").
//!
//! Nothing is solved here. The expected values are the polynomials from which the stress at the points of the elements is taken, or follow from symmetry.

#![allow(clippy::print_stdout, reason = "measured errors, shown with --nocapture")]

use std::collections::{BTreeMap, BTreeSet};

use thermo_fem::element::quadrature::TET_4;
use thermo_fem::element::{ReferenceElement, TET4_FACES, TET10_FACES, Tet4, Tet10};
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::recover::{RecoveryError, RegionStress, nodal_stress, principal_stresses, von_mises};

type Vector = [f64; 3];
type Stress = [f64; 6];

/// Corners joined by the mid-edge nodes 4 to 9 (`docs/CONVENTIONS.md`).
const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];

/// Error of polynomials that the fit contains, relative to the largest stress. Rounding errors, 1e-16, grow in the solution of the least-squares problems and by extrapolation from the
/// points to the nodes, but by less than a factor of 1e4 in total.
const EXACT: f64 = 1e-12;

/// Reproducible number in [-1, 1) for every key (SplitMix64).
fn noise(key: usize) -> f64 {
    let mut z = (key as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) as f64 / 2.0_f64.powi(63) - 1.0
}

/// Polynomial of the given total degree with arbitrary coefficients, other ones for each component and each `seed`.
fn polynomial(seed: usize, degree: i32, x: Vector) -> Stress {
    std::array::from_fn(|component| {
        let mut key = 1000 * seed + 100 * component;
        let mut sum = 0.0;
        for i in 0..=degree {
            for j in 0..=degree - i {
                for k in 0..=degree - i - j {
                    sum += noise(key) * x[0].powi(i) * x[1].powi(j) * x[2].powi(k);
                    key += 1;
                }
            }
        }
        sum
    })
}

// Meshes.

/// Shape of the elements.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    /// Tet4.
    Linear,
    /// Tet10 with straight edges.
    Straight,
    /// Tet10 whose mid-edge nodes are moved like all other points.
    Curved,
}

/// Mesh of the given corners, where `place` gives the position of a point. Region r has the elements with `regions[e] = r`, and is called `r0`, `r1`, ...
fn tetrahedra(
    kind: Kind,
    corners: &[Vector],
    tets: &[[usize; 4]],
    regions: &[usize],
    place: impl Fn(Vector) -> Vector,
) -> MeshData {
    let mut nodes: Vec<_> = corners.iter().map(|&x| place(x)).collect();
    let elements = if kind == Kind::Linear {
        Elements::Tet4(tets.to_vec())
    } else {
        let mut middles = BTreeMap::new();
        let all = tets.iter().map(|tet| {
            let mut element = [0; 10];
            element[..4].copy_from_slice(tet);
            for (node, edge) in element[4..].iter_mut().zip(EDGES) {
                let [a, b] = edge.map(|c| tet[c]);
                *node = *middles.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    let middle = |p: Vector, q: Vector| std::array::from_fn(|d| 0.5 * (p[d] + q[d]));
                    nodes.push(match kind {
                        Kind::Curved => place(middle(corners[a], corners[b])),
                        _ => middle(nodes[a], nodes[b]),
                    });
                    nodes.len() - 1
                });
            }
            element
        });
        Elements::Tet10(all.collect())
    };
    let count = regions.iter().max().map_or(0, |last| last + 1);
    MeshData {
        node_tags: (1..=nodes.len() as u64).collect(),
        nodes,
        elements,
        element_tags: (0..tets.len() as u64).map(|e| 500 + 3 * e).collect(),
        regions: (0..count)
            .map(|r| (format!("r{r}"), (0..tets.len()).filter(|&e| regions[e] == r).collect()))
            .collect(),
        surfaces: Vec::new(),
        node_sets: Vec::new(),
    }
}

/// Lattice of cells of size 1 with six tetrahedra each. `region` gives the region of a cell, or `None` for a hole.
fn lattice(
    kind: Kind,
    cells: [usize; 3],
    region: impl Fn([usize; 3]) -> Option<usize>,
    place: impl Fn(Vector) -> Vector,
) -> MeshData {
    let mut index = BTreeMap::new();
    let (mut corners, mut tets, mut regions) = (Vec::new(), Vec::new(), Vec::new());
    for cell in (0..cells.iter().product())
        .map(|c: usize| [c % cells[0], c / cells[0] % cells[1], c / cells[0] / cells[1]])
    {
        let Some(r) = region(cell) else { continue };
        // One tetrahedron for each order of the steps along the axes from the first to the last corner of the cell.
        for (path, is_even) in [
            ([0, 1, 2], true),
            ([1, 2, 0], true),
            ([2, 0, 1], true),
            ([0, 2, 1], false),
            ([2, 1, 0], false),
            ([1, 0, 2], false),
        ] {
            let mut at = cell;
            let mut tet = [0; 4];
            for (c, node) in tet.iter_mut().enumerate() {
                if c > 0 {
                    at[path[c - 1]] += 1;
                }
                *node = *index.entry(at).or_insert_with(|| {
                    corners.push(at.map(|i| i as f64));
                    corners.len() - 1
                });
            }
            if !is_even {
                tet.swap(1, 2);
            }
            tets.push(tet);
            regions.push(r);
        }
    }
    tetrahedra(kind, &corners, &tets, &regions, place)
}

/// Irregular positions, up to 0.04 cells from the lattice along each axis.
fn distorted(x: Vector) -> Vector {
    let phase = 2.7 * x[0] + 4.1 * x[1] + 5.3 * x[2];
    std::array::from_fn(|d| x[d] + 0.04 * (phase * (1.0 + 0.3 * d as f64) + d as f64).sin())
}

/// Adds the surface `name` of all element faces whose corners `select` accepts.
fn add_faces(data: &mut MeshData, name: &str, select: impl Fn(Vector) -> bool) {
    let mut found = BTreeSet::new();
    let mut is_new = |face: &[usize]| {
        let corners: BTreeSet<_> = face[..3].iter().copied().collect();
        corners.iter().all(|&n| select(data.nodes[n])) && found.insert(corners)
    };
    let triangles = match &data.elements {
        Elements::Tet4(tets) => Triangles::Tri3(
            tets.iter().flat_map(|t| TET4_FACES.map(|f| f.map(|n| t[n]))).filter(|f| is_new(f)).collect(),
        ),
        Elements::Tet10(tets) => Triangles::Tri6(
            tets.iter().flat_map(|t| TET10_FACES.map(|f| f.map(|n| t[n]))).filter(|f| is_new(f)).collect(),
        ),
    };
    data.surfaces.push((name.into(), triangles));
}

// Comparison.

/// Values at the points where [`Elastostatics::stresses`](thermo_fem::elastic::Elastostatics::stresses) gives the stress: `field` takes the index of an element and a position.
fn sampled(mesh: &Mesh, field: impl Fn(usize, Vector) -> Stress) -> Vec<[Stress; 4]> {
    (0..mesh.elements().len())
        .map(|e| {
            let nodes = mesh.elements().nodes(e);
            let at = |shape: &[f64]| {
                field(
                    e,
                    std::array::from_fn(|d| {
                        shape.iter().zip(nodes).map(|(s, &n)| s * mesh.nodes()[n][d]).sum()
                    }),
                )
            };
            match mesh.elements() {
                Elements::Tet4(_) => [at(&Tet4::values([0.25; 3])); 4],
                Elements::Tet10(_) => std::array::from_fn(|p| at(&Tet10::values(TET_4.points[p].xi))),
            }
        })
        .collect()
}

/// Arbitrary values, those of one element equal if it is linear.
fn arbitrary(mesh: &Mesh) -> Vec<[Stress; 4]> {
    let points = if matches!(mesh.elements(), Elements::Tet4(_)) { 1 } else { 4 };
    (0..mesh.elements().len())
        .map(|e| {
            std::array::from_fn(|p| std::array::from_fn(|c| noise(7000 + 24 * e + 6 * (p % points) + c)))
        })
        .collect()
}

/// Recovers the stress and checks that each region has all of its nodes once, in ascending order.
#[track_caller]
fn recovered(mesh: &Mesh, stresses: &[[Stress; 4]], case: &str) -> Vec<RegionStress> {
    let all = nodal_stress(mesh, stresses).unwrap_or_else(|error| panic!("{case}: {error}"));
    assert_eq!(all.len(), mesh.regions().len(), "{case}: one result for each region");
    for (found, region) in all.iter().zip(mesh.regions()) {
        let nodes: BTreeSet<_> =
            region.elements().iter().flat_map(|&e| mesh.elements().nodes(e).iter().copied()).collect();
        assert_eq!(found.nodes, nodes.into_iter().collect::<Vec<_>>(), "{case}: nodes of {}", region.name());
        assert_eq!(found.values.len(), found.nodes.len(), "{case}: values of {}", region.name());
        assert!(found.values.iter().flatten().all(|v| v.is_finite()), "{case}: {}", region.name());
    }
    all
}

/// Checks that the stress `field(part, x)` is found at all nodes up to `tolerance` times its largest value, if the element e has that of the part `parts(e)`. Elements of one
/// region that share nodes must belong to the same part.
#[track_caller]
fn assert_exact(
    mesh: &Mesh,
    parts: impl Fn(usize) -> usize,
    field: impl Fn(usize, Vector) -> Stress,
    tolerance: f64,
    case: &str,
) {
    let found = recovered(mesh, &sampled(mesh, |e, x| field(parts(e), x)), case);
    let (mut worst, mut scale) = ((0.0, 0), 0.0_f64);
    for (found, region) in found.iter().zip(mesh.regions()) {
        for &e in region.elements() {
            for &node in mesh.elements().nodes(e) {
                let stress = found.at(node).expect("a node of the region");
                for (a, b) in stress.into_iter().zip(field(parts(e), mesh.nodes()[node])) {
                    worst = if (a - b).abs() > worst.0 { ((a - b).abs(), node) } else { worst };
                    scale = scale.max(b.abs());
                }
            }
        }
    }
    println!("{case}: error {:.1e}", worst.0 / scale);
    assert!(
        worst.0 <= tolerance * scale,
        "{case}: error {:e} of {scale:e} at {:?}",
        worst.0,
        mesh.nodes()[worst.1]
    );
}

/// Largest error at the nodes if all elements have the stress `field(x)`, in the unit of this stress.
#[track_caller]
fn largest_error(mesh: &Mesh, field: impl Fn(Vector) -> Stress, case: &str) -> f64 {
    let mut worst = 0.0_f64;
    for region in recovered(mesh, &sampled(mesh, |_, x| field(x)), case) {
        for (&node, value) in region.nodes.iter().zip(&region.values) {
            worst =
                value.iter().zip(field(mesh.nodes()[node])).map(|(a, b)| (a - b).abs()).fold(worst, f64::max);
        }
    }
    worst
}

/// Largest difference of the values at the nodes, where the node n of the first mesh is `node(n)` in the second one.
#[track_caller]
fn difference(a: &[RegionStress], b: &[RegionStress], node: impl Fn(usize) -> usize) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut largest = 0.0_f64;
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.nodes.len(), b.nodes.len());
        for (&n, value) in a.nodes.iter().zip(&a.values) {
            let other = b.at(node(n)).expect("the same region");
            largest = value.iter().zip(other).map(|(a, b)| (a - b).abs()).fold(largest, f64::max);
        }
    }
    largest
}

// Polynomials of the fit.

/// Quadratic stress at every node, also at corners of the body that belong to one or two elements. These need elements further away, because two elements have only eight of the ten
/// points that determine a quadratic polynomial. In the regular lattice, all elements around some corners lie in a single cell, whose points are not enough either, see
/// [`regular_cells_do_not_determine_the_polynomial`]. On curved elements, the points do not lie where the corners alone would put them.
#[test]
fn quadratic_stress_is_exact_in_quadratic_elements() {
    for kind in [Kind::Straight, Kind::Curved] {
        for cells in [[2, 1, 1], [3, 1, 2], [3, 3, 3], [1, 1, 7]] {
            for (name, place) in [("regular", (|x| x) as fn(Vector) -> Vector), ("distorted", distorted)] {
                let mesh = Mesh::new(lattice(kind, cells, |_| Some(0), place)).expect("valid mesh");
                let case = format!("{kind:?}, {cells:?}, {name}");
                assert_exact(&mesh, |_| 0, |_, x| polynomial(1, 2, x), EXACT, &case);
            }
        }
    }
}

/// Linear stress at every node, from the values at the centroids.
#[test]
fn linear_stress_is_exact_in_linear_elements() {
    for cells in [[2, 1, 1], [3, 1, 2], [3, 3, 3], [1, 1, 7]] {
        for (name, place) in [("regular", (|x| x) as fn(Vector) -> Vector), ("distorted", distorted)] {
            let mesh = Mesh::new(lattice(Kind::Linear, cells, |_| Some(0), place)).expect("valid mesh");
            assert_exact(&mesh, |_| 0, |_, x| polynomial(2, 1, x), EXACT, &format!("{cells:?}, {name}"));
        }
    }
}

/// Corners and elements of the upper half of an octahedron, whose centre O is the node 0. With `cap`, four further elements stand on its faces.
fn half_octahedron(cap: bool) -> (Vec<Vector>, Vec<[usize; 4]>) {
    let mut corners =
        vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut tets: Vec<_> = (0..4).map(|i| [0, 1 + i, 1 + (i + 1) % 4, 5]).collect();
    if cap {
        for (i, height) in [1.0, 1.2, 0.9, 1.3].into_iter().enumerate() {
            let sign = |v: usize| if v == 0 || v == 3 { 1.0 } else { -1.0 };
            corners.push([sign(i) * height, sign((i + 3) % 4) * height, height]);
            tets.push([1 + i, 1 + (i + 1) % 4, 5, 6 + i]);
        }
    }
    (corners, tets)
}

/// Enough points do not always determine the polynomial. The four elements around the centre O of a flat side have
///
/// - 16 points at only two heights z₁ and z₂, where `(z - z₁)(z - z₂)` vanishes, so that they do not determine a quadratic polynomial;
/// - their centroids at the same height, so that these do not determine a linear one.
///
/// O needs the next elements, although it has more points than the polynomial has coefficients.
#[test]
fn points_on_a_common_surface_need_more_elements() {
    let (corners, tets) = half_octahedron(true);
    for (kind, degree) in [(Kind::Straight, 2), (Kind::Linear, 1)] {
        let mesh = Mesh::new(tetrahedra(kind, &corners, &tets, &[0; 8], |x| x)).expect("valid mesh");
        assert_exact(&mesh, |_| 0, |_, x| polynomial(3, degree, x), EXACT, &format!("{kind:?}"));
    }
}

/// A single cell of the lattice whose corners are moved by the given fraction of its size. Strictly, the points then determine the polynomial, unlike those of
/// [the regular cell](regular_cells_do_not_determine_the_polynomial). But its coefficients, and with them the values at the nodes, would be up to the inverse of this fraction larger than the stress.
/// Arbitrary values between -1 and 1 must give values of their own size. A linear polynomial from one element reaches 2.9 at its corners, and extrapolation by a quadratic one some tens.
#[test]
fn almost_undetermined_polynomials_are_not_used() {
    for kind in [Kind::Straight, Kind::Linear] {
        for shift in [0.0, 1e-12, 1e-9, 1e-6, 1e-4, 0.02, 0.05, 0.1, 0.15] {
            let data = lattice(
                kind,
                [1; 3],
                |_| Some(0),
                |x| {
                    let corner = (x[0] + 2.0 * x[1] + 4.0 * x[2]) as usize;
                    std::array::from_fn(|d| x[d] + shift * noise(3 * corner + d))
                },
            );
            let mesh = Mesh::new(data).expect("valid mesh");
            let found = recovered(&mesh, &arbitrary(&mesh), &format!("{kind:?}, {shift:e}"));
            let largest = found[0].values.iter().flatten().fold(0.0_f64, |a, v| a.max(v.abs()));
            println!("{kind:?}, moved by {shift:e}: largest value {largest:.3}");
            assert!(largest <= 20.0, "{kind:?}, moved by {shift:e}: value {largest:e} from stresses below 1");
        }
    }
}

/// Sixteen linear elements stand on a surface around its node 0 and have a common tip, so that their centroids lie in a plane at a quarter of its height. The elements outside, which do not touch
/// the node, are needed to find the change of the stress across this plane.
#[test]
fn a_patch_that_does_not_determine_the_polynomial_is_extended() {
    const COUNT: usize = 16;
    let ring = |r: f64, z: f64| {
        (0..COUNT).map(move |i| {
            let angle = std::f64::consts::TAU * i as f64 / COUNT as f64;
            [r * angle.cos(), r * angle.sin(), z]
        })
    };
    let corners: Vec<Vector> =
        [[0.0; 3], [0.0, 0.0, 1.0]].into_iter().chain(ring(1.0, 0.0)).chain(ring(2.0, 1.0)).collect();
    let (inner, outer) = (|i: usize| 2 + i % COUNT, |i: usize| 2 + COUNT + i % COUNT);
    let mut tets: Vec<[usize; 4]> = (0..COUNT).map(|i| [0, inner(i), inner(i + 1), 1]).collect();
    tets.extend((0..COUNT).map(|i| [inner(i), outer(i), inner(i + 1), 1]));
    let mesh =
        Mesh::new(tetrahedra(Kind::Linear, &corners, &tets, &[0; 2 * COUNT], |x| x)).expect("valid mesh");
    assert_exact(&mesh, |_| 0, |_, x| polynomial(8, 1, x), EXACT, "common tip");
}

/// Pyramids of four linear elements stand next to each other on a surface, so that all centroids lie in a plane at a quarter of their height. Only one element at the corner of this field is different.
/// The stress far from it must be the mean of the neighbourhood, not a value extrapolated from that element.
#[test]
fn distant_elements_do_not_determine_the_polynomial() {
    const CELLS: usize = 24;
    let corner = |i: usize, j: usize| i + (CELLS + 1) * j;
    let mut corners: Vec<Vector> =
        (0..(CELLS + 1).pow(2)).map(|n| [(n % (CELLS + 1)) as f64, (n / (CELLS + 1)) as f64, 0.0]).collect();
    let mut tets = Vec::new();
    for (i, j) in (0..CELLS * CELLS).map(|c| (c % CELLS, c / CELLS)) {
        let (centre, tip) = (corners.len(), corners.len() + 1);
        corners.extend([0.0, 1.0].map(|z| [i as f64 + 0.5, j as f64 + 0.5, z]));
        let around = [corner(i, j), corner(i + 1, j), corner(i + 1, j + 1), corner(i, j + 1)];
        tets.extend((0..4).map(|k| [centre, around[k], around[(k + 1) % 4], tip]));
    }
    // On the outer side of the first pyramid.
    corners.push([0.5, -1.0, 1.0]);
    tets.push([corner(1, 0), corner(0, 0), corners.len() - 1, (CELLS + 1).pow(2) + 1]);
    let regions = vec![0; tets.len()];
    let mesh = Mesh::new(tetrahedra(Kind::Linear, &corners, &tets, &regions, |x| x)).expect("valid mesh");
    let found = &recovered(&mesh, &sampled(&mesh, |_, x| [x[2], x[0], x[1], 0.0, 0.0, 0.0]), "pyramids")[0];
    let mut count = 0;
    for (&node, value) in found.nodes.iter().zip(&found.values) {
        let x = mesh.nodes()[node];
        // Patches of at most 200 elements, about four layers, do not reach the first pyramid.
        if x[0].max(x[1]) > 16.0 {
            count += 1;
            assert!((value[0] - 0.25).abs() < EXACT, "{} instead of 0.25 at {x:?}", value[0]);
            // Sixteen elements are found within two layers of cells, whose centroids are less than three cells away.
            assert!((0..2).all(|d| (value[1 + d] - x[d]).abs() < 3.0), "{value:?} at {x:?}");
        }
    }
    assert!(count > 500, "{count} nodes");
}

/// Cylindrical layers such as a bond around a lens: 50 mm wide, with 24 cells around the axis, two along it, one through the thickness. Their points lie almost on a surface, where a quadratic
/// function of two coordinates nearly gives the third. Still, a polynomial through them is as well determined as in a flat layer.
#[test]
fn thin_curved_layers_keep_the_quadratic_polynomial() {
    for thickness in [2.5e-3, 5e-4, 1e-4, 5e-5] {
        let place = |x: Vector| {
            let (r, angle) = (0.025 + thickness * x[2], std::f64::consts::TAU / 24.0 * x[0]);
            [r * angle.cos(), r * angle.sin(), 2e-3 * x[1]]
        };
        // Three quarters of a turn, so that its ends do not need common nodes.
        let mesh = Mesh::new(lattice(Kind::Curved, [18, 2, 1], |_| Some(0), place)).expect("valid mesh");
        let case = format!("{thickness} m");
        assert_exact(&mesh, |_| 0, |_, x| polynomial(7, 2, x.map(|c| c / 0.025)), 1e-10, &case);
        // Uniform tension along the circumference, in global components not a polynomial. Over 2.5 cells on each side, the cubic part of cos 2θ is at most
        // (2 · 2.5 · 15°)³/6 = 0.37 at the far end, where elements have a fifth of the weight, and its error at the node a small part of that.
        let tension = |x: Vector| {
            let r = x[0].hypot(x[1]);
            let t = [-x[1] / r, x[0] / r];
            [t[0] * t[0], t[1] * t[1], 0.0, 0.0, 0.0, t[0] * t[1]]
        };
        let error = largest_error(&mesh, tension, &case);
        println!("{case}: error {error:.1e} of the tension");
        assert!(error < 0.05, "{case}: error {error:e} of the tension");
    }
}

// Regions too small for the polynomial.

/// The points of a single quadratic element determine a linear polynomial, and two elements (eight points) no quadratic one. Nor do the four elements of half an octahedron, see
/// [`points_on_a_common_surface_need_more_elements`]. Neighbours that belong to other regions do not help.
#[test]
fn small_regions_of_quadratic_elements_reproduce_linear_stress() {
    let (corners, tets) = half_octahedron(false);
    for (count, kind) in [1, 2, 4].into_iter().flat_map(|n| [(n, Kind::Straight), (n, Kind::Curved)]) {
        let regions: Vec<_> = (0..tets.len()).map(|e| usize::from(e >= count)).collect();
        let place = |x: Vector| if count == 4 && kind == Kind::Straight { x } else { distorted(x) };
        let mesh = Mesh::new(tetrahedra(kind, &corners, &tets, &regions, place)).expect("valid mesh");
        if count == 4 && kind == Kind::Curved {
            // Distorted, these points may determine the quadratic polynomial, which contains the linear one.
            assert_exact(&mesh, |_| 0, |_, x| polynomial(4, 1, x), 1e-10, "four curved elements");
            continue;
        }
        let case = format!("{count} elements, {kind:?}");
        assert_exact(&mesh, |e| regions[e], |r, x| polynomial(4 + r, 1, x), EXACT, &case);
    }
}

/// One linear element gives its constant. The centroids of two elements lie on a line and those of half an octahedron in a plane, so that both get the mean.
/// All elements have the same volume, so that it does not matter whether the mean is weighted.
#[test]
fn small_regions_of_linear_elements_get_the_mean() {
    let (corners, tets) = half_octahedron(false);
    for count in [1, 2, 4] {
        let regions: Vec<_> = (0..tets.len()).map(|e| usize::from(e >= count)).collect();
        let mesh = Mesh::new(tetrahedra(Kind::Linear, &corners, &tets, &regions, |x| x)).expect("valid mesh");
        let stresses = arbitrary(&mesh);
        let found = recovered(&mesh, &stresses, &format!("{count} elements"));
        for (found, region) in found.iter().zip(mesh.regions()) {
            let elements = region.elements();
            let mean: Stress = std::array::from_fn(|c| {
                elements.iter().map(|&e| stresses[e][0][c]).sum::<f64>() / elements.len() as f64
            });
            for (node, value) in found.nodes.iter().zip(&found.values) {
                let error = value.iter().zip(mean).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                assert!(error <= EXACT, "{count} elements, node {node}: {value:?} instead of {mean:?}");
            }
        }
    }
}

/// The six elements of a single regular cell have 24 points, but these do not determine a quadratic polynomial, nor the six centroids a linear one. With the shares a and `b = 1 - 3 a` of the
/// corners at the points, their coordinates are all permutations of
///
/// ```text
/// (3a, 2a, a),   (b+2a, 2a, a),   (b+2a, b+a, a),   (b+2a, b+a, b) .
/// ```
///
/// From one to the next, the sum s of the coordinates grows by `b - a`, and the sum of their squares by `(b - a)` times `b+5a`, `b+3a` and `b+a`. These steps change evenly, so
/// that `x² + y² + z²` is a quadratic function of s at all points, and a quadratic polynomial that is not zero vanishes there. The centroids are the permutations of (1/4, 1/2, 3/4) in the
/// plane `s = 3/2`.
#[test]
fn regular_cells_do_not_determine_the_polynomial() {
    let mesh = Mesh::new(lattice(Kind::Straight, [1; 3], |_| Some(0), |x| x)).expect("valid mesh");
    assert_exact(&mesh, |_| 0, |_, x| polynomial(5, 1, x), EXACT, "a quadratic cell");
    let mesh = Mesh::new(lattice(Kind::Linear, [1; 3], |_| Some(0), |x| x)).expect("valid mesh");
    let stresses = arbitrary(&mesh);
    let found = recovered(&mesh, &stresses, "a linear cell");
    for value in &found[0].values {
        for (c, v) in value.iter().enumerate() {
            let mean = stresses.iter().map(|s| s[0][c]).sum::<f64>() / 6.0;
            assert!((v - mean).abs() <= EXACT, "component {c}: {v} instead of {mean}");
        }
    }
}

// Regions and joints.

/// Each region has its own polynomial, so that the stress jumps between them, and every node of an interface has both values. In the checkerboard, the columns of each region touch each other only
/// along edges. They belong to the same region and have common corners, so that all of them may be used.
#[test]
fn regions_do_not_influence_each_other() {
    let layers = |cell: [usize; 3]| Some(cell[0].min(2));
    let board = |cell: [usize; 3]| Some((cell[0] + cell[1]) % 2);
    for (kind, degree) in [(Kind::Straight, 2), (Kind::Curved, 2), (Kind::Linear, 1)] {
        for (name, mesh) in [
            ("layers", lattice(kind, [4, 2, 2], layers, distorted)),
            ("checkerboard", lattice(kind, [3, 3, 2], board, distorted)),
        ] {
            let mesh = Mesh::new(mesh).expect("valid mesh");
            let region = mesh.element_regions();
            let shared: usize = mesh.regions().iter().map(|r| r.elements().len()).sum();
            assert_eq!(shared, mesh.elements().len());
            assert_exact(
                &mesh,
                |e| region[e],
                |r, x| polynomial(10 + r, degree, x),
                EXACT,
                &format!("{name}, {kind:?}"),
            );
        }
    }
}

/// Two regular cells that have only an edge in common. One cell does not determine a quadratic polynomial, nor its centroids a linear one, see
/// [`regular_cells_do_not_determine_the_polynomial`]. So also the nodes far from the edge need elements of the other cell, which no common face leads to.
#[test]
fn elements_that_touch_only_at_an_edge_belong_together() {
    for (kind, degree) in [(Kind::Straight, 2), (Kind::Linear, 1)] {
        let data = lattice(kind, [2, 2, 1], |cell| (cell[0] == cell[1]).then_some(0), |x| x);
        let mesh = Mesh::new(data).expect("valid mesh");
        assert_exact(&mesh, |_| 0, |_, x| polynomial(15, degree, x), EXACT, &format!("{kind:?}"));
    }
}

/// Regions are listed in the order of the mesh, which need not be that of their elements or names.
#[test]
fn results_follow_the_order_of_the_regions() {
    let mut data = lattice(Kind::Straight, [3, 1, 1], |cell| Some(cell[0]), |x| x);
    data.regions.rotate_left(1);
    let mesh = Mesh::new(data).expect("valid mesh");
    assert_eq!(mesh.regions()[0].name(), "r1");
    let region = mesh.element_regions();
    let constant = |r: usize, _| [r as f64 + 1.0; 6];
    assert_exact(&mesh, |e| region[e], constant, EXACT, "rotated regions");
    let found = recovered(&mesh, &sampled(&mesh, |e, x| constant(region[e], x)), "rotated regions");
    // The last node belongs to the last cell.
    let corner = mesh.nodes().iter().position(|&x| x == [3.0, 1.0, 1.0]).expect("corner");
    assert_eq!(found.iter().map(|r| r.at(corner).is_some()).collect::<Vec<_>>(), [false, true, false]);
    assert_eq!(found[1].at(mesh.nodes().len()), None);
}

/// Parts of one region without common nodes do not influence each other either: here two blocks with a gap, and a block with one element at a distance, which can then only be linear.
#[test]
fn separate_parts_of_a_region_are_independent() {
    for (kind, degree) in [(Kind::Straight, 2), (Kind::Linear, 1)] {
        let gap = |cell: [usize; 3]| (cell[0] != 2).then_some(0);
        let mesh = Mesh::new(lattice(kind, [5, 2, 2], gap, |x| x)).expect("valid mesh");
        let side = |e: usize| usize::from(mesh.nodes()[mesh.elements().nodes(e)[0]][0] > 2.5);
        assert_exact(
            &mesh,
            side,
            |part, x| polynomial(20 + part, degree, x),
            EXACT,
            &format!("gap, {kind:?}"),
        );
    }
    let mut data = lattice(Kind::Straight, [2, 2, 2], |_| Some(0), |x| x);
    let first = data.nodes.len();
    let element = [[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0], [5.0, 0.0, 1.0]];
    data.nodes.extend(element);
    data.nodes.extend(EDGES.map(|[a, b]| std::array::from_fn(|d| 0.5 * (element[a][d] + element[b][d]))));
    let Elements::Tet10(tets) = &mut data.elements else { unreachable!("quadratic elements") };
    tets.push(std::array::from_fn(|n| first + n));
    let last = tets.len() - 1;
    data.node_tags = (1..=data.nodes.len() as u64).collect();
    data.element_tags.push(9999);
    data.regions[0].1.push(last);
    let mesh = Mesh::new(data).expect("valid mesh");
    let field = |part: usize, x| polynomial(30 + part, 2 - part as i32, x);
    assert_exact(&mesh, |e| usize::from(e == last), field, EXACT, "one element apart");
}

/// Where a mesh is split at a joint, both sides have nodes of their own. They are then separate also within one region. Between two regions, nothing changes.
#[test]
fn a_joint_separates_its_sides() {
    for (kind, degree) in [(Kind::Straight, 2), (Kind::Linear, 1)] {
        for (name, regions) in [("one region", [0, 0]), ("two regions", [0, 1])] {
            let region = |cell: [usize; 3]| Some(regions[usize::from(cell[0] >= 2)]);
            let mut data = lattice(kind, [4, 2, 2], region, |x| x);
            add_faces(&mut data, "joint", |x| x[0] == 2.0);
            let whole = Mesh::new(data).expect("valid mesh");
            let split = whole.split(&["joint"]).expect("internal surface");
            assert!(split.nodes().len() > whole.nodes().len());
            let side = |e: usize| {
                let corners = &split.elements().nodes(e)[..4];
                usize::from(corners.iter().map(|&n| split.nodes()[n][0]).sum::<f64>() > 8.0)
            };
            let case = format!("{name}, {kind:?}");
            assert_exact(&split, side, |part, x| polynomial(40 + part, degree, x), EXACT, &case);
            if regions == [0, 1] {
                let values = arbitrary(&whole);
                let (found, expected) =
                    (recovered(&split, &values, &case), recovered(&whole, &values, &case));
                // Copies keep the tag of their node, and tags count from one.
                let error = difference(&found, &expected, |n| split.node_tags()[n] as usize - 1);
                assert!(error <= EXACT, "{case}: {error:e}");
            }
        }
    }
}

// Which fits a node uses.

/// A cubic stress is not in the fit, but exact at nodes whose surroundings are point-symmetric. In the regular lattice, elements lie around every inner corner p like their own mirror images
/// `x → 2 p - x`. With `s = x - p`, the cubic part is odd, so its best approximation is odd as well: linear. Therefore
///
/// - at the corner itself, the error is zero;
/// - at the middle of an edge, the fit of one end is wrong by an odd function at `s = e/2`, and that of the other by the same function at `-e/2`. Only their mean is exact.
///
/// This holds for any number of whole layers of elements within the body, and for cells of any parallel shape.
#[test]
fn errors_at_both_ends_of_an_edge_cancel() {
    const CELLS: usize = 6;
    let slanted = |x: Vector| [x[0] + 0.3 * x[1], 0.8 * x[1] - 0.2 * x[2], 1.1 * x[2] + 0.1 * x[0]];
    let data = lattice(Kind::Straight, [CELLS; 3], |_| Some(0), |x| x);
    let grid = data.nodes.clone();
    let mesh = Mesh::new(MeshData { nodes: grid.iter().map(|&x| slanted(x)).collect(), ..data })
        .expect("valid mesh");
    let scaled = |x: Vector| x.map(|v| v / CELLS as f64);
    let found = recovered(&mesh, &sampled(&mesh, |_, x| polynomial(50, 3, scaled(x))), "cubic");
    let (mut corners, mut middles) = (0, 0);
    for (n, x) in grid.iter().enumerate() {
        // Two cells from the boundary, also for both ends of the edge.
        if x.iter().any(|&v| v < 2.0 || v > CELLS as f64 - 2.0) {
            continue;
        }
        *if x.iter().all(|v| v.fract() == 0.0) { &mut corners } else { &mut middles } += 1;
        let (value, exact) = (found[0].at(n).expect("a node"), polynomial(50, 3, scaled(mesh.nodes()[n])));
        for (a, b) in value.into_iter().zip(exact) {
            assert!((a - b).abs() <= EXACT, "{a} instead of {b} at {x:?}");
        }
    }
    // 5³ points with half steps, of which 3³ are corners.
    assert_eq!((corners, middles), (27, 98));
}

/// Only elements in the surroundings count. In a bar of 20 cells, every layer of neighbours reaches one cell further, and five layers are more than the fit of any node needs.
#[test]
fn distant_elements_have_no_influence() {
    for kind in [Kind::Straight, Kind::Linear] {
        let mesh = Mesh::new(lattice(kind, [20, 1, 1], |_| Some(0), distorted)).expect("valid mesh");
        let before = arbitrary(&mesh);
        let mut after = before.clone();
        // Cells follow each other along the bar.
        after[6 * 12..].iter_mut().flatten().flatten().for_each(|v| *v += 1e3);
        let [before, after] = [before, after].map(|values| recovered(&mesh, &values, "bar"));
        let largest_change = |select: fn(f64) -> bool| {
            let nodes = (0..mesh.nodes().len()).filter(|&n| select(mesh.nodes()[n][0]));
            nodes.fold(0.0_f64, |largest, n| {
                let [a, b] = [&before, &after].map(|found| found[0].at(n).expect("a node"));
                a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(largest, f64::max)
            })
        };
        let (far, near) = (largest_change(|x| x < 7.0), largest_change(|x| x >= 7.0));
        assert!(far <= EXACT, "{kind:?}: change {far:e} five cells away");
        assert!(near > 900.0, "{kind:?}: change {near:e}");
    }
}

// Independence from coordinates and numbering.

/// A polynomial of full degree remains one under any affine map, so that neither units nor position, stretching or direction change the values of the fit, for any stress. The layers are 1000 times
/// wider than thick. The mesh is up to ten widths, 3e4 thicknesses, from the origin: coordinates are rounded to 3e-12 of the thickness, and the fit enlarges this.
///
/// The lattice is regular, so that the points around a corner determine the polynomial either not at all or well. Rounding then does not decide how many elements a node needs, unless the
/// limit for this coincides with a case of the lattice.
#[test]
fn coordinates_do_not_matter() {
    // A rotation with rational entries, without any axis in a coordinate plane.
    let turned = |x: Vector| {
        [[1.0, -4.0, -8.0], [-4.0, 7.0, -4.0], [8.0, 4.0, -1.0]]
            .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum::<f64>() / 9.0)
    };
    let stretched = |x: Vector| [x[0], x[1], 1e-3 * x[2]];
    type Map<'a> = &'a dyn Fn(Vector) -> Vector;
    let maps: [(&str, Map<'_>, f64); 8] = [
        ("micrometres", &|x| x.map(|v| 1e-6 * v), 10.0 * EXACT),
        ("kilometres", &|x| x.map(|v| 1e3 * v), 10.0 * EXACT),
        ("far away", &|x| [x[0] + 3e3, x[1] - 2e3, x[2] + 1e3], 1e-8),
        ("turned", &|x| turned(x), 10.0 * EXACT),
        ("thin", &|x| stretched(x), 10.0 * EXACT),
        ("tilted thin", &|x| turned(stretched(x)), 1e-8),
        ("tilted thin far micrometres", &|x| turned(stretched(x)).map(|v| 1e-6 * (v + 30.0)), 1e-8),
        ("needles", &|x| turned([1e-3 * x[0], 1e-3 * x[1], x[2]]), 1e-8),
    ];
    for (kind, degree) in [(Kind::Straight, 2), (Kind::Linear, 1)] {
        for cells in [[3, 3, 1], [3, 2, 2]] {
            let data = lattice(kind, cells, |cell| Some(usize::from(cell[0] == 2)), |x| x);
            let original = Mesh::new(data.clone()).expect("valid mesh");
            let region = original.element_regions();
            let values = arbitrary(&original);
            let expected = recovered(&original, &values, "original");
            let smooth = sampled(&original, |e, x| polynomial(60 + region[e], degree, x));
            for (name, map, tolerance) in maps {
                let nodes = data.nodes.iter().map(|&x| map(x)).collect();
                let mesh = Mesh::new(MeshData { nodes, ..data.clone() }).expect("valid mesh");
                let case = format!("{kind:?}, {cells:?}, {name}");
                let error = difference(&recovered(&mesh, &values, &case), &expected, |n| n);
                let mut smooth_error = 0.0_f64;
                for (r, found) in recovered(&mesh, &smooth, &case).iter().enumerate() {
                    for (&n, value) in found.nodes.iter().zip(&found.values) {
                        let exact = polynomial(60 + r, degree, original.nodes()[n]);
                        smooth_error =
                            value.iter().zip(exact).map(|(a, b)| (a - b).abs()).fold(smooth_error, f64::max);
                    }
                }
                println!("{case}: {error:.1e} for arbitrary stress, {smooth_error:.1e} for a polynomial");
                // Largest values are about 5 for the arbitrary stress and 20 for the polynomials.
                assert!(error <= tolerance, "{case}: change {error:e}");
                assert!(smooth_error <= tolerance, "{case}: error {smooth_error:e}");
            }
        }
    }
}

/// Another order of the elements, of the nodes, and of the corners within each element gives the same values, for any stress.
#[test]
fn numbering_does_not_matter() {
    for kind in [Kind::Straight, Kind::Linear] {
        let data = lattice(kind, [3, 2, 2], |cell| Some(usize::from(cell[0] == 2)), |x| x);
        let original = Mesh::new(data.clone()).expect("valid mesh");
        let values = arbitrary(&original);
        let expected = recovered(&original, &values, "original");

        let shuffled = |count: usize, seed: usize| {
            let mut order: Vec<_> = (0..count).collect();
            order.sort_by(|&a, &b| noise(seed + a).total_cmp(&noise(seed + b)));
            order
        };
        // New to old, and for nodes also old to new.
        let (elements, nodes) = (shuffled(original.elements().len(), 100), shuffled(data.nodes.len(), 9000));
        let mut renamed = vec![0; nodes.len()];
        nodes.iter().enumerate().for_each(|(new, &old)| renamed[old] = new);
        // Even permutations of the corners. Mid-edge nodes follow their edges, and the points lie next to the corner with the largest share.
        const TURNS: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 2, 0, 3], [3, 2, 1, 0], [1, 0, 3, 2]];
        let edge =
            |a: usize, b: usize| EDGES.iter().position(|e| *e == [a.min(b), a.max(b)]).expect("an edge");
        let next_to: [usize; 4] = std::array::from_fn(|corner| {
            let share = |p: usize| Tet4::values(TET_4.points[p].xi)[corner];
            (0..4).max_by(|&p, &q| share(p).total_cmp(&share(q))).expect("four points")
        });
        let turn = |new: usize| TURNS[new % 4];
        let moved_values: Vec<[Stress; 4]> = elements
            .iter()
            .enumerate()
            .map(|(new, &old)| {
                let mut moved = values[old];
                (0..4).for_each(|corner| moved[next_to[corner]] = values[old][next_to[turn(new)[corner]]]);
                moved
            })
            .collect();
        let corners = |new: usize, tet: &[usize]| turn(new).map(|c| renamed[tet[c]]);
        let moved_elements = match &data.elements {
            Elements::Tet4(all) => Elements::Tet4(
                elements.iter().enumerate().map(|(new, &old)| corners(new, &all[old])).collect(),
            ),
            Elements::Tet10(all) => Elements::Tet10(
                elements
                    .iter()
                    .enumerate()
                    .map(|(new, &old)| {
                        let mut element = [0; 10];
                        element[..4].copy_from_slice(&corners(new, &all[old]));
                        for (node, [a, b]) in element[4..].iter_mut().zip(EDGES) {
                            *node = renamed[all[old][4 + edge(turn(new)[a], turn(new)[b])]];
                        }
                        element
                    })
                    .collect(),
            ),
        };
        let region_of = original.element_regions();
        let moved = MeshData {
            nodes: nodes.iter().map(|&old| data.nodes[old]).collect(),
            elements: moved_elements,
            regions: (0..2)
                .map(|r| {
                    (
                        format!("r{r}"),
                        (0..elements.len()).rev().filter(|&new| region_of[elements[new]] == r).collect(),
                    )
                })
                .collect(),
            ..data
        };
        let moved = Mesh::new(moved).expect("the same mesh");
        let found = recovered(&moved, &moved_values, "renumbered");
        let error = difference(&expected, &found, |n| renamed[n]);
        println!("{kind:?}: {error:.1e}");
        assert!(error <= 10.0 * EXACT, "{kind:?}: change {error:e}");
    }
}

// Errors.

#[test]
fn invalid_stress_is_reported() {
    for kind in [Kind::Straight, Kind::Linear] {
        let mesh = Mesh::new(lattice(kind, [2, 1, 1], |cell| Some(cell[0]), |x| x)).expect("valid mesh");
        let valid = vec![[[1.0; 6]; 4]; 12];
        for found in [0, 11, 13] {
            let error = nodal_stress(&mesh, &vec![[[1.0; 6]; 4]; found]).expect_err("wrong size");
            assert_eq!(error, RecoveryError::Size { expected: 12, found });
            assert_eq!(error.to_string(), format!("expected the stress of 12 elements, found {found}"));
        }
        for (element, point, component) in [(0, 0, 0), (5, 3, 1), (6, 1, 5), (11, 2, 3)] {
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut stresses = valid.clone();
                stresses[element][point][component] = value;
                let error = nodal_stress(&mesh, &stresses).expect_err("not finite");
                // Tags start at 500 in steps of 3.
                assert_eq!(error, RecoveryError::NotFinite(500 + 3 * element as u64), "{element}, {value}");
            }
        }
        assert!(nodal_stress(&mesh, &valid).is_ok());
    }
}

// Equivalent and principal stress.

/// An invalid stress must not look like a point without stress.
#[test]
fn principal_stresses_of_invalid_stress_are_not_numbers() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for other in [0.0, 1.0, value] {
            for c in 0..6 {
                let mut stress = [other; 6];
                stress[c] = value;
                let found = principal_stresses(&stress);
                assert!(found.iter().all(|s| s.is_nan()), "{stress:?}: {found:?}");
                assert!(!von_mises(&stress).is_finite(), "{stress:?}");
            }
        }
    }
}

/// Factors from tiny to huge numbers, whose squares are beyond the range of f64.
const FACTORS: [f64; 7] = [1e-200, 1e-160, 1.0, 4e6, 2e9, 1e100, 1e150];
/// Precision of scalar results, relative to the largest stress.
const ROUNDING: f64 = 1e-14;

/// Stress with the given principal values, in the order xx, yy, zz, yz, xz, xy. Its axes are the columns of a rotation with rational entries.
fn with_principal_values(values: Vector) -> Stress {
    let r = [[1.0, -4.0, -8.0], [-4.0, 7.0, -4.0], [8.0, 4.0, -1.0]];
    [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
        .map(|(i, j)| (0..3).map(|k| r[i][k] * values[k] * r[j][k]).sum::<f64>() / 81.0)
}

#[track_caller]
fn assert_scalars(stress: Stress, equivalent: f64, principal: Vector, scale: f64) {
    for factor in FACTORS {
        for sign in [1.0, -1.0] {
            let scaled = stress.map(|v| sign * factor * v);
            let expected = if sign > 0.0 { principal } else { [-principal[2], -principal[1], -principal[0]] };
            let found = von_mises(&scaled);
            let error = (found / factor - equivalent).abs();
            assert!(
                found >= 0.0 && error <= ROUNDING * scale,
                "{scaled:?}: {found:e} instead of {equivalent:e}"
            );
            let found = principal_stresses(&scaled);
            assert!(found[0] >= found[1] && found[1] >= found[2], "{scaled:?}: {found:?} not descending");
            for (a, b) in found.into_iter().zip(expected) {
                assert!(
                    (a / factor - b).abs() <= ROUNDING * scale,
                    "{scaled:?}: {found:?} instead of {expected:?}"
                );
            }
        }
    }
}

/// From the definitions: tension s has the equivalent stress s, shear τ has √3 τ and the principal values ±τ, and stress that is equal in all directions has none. In general
/// `σ_v² = ((σ₁ - σ₂)² + (σ₂ - σ₃)² + (σ₃ - σ₁)²) / 2`.
#[test]
fn equivalent_and_principal_stresses_of_known_states() {
    for d in 0..3 {
        let single = |i: usize| std::array::from_fn(|c| f64::from(u8::from(c == i)));
        assert_scalars(single(d), 1.0, [1.0, 0.0, 0.0], 1.0);
        assert_scalars(single(3 + d), 3.0_f64.sqrt(), [1.0, 0.0, -1.0], 1.0);
    }
    assert_scalars([0.0; 6], 0.0, [0.0; 3], 1.0);
    assert_scalars([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], 0.0, [1.0; 3], 1.0);
    // A plane state with the centre 3 and the radius √(4² + 3²) = 5, and -1 across the plane. Half the sum of the squares of 9, 1 and 10 is 91 + 0.
    assert_scalars([7.0, -1.0, -1.0, 0.0, 0.0, 3.0], 91.0_f64.sqrt(), [8.0, -1.0, -2.0], 10.0);
    for (values, equivalent) in [
        ([3.0, 1.0, -2.0], 19.0_f64.sqrt()),
        // Two equal values.
        ([2.0, 2.0, -1.0], 3.0),
        ([5.0, -4.0, -4.0], 9.0),
        ([1.0, 0.0, 0.0], 1.0),
        ([0.0, 0.0, -1.0], 1.0),
        // Almost equal ones.
        ([1.0 + 1e-9, 1.0, -3.0], (0.5 * (1e-18 + 16.0 + (4.0 + 1e-9_f64).powi(2))).sqrt()),
        ([7.0; 3], 0.0),
        // A small difference in a large pressure keeps its absolute precision.
        ([1.0 + 1e-6, 1.0, 1.0 - 1e-6], 3.0_f64.sqrt() * 1e-6),
    ] {
        assert_scalars(with_principal_values(values), equivalent, values, 10.0);
    }
}

/// The principal values of any tensor have its trace, sum of squares and determinant, and the equivalent stress follows from them.
#[test]
fn principal_stresses_have_the_invariants_of_the_tensor() {
    for i in 0..1000 {
        let stress: Stress = std::array::from_fn(|c| noise(6 * i + c));
        let [xx, yy, zz, yz, xz, xy] = stress;
        let [a, b, c] = principal_stresses(&stress);
        assert!(a >= b && b >= c, "{stress:?}");
        let squares = xx * xx + yy * yy + zz * zz + 2.0 * (yz * yz + xz * xz + xy * xy);
        let determinant = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
        let equivalent = (0.5 * ((a - b).powi(2) + (b - c).powi(2) + (c - a).powi(2))).sqrt();
        for (name, found, expected) in [
            ("trace", a + b + c, xx + yy + zz),
            ("sum of squares", a * a + b * b + c * c, squares),
            ("determinant", a * b * c, determinant),
            ("equivalent stress", von_mises(&stress), equivalent),
        ] {
            assert!(
                (found - expected).abs() <= 10.0 * ROUNDING,
                "{stress:?}: {name} {found} instead of {expected}"
            );
        }
    }
}

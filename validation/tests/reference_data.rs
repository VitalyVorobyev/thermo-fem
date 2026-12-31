//! Checks the committed reference data itself against exact solutions, so that an
//! error in the external tool chain cannot silently become a reference.

use std::collections::HashMap;

use thermo_fem_io::read_msh;
use validation::{read_nodal, reference_path};

/// A free block under a linear temperature field expands without stress:
/// `T = T0 + g x`, `u = a g ((x² - y² - z²)/2, x y, x z)`.
#[test]
fn free_gradient_block_matches_exact_expansion() {
    const EXPANSION: f64 = 23e-6;
    const GRADIENT: f64 = 200.0;
    const LENGTH: f64 = 0.1;
    let nodes = read_nodal("free_gradient_block").expect("reference data");
    assert!(nodes.len() > 100);

    let u_max = EXPANSION * GRADIENT * LENGTH * LENGTH / 2.0;
    for n in &nodes {
        let [x, y, z] = n.position;
        let t = 293.15 + GRADIENT * x;
        // Single-precision output resolves about 1.5e-5 K at 300 K.
        let computed = n.temperature.expect("temperature");
        assert!((computed - t).abs() < 5e-5, "node {}: T {computed}", n.node);

        let c = EXPANSION * GRADIENT;
        let u = [c * (x * x - y * y - z * z) / 2.0, c * x * y, c * x * z];
        for (computed, exact) in n.displacement.expect("displacement").iter().zip(u) {
            assert!((computed - exact).abs() < 1e-6 * u_max, "node {}", n.node);
        }
    }
}

/// Heat flows of the warming assembly without a finite element solution. In the steady state, convection removes what
/// the source and the radiation supply: `3e6 * 1.008e-6 + 5000 * 7.2e-4 = 6.624 W`. The approach to it follows the time
/// constant of a body of uniform temperature, `C / G` with
/// `C = 4e6 * 9.6e-6 + 2.43e6 * 7.2e-6 + 1.85e6 * 1.008e-6 = 57.76 J/K` and `G = 150 * 1.2e-3 + 25 * 1.02e-3 = 0.2055 W/K`,
/// or 281 s. The resistance inside the body makes it a few percent slower: `h L / (3 k)` is 0.027 for the base alone.
#[test]
fn warmup_assembly_approaches_its_heat_balance() {
    const CASE: &str = "warmup_assembly";
    const SUPPLIED: f64 = 6.624;
    let mesh = read_msh(reference_path(CASE, "mesh.msh")).expect("mesh");
    let records = read_nodal(CASE).expect("reference data");
    // Excess of the heat removed over the heat supplied, in W.
    let excess = |time: f64| {
        let temperatures: HashMap<_, _> = records
            .iter()
            .filter(|record| record.time == time)
            .map(|record| (record.node, record.temperature.expect("temperature")))
            .collect();
        let mut removed = 0.0;
        for (name, film, ambient) in [("mount", 150.0, 290.15), ("air", 25.0, 298.15)] {
            for facet in mesh.surface(name).expect("surface").facets() {
                let nodes: Vec<_> = mesh.face_nodes(facet.face).collect();
                let [a, b, c] = [0, 1, 2].map(|i| mesh.nodes()[nodes[i]]);
                let [u, v] = [b, c].map(|p| [p[0] - a[0], p[1] - a[1], p[2] - a[2]]);
                let normal =
                    [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                let area = normal.iter().map(|n| n * n).sum::<f64>().sqrt() / 2.0;
                // The mean of the three mid-edge values is exact for a quadratic function on a flat triangle.
                let mean = nodes[3..].iter().map(|&n| temperatures[&mesh.node_tags()[n]]).sum::<f64>() / 3.0;
                removed += film * area * (mean - ambient);
            }
        }
        removed - SUPPLIED
    };
    let (early, late) = (excess(800.0), excess(2400.0));
    assert!(late > 0.0 && late < 0.003 * SUPPLIED, "{late} W");
    let time_constant = 1600.0 / (early / late).ln();
    let uniform = 57.7608 / 0.2055;
    assert!((1.0..1.1).contains(&(time_constant / uniform)), "{time_constant} s, uniform {uniform} s");
}

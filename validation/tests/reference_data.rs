//! Checks the committed reference data itself against exact solutions, so that an
//! error in the external tool chain cannot silently become a reference.

/// A free block under a linear temperature field expands without stress:
/// `T = T0 + g x`, `u = a g ((x² - y² - z²)/2, x y, x z)`.
#[test]
fn free_gradient_block_matches_exact_expansion() {
    const EXPANSION: f64 = 23e-6;
    const GRADIENT: f64 = 200.0;
    const LENGTH: f64 = 0.1;
    let nodes = validation::read_nodal("free_gradient_block").expect("reference data");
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

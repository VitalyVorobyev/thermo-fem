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

/// Heat through the thin layer of the pressed module. The module receives `1e6 W/m³ · 2.88e-6 m³ + 2e4 W/m² · 1.6e-4 m²`
/// = 6.08 W, all of which crosses the layer, because everything else is insulated. In each height `s` of the layer,
/// `∫ -k ∂T/∂s dA` is this heat, so the mean difference of temperature between its faces is `6.08 W · t / (k A)`, with
/// `k / t` = 2000 W/(m² K) and `A` = 2.88e-4 m². This holds for the finite element solution too, which contains the
/// function `s`.
#[test]
fn pressed_module_conducts_its_heat_through_the_layer() {
    const CASE: &str = "pressed_module";
    const THICKNESS: f64 = 1e-4;
    let mesh = read_msh(reference_path(CASE, "mesh.msh")).expect("mesh");
    let temperatures: HashMap<_, _> = read_nodal(CASE)
        .expect("reference data")
        .into_iter()
        .map(|record| (record.node, record.temperature.expect("temperature")))
        .collect();
    let seat = mesh.surface("seat").expect("surface");
    let area = mesh.area(seat);
    assert!((area / 2.88e-4 - 1.0).abs() < 1e-9, "{area}");
    let place = |x: f64, y: f64| [x, y].map(|v| (v * 1e8).round() as i64);
    let above: HashMap<_, _> = (0..mesh.nodes().len())
        .filter(|&n| (mesh.nodes()[n][2] - 0.008 - THICKNESS).abs() < 1e-9)
        .map(|n| (place(mesh.nodes()[n][0], mesh.nodes()[n][1]), n))
        .collect();
    let mut heat = 0.0;
    for facet in seat.facets() {
        let nodes: Vec<_> = mesh.face_nodes(facet.face).collect();
        let [a, b, c] = [0, 1, 2].map(|i| mesh.nodes()[nodes[i]]);
        let area = 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs();
        // The mean of the three mid-edge values is exact for a quadratic function on a flat triangle.
        for &n in &nodes[3..] {
            let [x, y, _] = mesh.nodes()[n];
            let [below, above] = [n, above[&place(x, y)]].map(|n| temperatures[&mesh.node_tags()[n]]);
            heat += 2000.0 * area / 3.0 * (above - below);
        }
    }
    // Single precision resolves about 1.5e-5 K, and the mean difference is 10.6 K.
    assert!((heat / 6.08 - 1.0).abs() < 3e-6, "{heat} W");
}

/// Heat balance of the radiating module. The source supplies `1.6e6 W/m³ · 3.84e-6 m³` = 6.144 W, and radiation and convection remove
/// it. This checks the unit of the Stefan-Boltzmann constant, the zero of the temperature scale and the surface of each load, and
/// that Newton's method converged.
///
/// The shape functions add up to 1, so the solution of CalculiX satisfies this balance exactly if the integrals are those of its
/// own rule with 3 points per face. An error of 1.5e-5 K, from the single precision of the output, changes the heat by at most
/// 1.5e-7 of its amount. With the 3 points in the middles of the edges, 2.4e-7 are missing.
#[test]
fn radiating_module_radiates_its_heat() {
    const CASE: &str = "radiating_module";
    const SUPPLIED: f64 = 6.144;
    const SIGMA: f64 = 5.670_374_419e-8;
    let mesh = read_msh(reference_path(CASE, "mesh.msh")).expect("mesh");
    let temperatures: HashMap<_, _> = read_nodal(CASE)
        .expect("reference data")
        .into_iter()
        .map(|record| (record.node, record.temperature.expect("temperature")))
        .collect();
    let removed = |name: &str, flux: &dyn Fn(f64) -> f64| {
        let mut heat = 0.0;
        for facet in mesh.surface(name).expect("surface").facets() {
            let nodes: Vec<_> = mesh.face_nodes(facet.face).collect();
            let [a, b, c] = [0, 1, 2].map(|i| mesh.nodes()[nodes[i]]);
            let [u, v] = [b, c].map(|p| [p[0] - a[0], p[1] - a[1], p[2] - a[2]]);
            let normal = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            let area = normal.iter().map(|n| n * n).sum::<f64>().sqrt() / 2.0;
            let t: Vec<_> = nodes.iter().map(|&n| temperatures[&mesh.node_tags()[n]]).collect();
            for point in 0..3 {
                // Area coordinates 2/3, 1/6, 1/6 in turn: shape functions `L (2 L - 1)` of the corners, and `4 L L'` of the edges.
                let l = [0, 1, 2].map(|i| if i == point { 2.0 / 3.0 } else { 1.0 / 6.0 });
                let value = (0..3)
                    .map(|i| t[i] * l[i] * (2.0 * l[i] - 1.0) + t[3 + i] * 4.0 * l[i] * l[(i + 1) % 3])
                    .sum::<f64>();
                heat += area / 3.0 * flux(value);
            }
        }
        heat
    };
    let radiated = |name: &str, emissivity: f64, surroundings: f64| {
        removed(name, &|t| emissivity * SIGMA * (t.powi(4) - surroundings.powi(4)))
    };
    let total = radiated("sky", 0.85, 80.0)
        + radiated("top", 0.9, 293.15)
        + radiated("sides", 0.6, 320.0)
        + removed("top", &|t| 12.0 * (t - 298.15));
    assert!((total / SUPPLIED - 1.0).abs() < 2e-7, "{total} W");
}

/// Heat balance of the orbiting module during the first minute of shadow. The heat stored changes by what the source supplies, 1.5e6 W/m³ in 3.2e-6 m³, less what radiation and
/// convection remove. This checks the heat capacities, the jump of the surroundings to 80 K, and the units and surfaces of all loads.
///
/// The heat stored is `Σ ρ c V (Σ T_mid / 5 - Σ T_corner / 20)`, the exact integral of a quadratic function. The flows are known only at both ends of the
/// minute. The panel cools quickly at first and then more slowly, so the flow falls and is convex. Its mean over time therefore lies between the value at
/// the end and the mean of both ends, a range of 0.8 % of the heat removed. The loss is what remains of 5.2 W after the 4.8 W of the source, 0.43 W, so it is
/// known to about 10 %.
#[test]
fn orbiting_module_cools_in_the_shadow() {
    const CASE: &str = "orbiting_module";
    const SIGMA: f64 = 5.670_374_419e-8;
    const TIMES: [f64; 2] = [1000.0, 1060.0];
    let mesh = read_msh(reference_path(CASE, "mesh.msh")).expect("mesh");
    let records = read_nodal(CASE).expect("reference data");
    let states = TIMES.map(|time| {
        let at_time = records.iter().filter(|record| record.time == time);
        let temperatures: HashMap<_, _> =
            at_time.map(|record| (record.node, record.temperature.expect("temperature"))).collect();
        let values: Vec<_> = mesh.node_tags().iter().map(|tag| temperatures[tag]).collect();

        let mut stored = 0.0;
        for e in 0..mesh.elements().len() {
            let nodes = mesh.elements().nodes(e);
            let [a, u, v, w] = [0, 1, 2, 3].map(|i| mesh.nodes()[nodes[i]]);
            let [u, v, w] = [u, v, w].map(|p| [p[0] - a[0], p[1] - a[1], p[2] - a[2]]);
            let volume = ((u[1] * v[2] - u[2] * v[1]) * w[0]
                + (u[2] * v[0] - u[0] * v[2]) * w[1]
                + (u[0] * v[1] - u[1] * v[0]) * w[2])
                / 6.0;
            let sum = |nodes: &[usize]| nodes.iter().map(|&n| values[n]).sum::<f64>();
            let capacity = match mesh.regions()[mesh.element_regions()[e]].name() {
                "panel" => 2700.0 * 900.0,
                _ => 4000.0 * 1000.0,
            };
            stored += capacity * volume * (sum(&nodes[4..]) / 5.0 - sum(&nodes[..4]) / 20.0);
        }
        // The mean over the mid-edge values of each face. Each radiating face has a nearly uniform temperature.
        let removed = |name: &str, flux: &dyn Fn(f64) -> f64| {
            let mut heat = 0.0;
            for facet in mesh.surface(name).expect("surface").facets() {
                let nodes: Vec<_> = mesh.face_nodes(facet.face).collect();
                let [a, b, c] = [0, 1, 2].map(|i| mesh.nodes()[nodes[i]]);
                let area = 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs();
                heat += area * nodes[3..].iter().map(|&n| flux(values[n])).sum::<f64>() / 3.0;
            }
            heat
        };
        let flow = removed("sky", &|t| 0.85 * SIGMA * (t.powi(4) - 80.0_f64.powi(4)))
            + removed("top", &|t| 0.9 * SIGMA * (t.powi(4) - 280.0_f64.powi(4)) + 12.0 * (t - 298.15));
        (stored, flow)
    });
    let [(before, first), (after, last)] = states;
    let (least, most) = (60.0 * (last - 4.8), 60.0 * (0.5 * (first + last) - 4.8));
    let lost = before - after;
    println!("{lost:.2} J lost, between {least:.2} and {most:.2} J");
    assert!(least < lost && lost < most, "{lost} J, not between {least} and {most} J");
    assert!((most - least) / (60.0 * first) < 0.01, "a range of {:.2} J", most - least);
}

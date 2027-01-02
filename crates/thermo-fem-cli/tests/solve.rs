//! Runs the program on a complete problem.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const VALIDATION: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation");

fn run(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_thermo-fem")).args(arguments).output().expect("the program starts")
}

/// Empty directory of this test run.
fn directory(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    if path.exists() {
        std::fs::remove_dir_all(&path).expect("own directory");
    }
    path
}

#[test]
fn a_problem_is_solved_and_written() {
    let output = directory("solve");
    let problem = format!("{VALIDATION}/cases/two_material_block/problem.toml");
    let result = run(&["solve", &problem, "--output", output.to_str().expect("UTF-8"), "--csv"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));

    // CalculiX on the same mesh; tolerance and its reason are those of the parity test in `validation`.
    let read = |path: &Path| thermo_fem_io::read_nodal(path).expect("nodal values");
    let temperatures = |path: &Path| -> HashMap<u64, f64> {
        read(path).iter().map(|r| (r.node, r.temperature.expect("a temperature"))).collect()
    };
    let expected = temperatures(&Path::new(VALIDATION).join("reference/two_material_block/nodal.csv"));
    let found = temperatures(&output.join("nodal.csv"));
    assert_eq!(found.len(), expected.len());
    // The reference extends from 298.706 to 375.848 K.
    assert!(expected.iter().all(|(node, t)| (found[node] - t).abs() <= 1e-4 * 77.1));
    assert!(read(&output.join("nodal.csv")).iter().all(|r| r.case.as_deref() == Some("operation")));

    let vtu = std::fs::read_to_string(output.join("operation.vtu")).expect("a VTU file");
    assert!(vtu.contains("Name=\"T\""));

    let text = std::fs::read_to_string(output.join("report.json")).expect("a report");
    let report: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    assert_eq!(report["format"], 1);
    assert_eq!(report["mesh"]["nodes"], 3134);
    assert_eq!(report["mesh"]["elements"], 1630);
    assert_eq!(report["solver"], "sparse Cholesky");
    let case = &report["cases"]["operation"];
    let number = |value: &serde_json::Value| value.as_f64().expect("a number");
    assert!((number(&case["heat"]["source"]["board"]) - 18.0).abs() < 1e-9);
    // Heat removed at the sink according to CalculiX: 16.3514 W.
    assert!((number(&case["heat"]["convection"]["sink"]) + 16.3514).abs() < 2e-3);
    assert!(number(&case["heat"]["imbalance"]).abs() < 1e-9 * 18.0);
    assert!((number(&case["temperature"]["maximum"]) - 375.848).abs() < 0.01);
    assert!(number(&case["backward_error"]) < 1e-14);
}

/// All choices give the same temperatures and deformation, and the report names what was used. The automatic choice is direct for these small models.
#[test]
fn the_solver_can_be_chosen() {
    let solve = |case: &str, name: &str| {
        let output = directory(&format!("solver-{case}-{name}"));
        let problem = format!("{VALIDATION}/cases/{case}/problem.toml");
        let output_text = output.to_str().expect("UTF-8");
        let result = run(&["solve", &problem, "--output", output_text, "--csv", "--solver", name]);
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        let rows = thermo_fem_io::read_nodal(output.join("nodal.csv")).expect("nodal values");
        (rows, report(&output)["solver"].as_str().expect("a name").to_owned())
    };
    for (case, iterative) in [
        ("two_material_block", "conjugate gradients"),
        (
            "bonded_board",
            "conjugate gradients for temperature, conjugate gradients with multigrid for deformation",
        ),
    ] {
        let (expected, name) = solve(case, "direct");
        assert_eq!(name, "sparse Cholesky");
        assert_eq!(solve(case, "automatic"), (expected.clone(), name));
        let (found, name) = solve(case, "iterative");
        assert_eq!(name, iterative);
        assert_eq!(found.len(), expected.len());
        for (found, expected) in found.iter().zip(&expected) {
            let [a, b] = [found, expected].map(|row| row.temperature.expect("a temperature"));
            assert!((a - b).abs() <= 1e-9, "{case}: {a} instead of {b} K");
        }
        let size = |u: [f64; 3]| u.iter().map(|u| u * u).sum::<f64>().sqrt();
        let largest = expected.iter().filter_map(|row| row.displacement).map(size).fold(0.0, f64::max);
        for (found, expected) in found.iter().zip(&expected) {
            if let (Some(a), Some(b)) = (found.displacement, expected.displacement) {
                let difference = size(std::array::from_fn(|i| a[i] - b[i]));
                assert!(difference <= 1e-9 * largest, "{case}: {a:?} instead of {b:?} m");
            }
        }
    }
}

/// The warm-up of an assembly from its problem file, against CalculiX on the same mesh. Limits as in the parity test in
/// `validation`: fractions of the temperature range at each time.
#[test]
fn a_transient_problem_is_solved_and_written() {
    let output = directory("transient");
    let problem = format!("{VALIDATION}/cases/warmup_assembly/problem.toml");
    let result = run(&["solve", &problem, "--output", output.to_str().expect("UTF-8"), "--csv"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));

    let read = |path: &Path| thermo_fem_io::read_nodal(path).expect("nodal values");
    let expected = read(&Path::new(VALIDATION).join("reference/warmup_assembly/nodal.csv"));
    let found: HashMap<_, _> = read(&output.join("nodal.csv"))
        .iter()
        .map(|r| ((r.time.to_bits(), r.node), r.temperature.expect("a temperature")))
        .collect();
    assert_eq!(found.len(), expected.len());
    let text = std::fs::read_to_string(output.join("report.json")).expect("a report");
    let report: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    let case = &report["cases"]["warmup"];
    let number = |value: &serde_json::Value| value.as_f64().expect("a number");
    assert!(number(&case["steps"]["accepted"]) >= 7.0, "{case}");
    let outputs = case["outputs"].as_array().expect("outputs");
    let collection = std::fs::read_to_string(output.join("warmup.pvd")).expect("a collection");

    let times = [5.0, 20.0, 60.0, 200.0, 600.0, 800.0, 2400.0];
    assert_eq!(outputs.len(), times.len());
    for (i, time) in times.into_iter().enumerate() {
        let expected: Vec<_> = expected.iter().filter(|r| r.time == time).collect();
        let values = expected.iter().map(|r| r.temperature.expect("a temperature"));
        let [low, high] = [values.clone().fold(f64::MAX, f64::min), values.fold(f64::MIN, f64::max)];
        let limit = if time == 5.0 { 1e-3 } else { 1e-4 } * (high - low);
        for r in &expected {
            let difference = found[&(time.to_bits(), r.node)] - r.temperature.expect("a temperature");
            assert!(difference.abs() <= limit, "{time} s, node {}: {difference} K", r.node);
        }

        let output_report = &outputs[i];
        assert_eq!(number(&output_report["time"]), time);
        assert!((number(&output_report["temperature"]["maximum"]) - high).abs() <= limit);
        // Heat since time 0: 1e7 and later 3e6 W/m³ in 14 x 18 x 4 mm³, 5000 W/m² on 30 x 24 mm² after the ramp of 60 s.
        let source = 1.008e-6 * (1e7 * time.min(600.0) + 3e6 * (time - 600.0).max(0.0));
        let flux = 3.6 * if time < 60.0 { time * time / 120.0 } else { time - 30.0 };
        let heat = &output_report["heat"];
        assert!((number(&heat["source"]["module"]) / source - 1.0).abs() < 1e-9, "{heat}");
        assert!((number(&heat["flux"]["lit"]) / flux - 1.0).abs() < 1e-9, "{heat}");
        let entered =
            source + flux + number(&heat["convection"]["mount"]) + number(&heat["convection"]["air"]);
        assert!(
            (entered - number(&output_report["stored"])).abs() < 1e-9 * (source + flux),
            "{output_report}"
        );
        assert!(number(&heat["imbalance"]).abs() < 1e-9 * (source + flux), "{heat}");

        let file = format!("warmup-{:04}.vtu", i + 1);
        assert!(output.join(&file).exists(), "{file}");
        assert!(collection.contains(&format!("timestep=\"{time:?}\" file=\"{file}\"")), "{collection}");
    }
    assert!(!output.join("warmup.vtu").exists());
}

/// An assembly warms up from 250 K, and all properties except the densities are tables. Against CalculiX on the same mesh, which has linear tables too.
///
/// Both programs differ in the integration of films and heat capacities, which makes about 2e-5 of the range of the temperatures and 1e-5 of the largest displacement. An error of 1 K in the
/// reference temperature of one expansion changes the displacement by 4e-4 to 8e-4, and 1 % at the upper end of a table up to 3e-3. The limit does not notice 1 % of the elasticity of
/// the metals, whose stress is low: the exact solutions in `validation` do.
#[test]
fn properties_over_temperature_agree_with_calculix() {
    let output = directory("tables");
    let problem = format!("{VALIDATION}/cases/cold_start_assembly/problem.toml");
    let result = run(&["solve", &problem, "--output", output.to_str().expect("UTF-8"), "--csv"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let read = |path: &Path| thermo_fem_io::read_nodal(path).expect("nodal values");
    let expected = read(&Path::new(VALIDATION).join("reference/cold_start_assembly/nodal.csv"));
    let found: HashMap<_, _> =
        read(&output.join("nodal.csv")).into_iter().map(|r| ((r.time.to_bits(), r.node), r)).collect();
    assert_eq!(found.len(), expected.len());
    let size = |u: [f64; 3]| u.iter().map(|u| u * u).sum::<f64>().sqrt();
    for time in [120.0, 900.0] {
        let expected: Vec<_> = expected.iter().filter(|r| r.time == time).collect();
        assert!(!expected.is_empty(), "{time} s");
        let values = expected.iter().map(|r| r.temperature.expect("a temperature"));
        let range = values.clone().fold(f64::MIN, f64::max) - values.fold(f64::MAX, f64::min);
        let moved = |r: &thermo_fem_io::NodalRecord| r.displacement.expect("a displacement");
        let largest = expected.iter().map(|r| size(moved(r))).fold(0.0, f64::max);
        let (mut of_temperature, mut of_displacement) = (0.0_f64, 0.0_f64);
        for r in expected {
            let found = &found[&(time.to_bits(), r.node)];
            let [a, b] = [found, r].map(|r| r.temperature.expect("a temperature"));
            of_temperature = of_temperature.max((a - b).abs() / range);
            let [a, b] = [moved(found), moved(r)];
            of_displacement = of_displacement.max(size(std::array::from_fn(|i| a[i] - b[i])) / largest);
        }
        println!("{time} s: temperature {of_temperature:.1e}, displacement {of_displacement:.1e}");
        assert!(of_temperature <= 1e-4, "{time} s: {of_temperature:e}");
        assert!(of_displacement <= 1e-4, "{time} s: {of_displacement:e}");
    }
}

/// Case `drift`: two prescribed temperatures that agree until 60 s and then drift apart at their common edge, which stops it after
/// two of three outputs. Case `steady` has no such problem.
fn write_drifting_problem(path: &Path) {
    let text = std::fs::read_to_string(format!("{VALIDATION}/cases/warmup_assembly/problem.toml"));
    let text = text.expect("the problem of the warm-up");
    let start = text.find("[convection]").expect("a section");
    let text = text[..start].replace("../../reference", &format!("{VALIDATION}/reference"))
        + r#"
[transient]
initial = "22 °C"
output_times = [5.0, 60.0, 200.0]
tolerance = 0.1

[cases.drift]
temperature = { lit = "22 °C", air = [[60.0, 295.15], [100.0, 300.0]] }
flux = { mount = 100.0 }

[cases.steady]
temperature = { lit = "22 °C", air = "22 °C" }
flux = { mount = 100.0 }
"#;
    std::fs::write(path, text).expect("own file");
}

/// The results so far and the other case remain, and nothing in the directory is from an earlier run.
#[test]
fn a_case_that_fails_late_costs_no_other_results() {
    let output = directory("late");
    std::fs::create_dir_all(&output).expect("own directory");
    let problem = output.join("problem.toml");
    write_drifting_problem(&problem);
    // The first one would be the third output of the case that fails, and the second one is from before the problem was transient.
    // The others can be steady results of other problems.
    let old = ["drift-0003.vtu", "steady.vtu", "drift-0004.vtu", "drift-2024.vtu", "other-0001.vtu"];
    for file in old {
        std::fs::write(output.join(file), "old").expect("own file");
    }
    let [problem, directory] = [&problem, &output].map(|path| path.to_str().expect("UTF-8"));
    let result = run(&["solve", problem, "--output", directory, "--csv"]);
    let message = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(1), "{message}");
    assert!(message.contains("`drift`") && message.contains("different temperatures"), "{message}");

    let text = std::fs::read_to_string(output.join("report.json")).expect("a report");
    let report: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    let [drift, steady] = ["drift", "steady"].map(|name| &report["cases"][name]);
    assert!(drift["error"].as_str().is_some_and(|e| e.contains("different temperatures")), "{drift}");
    assert_eq!(drift["outputs"].as_array().map(Vec::len), Some(2));
    assert!(steady.get("error").is_none() && steady["steps"]["accepted"].is_u64(), "{steady}");
    assert_eq!(steady["outputs"].as_array().map(Vec::len), Some(3));

    let nodes = report["mesh"]["nodes"].as_u64().expect("a number") as usize;
    let records = thermo_fem_io::read_nodal(output.join("nodal.csv")).expect("nodal values");
    let count = |case: &str| records.iter().filter(|r| r.case.as_deref() == Some(case)).count();
    assert_eq!([count("drift"), count("steady")], [2 * nodes, 3 * nodes]);
    let collection = |name: &str| std::fs::read_to_string(output.join(name)).expect("a collection");
    assert_eq!(collection("drift.pvd").matches("<DataSet").count(), 2);
    assert_eq!(collection("steady.pvd").matches("<DataSet").count(), 3);
    assert!(output.join("drift-0002.vtu").exists());
    assert_eq!(old.map(|file| output.join(file).exists()), [false, false, true, true, true]);
}

/// The second output of the case `steady` cannot be written, because a directory has its name.
#[test]
fn an_output_that_cannot_be_written_costs_no_other_results() {
    let output = directory("blocked");
    std::fs::create_dir_all(output.join("steady-0002.vtu")).expect("own directory");
    let problem = output.join("problem.toml");
    write_drifting_problem(&problem);
    std::fs::write(output.join("nodal.csv"), "own data").expect("own file");
    let [problem, directory] = [&problem, &output].map(|path| path.to_str().expect("UTF-8"));
    let result = run(&["solve", problem, "--output", directory]);
    let message = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(1), "{message}");
    // Both reasons, also that of the case before.
    assert!(message.contains("different temperatures"), "{message}");
    assert!(message.contains("cannot write to") && message.contains("steady-0002.vtu"), "{message}");

    let text = std::fs::read_to_string(output.join("report.json")).expect("a report");
    let report: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    let steady = &report["cases"]["steady"];
    assert!(steady["error"].as_str().is_some_and(|e| e.contains("steady-0002.vtu")), "{steady}");
    assert_eq!(steady["outputs"].as_array().map(Vec::len), Some(1));
    let collection = std::fs::read_to_string(output.join("steady.pvd")).expect("a collection");
    assert_eq!(collection.matches("<DataSet").count(), 1);
    // Without `--csv` this file is not one of the results.
    assert_eq!(std::fs::read_to_string(output.join("nodal.csv")).expect("own file"), "own data");
}

/// A run that is interrupted before its first case ends must not leave the report of an earlier run.
#[test]
fn an_old_report_does_not_outlive_the_start() {
    let output = directory("old");
    std::fs::create_dir_all(output.join("nodal.csv")).expect("own directory");
    std::fs::write(output.join("report.json"), "old").expect("own file");
    // A second name of the same file shows whether it is replaced, or overwritten, which could leave half a report.
    std::fs::hard_link(output.join("report.json"), output.join("link")).expect("own file");
    let problem = format!("{VALIDATION}/cases/two_material_block/problem.toml");
    let result = run(&["solve", &problem, "--output", output.to_str().expect("UTF-8"), "--csv"]);
    assert_eq!(result.status.code(), Some(1));
    let text = std::fs::read_to_string(output.join("report.json")).expect("a report");
    let report: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    assert!(report["cases"].as_object().is_some_and(serde_json::Map::is_empty), "{report}");
    assert_eq!(std::fs::read_to_string(output.join("link")).expect("own file"), "old");
}

/// A module on a panel that radiate to three surroundings, against CalculiX. Limit as in the parity test in `validation`.
#[test]
fn a_radiating_problem_is_solved_and_written() {
    let output = directory("radiation");
    let problem = format!("{VALIDATION}/cases/radiating_module/problem.toml");
    let result = run(&["solve", &problem, "--output", output.to_str().expect("UTF-8"), "--csv"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));

    let read = |path: &Path| thermo_fem_io::read_nodal(path).expect("nodal values");
    let expected: HashMap<_, _> = read(&Path::new(VALIDATION).join("reference/radiating_module/nodal.csv"))
        .iter()
        .map(|r| (r.node, r.temperature.expect("a temperature")))
        .collect();
    let found = read(&output.join("nodal.csv"));
    assert_eq!(found.len(), expected.len());
    for r in &found {
        let difference = r.temperature.expect("a temperature") - expected[&r.node];
        assert!(difference.abs() <= 1e-4 * 72.9, "node {}: {difference} K", r.node);
    }

    let text = std::fs::read_to_string(output.join("report.json")).expect("a report");
    let report: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    let case = &report["cases"]["operation"];
    let number = |value: &serde_json::Value| value.as_f64().expect("a number");
    // The module releases 1.6e6 W/m³ in 20 x 16 x 12 mm³. Two thirds leave through the panel according to CalculiX.
    assert!((number(&case["heat"]["radiation"]["sky"]) / -4.027935 - 1.0).abs() < 1e-4, "{case}");
    assert!(number(&case["heat"]["imbalance"]).abs() < 1e-9 * 6.144, "{case}");
    let corrections: Vec<_> = case["corrections"].as_array().expect("steps").iter().map(number).collect();
    assert!(corrections.len() >= 3 && corrections.last().is_some_and(|&last| last < 1e-6), "{case}");
}

/// A chip under a lid that exchange radiation, against CalculiX. Limit as in the parity test in `validation`. The same enclosure as an open one has nothing to send outside, because its surfaces leave no gap.
#[test]
fn radiation_between_surfaces_is_solved_and_reported() {
    let output = directory("enclosure");
    let case = format!("{VALIDATION}/cases/covered_chip/problem.toml");
    let result = run(&["solve", &case, "--output", output.to_str().expect("UTF-8"), "--csv"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let printed = String::from_utf8_lossy(&result.stdout).into_owned();
    assert!(printed.contains("enclosure cavity: ") && printed.contains(" of 1\n"), "{printed}");

    let read = |path: &Path| thermo_fem_io::read_nodal(path).expect("nodal values");
    let temperatures = |records: Vec<thermo_fem_io::NodalRecord>| -> HashMap<_, _> {
        records.iter().map(|r| (r.node, r.temperature.expect("a temperature"))).collect()
    };
    let expected = temperatures(read(&Path::new(VALIDATION).join("reference/covered_chip/nodal.csv")));
    let found = temperatures(read(&output.join("nodal.csv")));
    let extreme = |f: fn(f64, f64) -> f64| expected.values().copied().reduce(f).expect("nodes");
    let range = extreme(f64::max) - extreme(f64::min);
    assert_eq!(found.len(), expected.len());
    assert!(found.iter().all(|(node, t)| (t - expected[node]).abs() <= 1e-3 * range));

    let report = self::report(&output);
    let cavity = &report["enclosures"]["cavity"];
    let number = |value: &serde_json::Value| value.as_f64().expect("a number");
    assert!(number(&cavity["faces"]) > 100.0, "{cavity}");
    for surface in ["lid_inside", "chip_faces", "board_inside"] {
        assert!(number(&cavity["to_surroundings"][surface]).abs() < 1e-3, "{cavity}");
    }
    let sum: f64 = ["lid_inside", "chip_faces", "board_inside"]
        .map(|surface| number(&report["cases"]["operation"]["heat"]["radiation"][surface]))
        .iter()
        .sum();
    assert!(sum.abs() < 1e-9, "{report}");

    let text = std::fs::read_to_string(&case).expect("the case");
    let text = text
        .replace("../../reference", &format!("{VALIDATION}/reference"))
        .replace("[enclosures.cavity]", "[enclosures.cavity]\nopen = true")
        .replace("[cases.operation]", "[cases.operation]\nsurroundings = { cavity = 300.0 }");
    let open = output.join("open.toml");
    std::fs::write(&open, text).expect("a file");
    let paths = [&open, &output].map(|path| path.to_str().expect("UTF-8"));
    let result = run(&["solve", paths[0], "--output", paths[1]]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let printed = String::from_utf8_lossy(&result.stdout).into_owned();
    assert!(
        printed.contains("radiation to the surroundings: ") && printed.contains("lid_inside 0.0 %"),
        "{printed}"
    );
}

/// A bracket without supports whose inertia balances the loads, against CalculiX. Limit as in the parity test in `validation`.
#[test]
fn a_body_without_supports_is_solved_and_reported() {
    let output = directory("free");
    let case = format!("{VALIDATION}/cases/free_bracket/problem.toml");
    let result = run(&["solve", &case, "--output", output.to_str().expect("UTF-8"), "--csv"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let displacements = |path: &Path| -> HashMap<_, _> {
        let records = thermo_fem_io::read_nodal(path).expect("nodal values");
        records.iter().map(|r| (r.node, r.displacement.expect("a displacement"))).collect()
    };
    let expected = displacements(&Path::new(VALIDATION).join("reference/free_bracket/nodal.csv"));
    let found = displacements(&output.join("nodal.csv"));
    let length = |v: [f64; 3]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
    let largest = expected.values().map(|u| length(*u)).fold(0.0, f64::max);
    assert_eq!(found.len(), expected.len());
    for (node, u) in &found {
        let difference = length([0, 1, 2].map(|i| u[i] - expected[node][i]));
        assert!(difference <= 1e-4 * largest, "node {node}: {difference} m");
    }

    let report = self::report(&output);
    let deformation = &report["cases"]["pushed"]["deformation"];
    let vector =
        |value: &serde_json::Value| -> [f64; 3] { [0, 1, 2].map(|i| value[i].as_f64().expect("a number")) };
    let acceleration = &deformation["acceleration"];
    let mass = acceleration["mass"].as_f64().expect("a number");
    // Closed form: three cuboids.
    assert!((mass / 0.031_422_4 - 1.0).abs() < 1e-9, "{acceleration}");
    let inertia = &deformation["force"]["inertia"];
    let (of_bracket, of_boss) = (vector(&inertia["bracket"]), vector(&inertia["boss"]));
    for (i, a) in vector(&acceleration["linear"]).into_iter().enumerate() {
        assert!((of_bracket[i] + of_boss[i] + mass * a).abs() < 1e-9, "{deformation}");
    }
    assert!(length(vector(&acceleration["angular"])) > 1e5, "{acceleration}");
    assert!(length(vector(&deformation["force"]["imbalance"])) < 1e-9, "{deformation}");
}

/// A radiating assembly that passes from sun to shadow, against CalculiX. Limits as in the parity test with many steps in `validation`.
#[test]
fn a_transient_problem_with_radiation_is_solved_and_written() {
    let output = directory("orbit");
    let problem = format!("{VALIDATION}/cases/orbiting_module/problem.toml");
    let result = run(&["solve", &problem, "--output", output.to_str().expect("UTF-8"), "--csv"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));

    let read = |path: &Path| thermo_fem_io::read_nodal(path).expect("nodal values");
    let expected = read(&Path::new(VALIDATION).join("reference/orbiting_module/nodal.csv"));
    let found: HashMap<_, _> = read(&output.join("nodal.csv"))
        .iter()
        .map(|r| ((r.time.to_bits(), r.node), r.temperature.expect("a temperature")))
        .collect();
    assert_eq!(found.len(), expected.len());
    let text = std::fs::read_to_string(output.join("report.json")).expect("a report");
    let report: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    let outputs = report["cases"]["orbit"]["outputs"].as_array().expect("outputs");
    let number = |value: &serde_json::Value| value.as_f64().expect("a number");

    let times = [60.0, 300.0, 1000.0, 1060.0, 2000.0];
    assert_eq!(outputs.len(), times.len());
    for (time, report) in times.into_iter().zip(outputs) {
        let expected: Vec<_> = expected
            .iter()
            .filter(|r| r.time == time)
            .map(|r| (r.node, r.temperature.expect("a temperature")))
            .collect();
        let values = expected.iter().map(|&(_, t)| t);
        let range = values.clone().fold(f64::MIN, f64::max) - values.fold(f64::MAX, f64::min);
        let differences = expected.iter().map(|(node, t)| (found[&(time.to_bits(), *node)] - t).abs());
        let deviation = differences.fold(0.0, f64::max) / range;
        println!("{time} s: {deviation:.2e} of {range:.1} K");
        assert!(deviation <= if time == 60.0 { 2e-4 } else { 1e-4 }, "{time} s: {deviation:e}");

        // The module releases 1.5e6 W/m³ in 20 x 16 x 10 mm³.
        let heat = &report["heat"];
        let source = 4.8 * time;
        assert!((number(&heat["source"]["module"]) / source - 1.0).abs() < 1e-9, "{heat}");
        let left = number(&heat["radiation"]["sky"])
            + number(&heat["radiation"]["top"])
            + number(&heat["convection"]["top"]);
        assert!((source + left - number(&report["stored"])).abs() < 1e-9 * source, "{report}");
    }
}

/// Two parts with a conductance between them, against CalculiX with a thin layer. Limit as in the parity test in `validation`.
#[test]
fn a_joint_with_a_conductance_is_solved_and_written() {
    let output = directory("joint");
    let problem = format!("{VALIDATION}/cases/pressed_module/problem.toml");
    let result = run(&["solve", &problem, "--output", output.to_str().expect("UTF-8"), "--csv"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));

    let read = |path: &Path| thermo_fem_io::read_nodal(path).expect("nodal values");
    let expected: HashMap<_, _> = read(&Path::new(VALIDATION).join("reference/pressed_module/nodal.csv"))
        .iter()
        .map(|r| (r.node, r.temperature.expect("a temperature")))
        .collect();
    let found = read(&output.join("nodal.csv"));
    // Between z = 8 mm and 8.1 mm is the layer. The reference extends over 55.5 K. Nodes of the joint, and only these, have a region.
    let mut joint = HashMap::new();
    for r in &found {
        let in_joint = (r.position[2] - 0.008).abs() < 1e-9 && r.region.is_some();
        assert_eq!(r.region.is_some(), in_joint, "node {}", r.node);
        if in_joint {
            joint.entry(r.node).or_insert_with(Vec::new).push(r.region.clone().unwrap_or_default());
        }
        let in_layer = r.position[2] > 0.008 + 1e-9 && r.position[2] < 0.0081 - 1e-9;
        if !in_layer && r.region.as_deref() != Some("layer") {
            let difference = r.temperature.expect("a temperature") - expected[&r.node];
            assert!(difference.abs() <= 1e-3 * 55.5, "node {}: {difference} K", r.node);
        }
    }
    assert!(!joint.is_empty());
    for (node, mut regions) in joint {
        regions.sort();
        assert_eq!(regions, ["base", "layer"], "node {node}");
    }

    let text = std::fs::read_to_string(output.join("report.json")).expect("a report");
    let report: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    let heat = &report["cases"]["operation"]["heat"];
    // 1e6 W/m³ in 18 x 16 x 10 mm³ and 2e4 W/m² on 16 x 10 mm² flow into the base.
    let through = heat["conductance"]["seat"].as_f64().expect("a number");
    assert!((through / -6.08 - 1.0).abs() < 1e-8, "{heat}");
    assert!(heat["imbalance"].as_f64().is_some_and(|value| value.abs() < 1e-7), "{heat}");
}

/// The force on one of two parts passes through the joint between them, whose sides then have different displacements. Without stiffness along the joint, nothing holds the part.
#[test]
fn a_joint_with_a_stiffness_is_solved_and_written() {
    let output = directory("stiffness");
    std::fs::create_dir_all(&output).expect("own directory");
    let problem = output.join("problem.toml");
    let text = format!(
        r#"
format = 1
mesh = '{VALIDATION}/reference/pressed_module/mesh.msh'
materials = {{ metal = {{ young = 100e9, poisson = 0.3 }} }}
regions = {{ base = {{ material = "metal" }}, layer = {{ material = "metal" }}, module = {{ material = "metal" }} }}
stiffness = {{ seat = {{ normal = 1e12, tangential = 3e11 }} }}
supports = {{ cold = "fixed" }}
cases = {{ pushed = {{ pressure = {{ lit = 1e5 }} }} }}
"#
    );
    std::fs::write(&problem, &text).expect("own file");
    let [file, results] = [problem.clone(), output.join("results")].map(|path| path.display().to_string());
    let result = run(&["solve", &file, "--output", &results, "--csv"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let report = std::fs::read_to_string(Path::new(&results).join("report.json")).expect("a report");
    let report: serde_json::Value = serde_json::from_str(&report).expect("valid JSON");
    let force = &report["cases"]["pushed"]["deformation"]["force"];
    // 1e5 Pa on 16 x 10 mm² push against x, here on the base as the first region.
    for (i, expected) in [-16.0, 0.0, 0.0].into_iter().enumerate() {
        let through = force["joints"]["seat"][i].as_f64().expect("a number");
        assert!((through - expected).abs() < 1e-7, "{force}");
        assert!(force["imbalance"][i].as_f64().is_some_and(|value| value.abs() < 1e-7), "{force}");
    }
    let found = thermo_fem_io::read_nodal(Path::new(&results).join("nodal.csv")).expect("nodal values");
    let mut sides: HashMap<u64, Vec<f64>> = HashMap::new();
    for row in found.iter().filter(|row| row.region.is_some()) {
        sides.entry(row.node).or_default().push(row.displacement.expect("a displacement")[0]);
    }
    // On average, the sides slide by F / (k_t A) = 0.185 µm.
    let slips: Vec<f64> = sides.values().map(|u| (u[0] - u[1]).abs()).collect();
    assert!(!slips.is_empty() && slips.iter().all(|slip| *slip > 1e-8 && *slip < 1e-6), "{slips:?}");

    std::fs::write(&problem, text.replace("3e11", "0.0")).expect("own file");
    let result = run(&["solve", &file, "--output", &results]);
    let message = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(1), "{message}");
    assert!(message.contains("free to move") && message.contains("rotation about z"), "{message}");
}

/// Four elements around a line, in the regions a, b, a and b, with joints between them. Both copies of `a` at the line look the same in
/// `nodal.csv`, but not in the other files.
#[test]
fn joints_that_nodal_results_cannot_describe_are_reported_first() {
    let mut mesh = String::from(
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$PhysicalNames\n3\n2 1 \"joint\"\n3 2 \"a\"\n3 3 \"b\"\n",
    );
    mesh += "$EndPhysicalNames\n$Entities\n0 0 1 2\n1 -1 -1 0 1 1 1 1 1 0\n";
    mesh += "1 -1 -1 0 1 1 1 1 2 0\n2 -1 -1 0 1 1 1 1 3 0\n$EndEntities\n";
    mesh +=
        "$Nodes\n1 6 1 6\n3 1 0 6\n1\n2\n3\n4\n5\n6\n0 0 0\n0 0 1\n1 0 0\n0 1 0\n-1 0 0\n0 -1 0\n$EndNodes\n";
    mesh += "$Elements\n3 8 1 8\n2 1 2 4\n1 1 2 3\n2 1 2 4\n3 1 2 5\n4 1 2 6\n";
    mesh += "3 1 4 2\n5 1 3 4 2\n6 1 5 6 2\n3 2 4 2\n7 1 4 5 2\n8 1 6 3 2\n$EndElements\n";
    let output = directory("ambiguous");
    std::fs::create_dir_all(&output).expect("own directory");
    std::fs::write(output.join("mesh.msh"), mesh).expect("own file");
    let problem = output.join("problem.toml");
    let text = r#"
format = 1
mesh = "mesh.msh"
[materials.metal]
conductivity = 10.0
[regions]
a = { material = "metal" }
b = { material = "metal" }
[conductance]
joint = 100.0
[cases.operation]
temperature = { joint = 300.0 }
"#;
    std::fs::write(&problem, text).expect("own file");
    let [problem, results] = [problem, output.join("results")].map(|path| path.display().to_string());
    let result = run(&["solve", &problem, "--output", &results, "--csv"]);
    let message = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(1), "{message}");
    assert!(message.contains("mesh.msh: node ") && message.contains("without --csv"), "{message}");
    assert!(!message.contains("cannot write") && !Path::new(&results).exists(), "{message}");

    let result = run(&["solve", &problem, "--output", &results]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(Path::new(&results).join("operation.vtu").exists());
}

/// Reading only the first lines of the messages, as `head` does, must not cost any results.
#[test]
fn results_do_not_depend_on_a_reader_of_the_messages() {
    let output = directory("pipe");
    let problem = format!("{VALIDATION}/cases/two_material_block/problem.toml");
    let mut child = Command::new(env!("CARGO_BIN_EXE_thermo-fem"))
        .args(["solve", &problem, "--csv", "--output"])
        .arg(&output)
        .stdout(Stdio::piped())
        .spawn()
        .expect("the program starts");
    drop(child.stdout.take());
    assert!(child.wait().expect("the program ends").success());
    for file in ["operation.vtu", "nodal.csv", "report.json"] {
        assert!(output.join(file).exists(), "{file}");
    }
}

/// A problem that was transient before, in a directory whose report is a link to another place.
#[cfg(unix)]
#[test]
fn a_steady_run_replaces_a_transient_one() {
    let output = directory("mode");
    std::fs::create_dir_all(&output).expect("own directory");
    std::fs::write(output.join("operation.pvd"), "old").expect("own file");
    std::fs::write(output.join("elsewhere.json"), "old").expect("own file");
    std::os::unix::fs::symlink("elsewhere.json", output.join("report.json")).expect("own link");
    let problem = format!("{VALIDATION}/cases/two_material_block/problem.toml");
    let result = run(&["solve", &problem, "--output", output.to_str().expect("UTF-8")]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(output.join("operation.vtu").exists() && !output.join("operation.pvd").exists());
    let text = std::fs::read_to_string(output.join("elsewhere.json")).expect("a report");
    let report: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    assert!(report["cases"]["operation"].is_object(), "{report}");
}

/// The same for the messages on failed cases, which come before the results of the next case.
#[test]
fn results_do_not_depend_on_a_reader_of_the_errors() {
    let output = directory("error-pipe");
    std::fs::create_dir_all(&output).expect("own directory");
    write_drifting_problem(&output.join("problem.toml"));
    let mut child = Command::new(env!("CARGO_BIN_EXE_thermo-fem"))
        .arg("solve")
        .arg(output.join("problem.toml"))
        .arg("--output")
        .arg(&output)
        .stderr(Stdio::piped())
        .spawn()
        .expect("the program starts");
    drop(child.stderr.take());
    assert_eq!(child.wait().expect("the program ends").code(), Some(1));
    assert!(output.join("steady.pvd").exists());
}

#[cfg(unix)]
#[test]
fn file_names_need_not_be_utf_8() {
    use std::os::unix::ffi::OsStrExt;
    let name = std::ffi::OsStr::from_bytes(b"caf\xe9.toml");
    let result = Command::new(env!("CARGO_BIN_EXE_thermo-fem"))
        .arg("solve")
        .arg(name)
        .output()
        .expect("the program starts");
    let message = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(1), "{message}");
    assert!(message.starts_with("cannot read caf"), "{message}");
}

#[test]
fn errors_are_reported_without_a_result() {
    let output = directory("errors");
    let output_text = output.to_str().expect("UTF-8");
    let valid = format!("{VALIDATION}/cases/two_material_block/problem.toml");
    let missing = format!("{VALIDATION}/missing.toml");
    for (arguments, part) in [
        (&[][..], "usage"),
        (&["solve"], "usage"),
        (&["melt", &valid], "usage"),
        (&["solve", &valid, "--fast"], "--fast"),
        (&["solve", &valid, "--output"], "--output needs a directory"),
        (&["solve", &valid, "--output", "--csv"], "--output needs a directory"),
        (&["solve", &valid, "--solver"], "--solver needs one of automatic, direct and iterative"),
        (&["solve", &valid, "--solver", "fast"], "--solver needs one of automatic, direct and iterative"),
        (&["solve", &missing, "--output", output_text], "missing.toml"),
    ] {
        let result = run(arguments);
        let message = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{arguments:?}: {message}");
        assert!(message.contains(part), "{arguments:?}: {message}");
        assert!(!message.contains("panicked"), "{message}");
        assert!(message.matches("missing.toml").count() <= 1, "{message}");
    }
    assert!(!output.exists());
    for argument in ["--help", "--version"] {
        let result = run(&[argument]);
        assert!(result.status.success() && !result.stdout.is_empty(), "{argument}");
    }
}

const BLOCK: &str = "reference/free_gradient_block/mesh.msh";

fn report(output: &Path) -> serde_json::Value {
    let text = std::fs::read_to_string(output.join("report.json")).expect("a report");
    serde_json::from_str(&text).expect("valid JSON")
}

fn vector(value: &serde_json::Value) -> [f64; 3] {
    [0, 1, 2].map(|i| value[i].as_f64().unwrap_or_else(|| panic!("not a vector: {value}")))
}

/// A block that expands freely in a linear temperature, against the exact solution: see its problem file.
#[test]
fn a_thermo_elastic_problem_is_solved_and_written() {
    let output = directory("expansion");
    let problem = format!("{VALIDATION}/cases/free_gradient_block/problem.toml");
    let result = run(&["solve", &problem, "--output", output.to_str().expect("UTF-8"), "--csv"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));

    // α g. The largest component is ux at the far end, 2.3e-5 m.
    let factor = 23e-6 * 200.0;
    for r in thermo_fem_io::read_nodal(output.join("nodal.csv")).expect("nodal values") {
        let [x, y, z] = r.position;
        let exact = [factor / 2.0 * (x * x - y * y - z * z), factor * x * y, factor * x * z];
        let found = r.displacement.expect("a displacement");
        // The mesh file has 16 digits, and the solution loses some of them to the condition of the matrix.
        assert!((0..3).all(|i| (found[i] - exact[i]).abs() < 1e-9 * 2.3e-5), "{r:?}: {exact:?}");
        assert!((r.temperature.expect("a temperature") - 293.15 - 200.0 * x).abs() < 1e-9 * 20.0);
    }
    let vtu = std::fs::read_to_string(output.join("gradient.vtu")).expect("a VTU file");
    assert!(
        vtu.contains("Name=\"T\"") && vtu.contains("Name=\"u\" format=\"binary\" NumberOfComponents=\"3\"")
    );

    let report = report(&output);
    let deformation = &report["cases"]["gradient"]["deformation"];
    // At the corner (0.1, 0.02, 0.02).
    let largest = factor * ((0.0092_f64 / 2.0).powi(2) + 2.0 * 0.002_f64.powi(2)).sqrt();
    assert!(
        (deformation["maximum"].as_f64().expect("a number") / largest - 1.0).abs() < 1e-8,
        "{deformation}"
    );
    let supports = deformation["force"]["supports"].as_object().expect("supports");
    assert!(supports.keys().eq(["p_origin", "p_y", "p_z"]), "{deformation}");
    // Free expansion needs no forces. Full restraint would take E α ΔT W² = 12.9 kN.
    assert!(supports.values().all(|force| vector(force).iter().all(|f| f.abs() < 1e-9 * 12.9e3)));
}

/// A circuit board glued to a housing, with a case of thermal strain alone and one with every kind of mechanical load, against CalculiX on the
/// same mesh. Limits as in the parity test in `validation`, which builds the problem without this file.
#[test]
fn a_bonded_board_is_solved_and_written() {
    let output = directory("bonded-board");
    let problem = format!("{VALIDATION}/cases/bonded_board/problem.toml");
    let result = run(&["solve", &problem, "--output", output.to_str().expect("UTF-8"), "--csv"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let read = |path: &Path| thermo_fem_io::read_nodal(path).expect("nodal values");
    let reference = read(&Path::new(VALIDATION).join("reference/bonded_board/nodal.csv"));
    let found = read(&output.join("nodal.csv"));
    for (case, time) in [("operation", 1.0), ("handling", 2.0)] {
        let expected: HashMap<_, _> = reference
            .iter()
            .filter(|r| r.time == time)
            .map(|r| {
                (r.node, (r.temperature.expect("a temperature"), r.displacement.expect("a displacement")))
            })
            .collect();
        let found: Vec<_> = found.iter().filter(|r| r.case.as_deref() == Some(case)).collect();
        assert!(!found.is_empty() && found.len() == expected.len(), "{case}");
        let length = |u: [f64; 3]| u.iter().map(|v| v * v).sum::<f64>().sqrt();
        let extreme = |f: fn(f64, f64) -> f64| expected.values().map(|v| v.0).reduce(f).expect("values");
        let range = extreme(f64::max) - extreme(f64::min);
        let largest = expected.values().map(|v| length(v.1)).fold(0.0, f64::max);
        for r in found {
            let (temperature, displacement) = expected[&r.node];
            let u = r.displacement.expect("a displacement");
            let difference = length([0, 1, 2].map(|i| u[i] - displacement[i]));
            assert!(difference <= 1e-4 * largest, "{case}, node {}: {difference} m", r.node);
            let difference = r.temperature.expect("a temperature") - temperature;
            assert!(difference.abs() <= 1e-4 * range, "{case}, node {}: {difference} K", r.node);
        }
    }
}

/// Uniform heating of an insulated block: T = T₀ + q t/(ρ c), and with the corner at the origin fixed, u = α (T - T₀) x.
#[test]
fn a_transient_problem_has_a_deformation_at_every_output_time() {
    let output = directory("heating");
    let problem = output.with_extension("toml");
    let text = format!(
        "format = 1\nmesh = '{VALIDATION}/{BLOCK}'\nunused = ['cold', 'hot']\nstress_free = 290\n\
         [materials.m]\nconductivity = 167\ndensity = 2000\nspecific_heat = 1000\nyoung = 70e9\npoisson = 0.33\n\
         expansion = 2e-5\n[regions]\nbody = {{ material = 'm' }}\n\
         [supports]\np_origin = 'fixed'\np_y = [[1, 0, 0], [0, 0, 1]]\np_z = [[1, 0, 0]]\n\
         [transient]\ninitial = 290\noutput_times = [0.0, 10.0, 40.0]\ntolerance = 1e-3\n\
         [cases.on]\nsource = {{ body = 1e6 }}\n"
    );
    std::fs::write(&problem, text).expect("a file");
    let arguments =
        ["solve", problem.to_str().expect("UTF-8"), "--output", output.to_str().expect("UTF-8"), "--csv"];
    let result = run(&arguments);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let records = thermo_fem_io::read_nodal(output.join("nodal.csv")).expect("nodal values");
    assert_eq!(records.iter().filter(|r| r.time == 40.0).count() * 3, records.len());
    for r in records {
        let strain = 2e-5 * 0.5 * r.time;
        let found = r.displacement.expect("a displacement");
        // At most 20 K, 4e-5 m.
        assert!((0..3).all(|i| (found[i] - strain * r.position[i]).abs() < 1e-8 * 4e-5), "{r:?}");
    }
    for (number, time) in [0.0_f64, 10.0, 40.0].iter().enumerate() {
        let report = &report(&output)["cases"]["on"]["outputs"][number];
        // To the far corner.
        let largest = 2e-5 * 0.5 * time * (0.01_f64 + 2.0 * 0.0004).sqrt();
        let found = report["deformation"]["maximum"].as_f64().expect("a number");
        assert!((found - largest).abs() < 1e-8 * 4e-5, "{report}");
        let vtu =
            std::fs::read_to_string(output.join(format!("on-{:04}.vtu", number + 1))).expect("a VTU file");
        assert!(vtu.contains("Name=\"u\""));
    }
}

/// Without conductivities there is no temperature anywhere in the results. All forces are known from the dimensions.
#[test]
fn a_mechanical_problem_is_solved_and_written() {
    let output = directory("mechanical");
    let problem = output.with_extension("toml");
    let text = format!(
        "format = 1\nmesh = '{VALIDATION}/{BLOCK}'\nunused = ['p_origin', 'p_z']\n\
         [materials.m]\ndensity = 2000\nyoung = 70e9\npoisson = 0.33\n[regions]\nbody = {{ material = 'm' }}\n\
         [supports]\ncold = 'fixed'\n\
         [cases.loaded]\npressure = {{ hot = 1e5 }}\ntraction = {{ hot = [0, 5e4, 0] }}\nforce = {{ p_y = [0, 0, 7] }}\n\
         body_force = {{ body = [0, 0, 1e5] }}\ngravity = [0, 0, -10]\n[cases.rest]\n"
    );
    std::fs::write(&problem, text).expect("a file");
    let arguments =
        ["solve", problem.to_str().expect("UTF-8"), "--output", output.to_str().expect("UTF-8"), "--csv"];
    let result = run(&arguments);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let messages = String::from_utf8_lossy(&result.stdout);
    assert!(
        messages.contains("rest: displacement up to 0.000e0 m, von Mises stress up to 0.000e0 Pa\n"),
        "{messages}"
    );

    let report = report(&output);
    let case = &report["cases"]["loaded"];
    assert!(case["temperature"].is_null() && case["heat"].is_null(), "{case}");
    let force = &case["deformation"]["force"];
    // 4e-4 m² at the end, 4e-5 m³.
    for (key, name, expected) in [
        ("pressure", "hot", [-40.0, 0.0, 0.0]),
        ("traction", "hot", [0.0, 20.0, 0.0]),
        ("force", "p_y", [0.0, 0.0, 7.0]),
        ("body_force", "body", [0.0, 0.0, 4.0]),
        ("gravity", "body", [0.0, 0.0, -0.8]),
        ("supports", "cold", [40.0, -20.0, -10.2]),
    ] {
        let found = vector(&force[key][name]);
        assert!((0..3).all(|i| (found[i] - expected[i]).abs() < 1e-8 * 40.0), "{key}: {found:?}");
    }
    assert!(vector(&force["imbalance"]).iter().all(|f| f.abs() < 1e-8 * 40.0), "{force}");
    let records = thermo_fem_io::read_nodal(output.join("nodal.csv")).expect("nodal values");
    assert!(records.iter().all(|r| r.temperature.is_none() && r.displacement.is_some()));
    let vtu = std::fs::read_to_string(output.join("loaded.vtu")).expect("a VTU file");
    assert!(vtu.contains("Name=\"u\"") && !vtu.contains("Name=\"T\""));
}

/// A bar pulled at both ends: the stress is the same everywhere.
#[test]
fn stress_is_written_and_reported() {
    let output = directory("stress");
    let problem = output.with_extension("toml");
    let text = format!(
        "format = 1\nmesh = '{VALIDATION}/{BLOCK}'\n\
         [materials.m]\nyoung = 70e9\npoisson = 0.33\n[regions]\nbody = {{ material = 'm' }}\n\
         [supports]\np_origin = 'fixed'\np_y = [[1, 0, 0], [0, 0, 1]]\np_z = [[1, 0, 0]]\n\
         [cases.pulled]\ntraction = {{ hot = [3e6, 0, 0], cold = [-3e6, 0, 0] }}\n\
         [cases.pushed]\npressure = {{ hot = 2e6, cold = 2e6 }}\n"
    );
    std::fs::write(&problem, text).expect("a file");
    let result =
        run(&["solve", problem.to_str().expect("UTF-8"), "--output", output.to_str().expect("UTF-8")]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let messages = String::from_utf8_lossy(&result.stdout);
    assert!(messages.contains(", von Mises stress up to 3.000e6 Pa\n"), "{messages}");
    let report = report(&output);
    for (case, expected) in [("pulled", [3e6, 0.0, 3e6]), ("pushed", [2e6, -2e6, 0.0])] {
        let stress = &report["cases"][case]["deformation"]["stress"]["body"];
        let found = [&stress["von_mises"], &stress["principal"]["minimum"], &stress["principal"]["maximum"]];
        for (found, expected) in found.iter().zip(expected) {
            assert!((found.as_f64().expect("a number") - expected).abs() < 1e-8 * 3e6, "{case}: {stress}");
        }
    }
    let vtu = std::fs::read_to_string(output.join("pulled.vtu")).expect("a VTU file");
    assert!(vtu.contains("Name=\"stress\" format=\"binary\" NumberOfComponents=\"6\""));
    assert!(vtu.contains("Name=\"von_mises\""));
    let (_, in_elements) = vtu.split_once("<CellData>").expect("values of elements");
    assert!(in_elements.contains("Name=\"element_stress\" format=\"binary\" NumberOfComponents=\"6\""));
    assert!(in_elements.contains("Name=\"element_von_mises\""));
}

/// A bar of silicone held at both ends. The choice of the element reaches the solver: the force is that of the library, and differs from that of standard elements.
#[test]
fn nearly_incompressible_regions_have_their_own_element() {
    use thermo_fem::elastic::{ElasticLoads, ElasticModel, Elastostatics, Formulation, Support, VectorValue};
    let mesh = thermo_fem_io::read_msh(format!("{VALIDATION}/{BLOCK}")).expect("a mesh");
    let [standard, chosen] = [
        ("standard", Formulation::Standard),
        ("nearly_incompressible", Formulation::NearlyIncompressible),
    ]
    .map(|(name, formulation)| {
        let output = directory(name);
        let problem = output.with_extension("toml");
        let text = format!(
            "format = 1\nmesh = '{VALIDATION}/{BLOCK}'\nunused = ['p_origin', 'p_y', 'p_z']\n\
             [materials.silicone]\nyoung = 2e6\nbulk = 1e9\n\
             [regions]\nbody = {{ material = 'silicone', formulation = '{name}' }}\n\
             [supports]\ncold = 'fixed'\nhot = 'fixed'\n[cases.pulled]\ndisplacement = {{ hot = [1e-4, 0, 0] }}\n"
        );
        std::fs::write(&problem, text).expect("a file");
        let result =
            run(&["solve", problem.to_str().expect("UTF-8"), "--output", output.to_str().expect("UTF-8")]);
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        let force = vector(&report(&output)["cases"]["pulled"]["deformation"]["force"]["supports"]["hot"]);

        let elasticity = thermo_fem::material::Elasticity::from_bulk_modulus(2e6, 1e9).expect("stable");
        let model = ElasticModel {
            elasticities: [("body".into(), elasticity)].into(),
            formulations: [("body".into(), formulation)].into(),
            supports: ["cold", "hot"].map(|name| (name.into(), Support::fixed())).into(),
            ..Default::default()
        };
        let problem = Elastostatics::new(&mesh, &model, &thermo_fem::linsolve::SparseCholesky).expect("held");
        let displacements = [("hot".into(), VectorValue::Uniform([1e-4, 0.0, 0.0]))].into();
        let expected = problem.solve(&ElasticLoads { displacements, ..Default::default() }).expect("solved");
        let expected = expected.forces.supports["hot"];
        assert!((0..3).all(|i| (force[i] - expected[i]).abs() <= 1e-8 * expected[0]), "{force:?}, {expected:?}");
        force[0]
    });
    // Close to E A δ / L = 0.8 N, and more, because the ends cannot contract.
    assert!(0.8 < chosen && chosen < 0.95 && standard > 1.01 * chosen, "{standard} N and {chosen} N");
}

/// The temperature is a result of its own: it is kept if the deformation fails, as are the other cases.
#[test]
fn a_deformation_that_fails_costs_no_other_results() {
    let output = directory("conflict");
    let problem = output.with_extension("toml");
    let text = format!(
        "format = 1\nmesh = '{VALIDATION}/{BLOCK}'\nunused = ['hot', 'p_y', 'p_z']\nstress_free = 300\n\
         [materials.m]\nconductivity = 167\nyoung = 70e9\npoisson = 0.33\nexpansion = 2e-5\n\
         [regions]\nbody = {{ material = 'm' }}\n[supports]\ncold = 'fixed'\np_origin = 'fixed'\n\
         [cases.bad]\ntemperature = {{ cold = 300 }}\ndisplacement = {{ p_origin = [1e-6, 0, 0] }}\n\
         [cases.good]\ntemperature = {{ cold = 300 }}\n"
    );
    std::fs::write(&problem, text).expect("a file");
    let arguments = ["solve", problem.to_str().expect("UTF-8"), "--output", output.to_str().expect("UTF-8")];
    let result = run(&arguments);
    let message = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success());
    assert!(
        message.contains("load case `bad`: the supports `cold` and `p_origin` prescribe different"),
        "{message}"
    );
    assert!(message.contains("1 of 2 load cases failed"), "{message}");
    let report = report(&output);
    let (bad, good) = (&report["cases"]["bad"], &report["cases"]["good"]);
    assert!(bad["error"].as_str().is_some_and(|e| e.contains("prescribe different")), "{bad}");
    assert!(bad["temperature"]["maximum"].is_number() && bad["deformation"].is_null(), "{bad}");
    assert!(good["error"].is_null() && good["deformation"]["maximum"].is_number(), "{good}");
    let vtu = |case: &str| std::fs::read_to_string(output.join(format!("{case}.vtu"))).expect("a VTU file");
    assert!(vtu("bad").contains("Name=\"T\"") && !vtu("bad").contains("Name=\"u\""));
    assert!(vtu("good").contains("Name=\"u\""));
}

/// The same in a transient problem: all temperatures are still calculated.
#[test]
fn a_deformation_that_fails_does_not_end_a_transient_case() {
    let output = directory("transient-conflict");
    let problem = output.with_extension("toml");
    let text = format!(
        "format = 1\nmesh = '{VALIDATION}/{BLOCK}'\nunused = ['hot', 'p_y', 'p_z']\nstress_free = 300\n\
         [materials.m]\nconductivity = 167\ndensity = 2000\nspecific_heat = 1000\nyoung = 70e9\npoisson = 0.33\n\
         expansion = 2e-5\n[regions]\nbody = {{ material = 'm' }}\n[supports]\ncold = 'fixed'\np_origin = 'fixed'\n\
         [transient]\ninitial = 300\noutput_times = [0.0, 10.0, 40.0]\ntolerance = 1e-2\n\
         [cases.bad]\nsource = {{ body = 1e6 }}\ndisplacement = {{ p_origin = [1e-6, 0, 0] }}\n"
    );
    std::fs::write(&problem, text).expect("a file");
    let result =
        run(&["solve", problem.to_str().expect("UTF-8"), "--output", output.to_str().expect("UTF-8")]);
    let message = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success());
    assert!(message.contains("load case `bad`: deformation at 0 s: the supports `cold` and"), "{message}");
    let case = &report(&output)["cases"]["bad"];
    let outputs = case["outputs"].as_array().expect("outputs");
    assert_eq!(outputs.len(), 3, "{case}");
    // 1e6 W/m³ for 40 s in 2e6 J/(m³ K).
    let last = outputs[2]["temperature"]["maximum"].as_f64().expect("a number");
    assert!((last - 320.0).abs() < 1e-6 && outputs[2]["deformation"].is_null(), "{case}");
    assert!(case["steps"]["accepted"].is_number(), "{case}");
    assert!(case["error"].as_str().is_some_and(|e| e.contains("prescribe different")), "{case}");
    assert!(output.join("bad-0003.vtu").exists());
}

/// Found before anything is calculated or written.
#[test]
fn a_missing_support_is_reported_as_the_free_motion() {
    let output = directory("loose");
    let problem = output.with_extension("toml");
    let block = std::fs::read_to_string(format!("{VALIDATION}/cases/free_gradient_block/problem.toml"));
    let text = block.expect("a problem file").replace("p_z = [[1.0, 0.0, 0.0]]\n", "");
    let text = text.replace(", p_z = [-9.2e-7, 0.0, 0.0]", "").replace("../..", VALIDATION);
    let text = text.replace("format = 1", "format = 1\nunused = ['p_z']");
    std::fs::write(&problem, text).expect("a file");
    let result =
        run(&["solve", problem.to_str().expect("UTF-8"), "--output", output.to_str().expect("UTF-8")]);
    let message = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success() && !output.exists());
    assert!(message.contains("free to move: rotation about"), "{message}");
}

/// A chip of 20 x 20 x 1 mm on a board of the same size and 2 mm thick, each with a mesh of its own. Everything varies only across the thickness, so all results are known.
#[test]
fn parts_with_meshes_of_their_own_are_solved() {
    const AREA: f64 = 4e-4;
    for (conductance, jump) in [("", 0.0), ("[conductance]\nglue = 5000.0\n", 2.0)] {
        let output = directory(if jump > 0.0 { "parts_joint" } else { "parts" });
        let problem = output.with_extension("toml");
        // Supports on all sides, so that the parts can only become thinner.
        let text = format!(
            "format = 1\nmesh = ['{VALIDATION}/tests/data/tied/board.msh', '{VALIDATION}/tests/data/tied/chip.msh']\n\
             stress_free = 300.0\n\
             [ties]\nglue = {{ dependent = 'chip_bottom', independent = 'board_top' }}\n{conductance}\
             [materials.board]\nconductivity = 20.0\nyoung = 20e9\npoisson = 0.25\nexpansion = 0.0\n\
             [materials.chip]\nconductivity = 150.0\nyoung = 130e9\npoisson = 0.25\nexpansion = 0.0\n\
             [regions]\nboard = {{ material = 'board' }}\nchip = {{ material = 'chip' }}\n\
             [supports]\nboard_bottom = 'fixed'\nboard_x = [[1, 0, 0]]\nchip_x = [[1, 0, 0]]\n\
             board_y = [[0, 1, 0]]\nchip_y = [[0, 1, 0]]\n\
             [cases.operation]\ntemperature = {{ board_bottom = 300.0 }}\nsource = {{ chip = 1e7 }}\n\
             pressure = {{ chip_top = 1e6 }}\n"
        );
        std::fs::write(&problem, text).expect("a file");
        let arguments =
            ["solve", problem.to_str().expect("UTF-8"), "--output", output.to_str().expect("UTF-8"), "--csv"];
        let result = run(&arguments);
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        let messages = String::from_utf8_lossy(&result.stdout);
        assert!(messages.contains("tie glue: 4.0000e-4 m² covered"), "{messages}");
        assert!(!messages.contains("smaller elements"), "{messages}");

        // 1e4 W/m² leave the chip and raise the board by q d / k. Inside the chip, T rises by s d² / (2 k) with the source s.
        let temperature = |z: f64, in_chip: bool| {
            let depth = 0.003 - z;
            if in_chip { 301.0 + jump + 1e7 * (1e-6 - depth * depth) / 300.0 } else { 300.0 + 1e4 * z / 20.0 }
        };
        // Thinner by p d / M with M = E (1 - ν) / ((1 + ν) (1 - 2 ν)) = 1.2 E.
        let sinking = |z: f64| 1e6 * (z.min(0.002) / (1.2 * 20e9) + (z - 0.002).max(0.0) / (1.2 * 130e9));
        let records = thermo_fem_io::read_nodal(output.join("nodal.csv")).expect("nodal values");
        let numbers: std::collections::HashSet<_> = records.iter().map(|r| r.node).collect();
        assert_eq!(numbers.len(), records.len());
        for record in &records {
            let z = record.position[2];
            let (t, u) = (record.temperature.expect("a temperature"), record.displacement.expect("a vector"));
            let is_at_tie = (z - 0.002).abs() < 1e-9;
            let in_chip = z > 0.0021 || (is_at_tie && (t - temperature(z, true)).abs() < 1e-8);
            assert!((t - temperature(z, in_chip)).abs() < 1e-8, "node {}, z = {z}: {t} K", record.node);
            assert!((u[2] + sinking(z)).abs() < 1e-10 * 9e-8, "node {}, z = {z}: {} m", record.node, u[2]);
        }

        let report = report(&output);
        let number = |value: &serde_json::Value| value.as_f64().expect("a number");
        let tie = &report["ties"]["glue"];
        assert_eq!(tie["dependent"], "chip_bottom");
        assert!((number(&tie["covered_area"]) / AREA - 1.0).abs() < 1e-9);
        assert!(number(&tie["largest_gap"]) < 1e-15);
        let case = &report["cases"]["operation"];
        assert!((number(&case["heat"]["ties"]["glue"]) - 1e4 * AREA).abs() < 1e-8, "{case}");
        assert!(case["heat"]["conductance"].as_object().is_some_and(serde_json::Map::is_empty));
        assert!((number(&case["tie_difference"]["glue"]) - jump).abs() < 1e-8, "{case}");
        let deformation = &case["deformation"];
        // The board pushes the chip up.
        let force = vector(&deformation["force"]["ties"]["glue"]);
        assert!((force[2] - 1e6 * AREA).abs() < 1e-6, "{force:?}");
        assert!(number(&deformation["tie_difference"]["glue"]) < 1e-15);
    }
}

/// The heat of a board enters a chip that conducts badly and is cooled at its sides only, in a layer far thinner than the faces.
#[test]
fn a_tie_that_is_too_coarse_is_mentioned() {
    let output = directory("coarse_tie");
    let problem = output.with_extension("toml");
    let text = format!(
        "format = 1\nmesh = ['{VALIDATION}/tests/data/tied/board.msh', '{VALIDATION}/tests/data/tied/chip.msh']\n\
         unused = ['board_x', 'board_y', 'board_bottom', 'chip_x', 'chip_top']\n\
         [ties]\nglue = {{ dependent = 'board_top', independent = 'chip_bottom' }}\n\
         [materials.board]\nconductivity = 1000.0\n[materials.chip]\nconductivity = 0.1\n\
         [regions]\nboard = {{ material = 'board' }}\nchip = {{ material = 'chip' }}\n\
         [cases.operation]\ntemperature = {{ chip_y = 300.0 }}\nsource = {{ board = 1e6 }}\n"
    );
    std::fs::write(&problem, text).expect("a file");
    let arguments = ["solve", problem.to_str().expect("UTF-8"), "--output", output.to_str().expect("UTF-8")];
    let result = run(&arguments);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let messages = String::from_utf8_lossy(&result.stdout);
    let case = &report(&output)["cases"]["operation"];
    assert!(messages.contains("both sides of the tie glue differ by"), "{messages}{case}");
}

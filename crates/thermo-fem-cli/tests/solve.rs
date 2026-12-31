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

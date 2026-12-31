//! Problem files: values with their units, and an error that names the place for everything that cannot be used.

use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::Value;
use thermo_fem_io::{Problem, ProblemError, parse_problem, read_problem};

const VALID: &str = r#"
format = 1
mesh = "part.msh"
unused = ["joint"]

[materials.metal]
conductivity = 167
[materials.board]
conductivity = [20.0, 5.0, 0.4]

[regions]
housing = { material = "metal" }
cover = { material = "metal" }
board = { material = "board", axes = [[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]] }

[convection]
sink = 2500.0

[cases.warm]
ambient = { sink = "15 °C" }
temperature = { base = 293.15 }
flux = { top = -100.0 }
source = { board = 6e5 }

[cases.cold]
ambient = { sink = "-40 degC" }
temperature = { base = "250 K" }
"#;

fn error(from: &str, to: &str) -> String {
    assert_eq!(VALID.matches(from).count(), 1, "{from}");
    match parse_problem(&VALID.replace(from, to)) {
        Err(error) => error.to_string(),
        Ok(problem) => panic!("accepted {to}: {problem:?}"),
    }
}

fn uniform(value: &Value<'_>) -> f64 {
    match value {
        Value::Uniform(value) => *value,
        Value::Function(_) => panic!("a function"),
    }
}

#[test]
fn a_problem_file_is_read_with_its_units() {
    let problem = parse_problem(VALID).expect("valid");
    assert_eq!(problem.mesh.to_str(), Some("part.msh"));
    assert_eq!(problem.unused, ["joint"]);
    assert_eq!(problem.model.conductivities["cover"].tensor()[1], [0.0, 167.0, 0.0]);
    // k = Σ kₘ aₘ aₘᵀ with the axes a₁ = (0.8, 0.6, 0) and a₂ = (-0.6, 0.8, 0): a transposed matrix would give -7.2.
    let board = problem.model.conductivities["board"].tensor();
    let expected = [[14.6, 7.2, 0.0], [7.2, 10.4, 0.0], [0.0, 0.0, 0.4]];
    for (found, expected) in board.iter().flatten().zip(expected.iter().flatten()) {
        assert!((found - expected).abs() < 1e-12, "{board:?}");
    }
    assert_eq!(problem.model.film_coefficients["sink"], 2500.0);
    assert!(problem.model.prescribed.iter().eq(["base"]));

    let [(cold, cold_loads), (warm, warm_loads)] = &problem.cases[..] else { panic!("{:?}", problem.cases) };
    assert_eq!((&cold[..], &warm[..]), ("cold", "warm"));
    assert!((uniform(&warm_loads.ambient["sink"]) - 288.15).abs() < 1e-12);
    assert!((uniform(&cold_loads.ambient["sink"]) - 233.15).abs() < 1e-12);
    assert_eq!(uniform(&warm_loads.temperatures["base"]), 293.15);
    assert_eq!(uniform(&cold_loads.temperatures["base"]), 250.0);
    assert_eq!(uniform(&warm_loads.fluxes["top"]), -100.0);
    assert_eq!(uniform(&warm_loads.sources["board"]), 6e5);
    assert!(cold_loads.fluxes.is_empty() && cold_loads.sources.is_empty());
}

#[test]
fn the_example_in_the_book_is_valid() {
    let book = include_str!("../../../book/src/usage.md");
    let example =
        book.split("```toml\n").nth(1).and_then(|rest| rest.split("```").next()).expect("an example");
    let problem = parse_problem(example).expect("valid");
    assert_eq!((problem.model.conductivities.len(), problem.cases.len()), (2, 1));
}

#[test]
fn syntax_errors_give_the_line() {
    // Line numbers counted in VALID, whose first line is empty.
    for (from, to, line, part) in [
        ("sink = 2500.0", "sink = ", 17, ""),
        ("flux = { top", "fluxes = { top", 22, "fluxes"),
        ("mesh = ", "meshes = ", 3, "meshes"),
        ("conductivity = 167", "conductivity = \"167\"", 7, "a number or a list of three numbers"),
        ("[20.0, 5.0, 0.4]", "[20.0, 5.0]", 9, "a number or a list of three numbers"),
        ("base = 293.15", "base = true", 21, "a number in K or a text such as \"20 °C\""),
    ] {
        let message = error(from, to);
        assert!(message.contains(&format!("line {line}")) && message.contains(part), "{to}: {message}");
    }
    assert!(error("mesh = \"part.msh\"", "").contains("missing field `mesh`"));
    // The version is checked first: another version may have other keys.
    assert_eq!(error("format = 1", "format = 2\nnew = 3"), "format 2 is not supported, only format 1");
}

#[test]
fn values_that_cannot_be_used_are_located() {
    for (from, to, start) in [
        ("conductivity = 167", "conductivity = 0", "materials.metal.conductivity: "),
        ("[20.0, 5.0, 0.4]", "[20.0, nan, 0.4]", "materials.board.conductivity: "),
        ("[0.8, 0.6, 0.0]", "[0.8, 0.8, 0.0]", "regions.board.axes: "),
        ("[0.0, 0.0, 1.0]]", "[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]", "regions.board.axes: "),
        ("[0.8, 0.6, 0.0]", "[0.8, 0.6, 0.0, 5.0]", "regions.board.axes: "),
        ("[0.8, 0.6, 0.0]", "[0.8, 0.6]", "regions.board.axes: "),
        ("cover = { material = \"metal\" }", "cover = { material = \"wood\" }", "regions.cover.material: "),
        ("material = \"board\"", "material = \"metal\"", "materials.board: "),
        ("sink = 2500.0", "sink = -1.0", "convection.sink: "),
        ("\"15 °C\"", "\"15 F\"", "cases.warm.ambient.sink: "),
        ("\"15 °C\"", "\"-300 °C\"", "cases.warm.ambient.sink: "),
        ("\"15 °C\"", "15e400", "cases.warm.ambient.sink: "),
        ("base = 293.15", "base = 0", "cases.warm.temperature.base: "),
        ("-100.0", "inf", "cases.warm.flux.top: "),
        ("6e5", "nan", "cases.warm.source.board: "),
        ("source = { board", "source = { boart", "cases.warm.source.boart: "),
        ("ambient = { sink = \"15 °C\" }", "", "cases.warm.ambient: "),
        ("ambient = { sink = \"15 °C\" }", "ambient = { sink = 1, x = 2 }", "cases.warm.ambient.x: "),
        ("temperature = { base = 293.15 }", "temperature = { bases = 293.15 }", "cases.warm.temperature: "),
        // Case names become file names.
        ("[cases.warm]", "[cases.\"../warm\"]", "cases.../warm: "),
        ("[cases.warm]", "[cases.COLD]", "cases.cold: "),
        ("unused = [\"joint\"]", "unused = [\"sink\"]", "unused: "),
    ] {
        let message = error(from, to);
        // Overflowing numbers may already be refused as syntax.
        assert!(message.starts_with(start) || to == "15e400", "{to}: {message}");
    }
    let no_cases = &VALID[..VALID.find("[cases.warm]").expect("a case")];
    let message = parse_problem(no_cases).expect_err("no case").to_string();
    assert!(message.contains("cases"), "{message}");
}

/// One element with the region `body`, the surfaces `base` and `side`, and a node set.
fn mesh(node_set: &str) -> Mesh {
    Mesh::new(MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        node_tags: vec![1, 2, 3, 4],
        elements: Elements::Tet4(vec![[0, 1, 2, 3]]),
        element_tags: vec![1],
        regions: vec![("body".into(), vec![0])],
        surfaces: vec![
            ("base".into(), Triangles::Tri3(vec![[0, 1, 2]])),
            ("side".into(), Triangles::Tri3(vec![[0, 1, 3]])),
        ],
        node_sets: vec![(node_set.into(), vec![3])],
    })
    .expect("valid mesh")
}

#[test]
fn names_are_those_of_the_mesh() {
    let problem = |unused: &str, region: &str, load: &str| -> Problem {
        let text = format!(
            "format = 1\nmesh = 'm'\nunused = [{unused}]\n[materials.m]\nconductivity = 1\n\
             [regions]\n{region} = {{ material = 'm' }}\n[cases.a]\ntemperature = {{ {load} = 300 }}\n"
        );
        parse_problem(&text).expect("valid")
    };
    let check = |unused, region, load| match problem(unused, region, load).check_names(&mesh("tip")) {
        Ok(()) => String::new(),
        Err(error) => error.to_string(),
    };
    assert_eq!(check("'side', 'tip'", "body", "base"), "");
    assert_eq!(check("'side', 'base'", "body", "tip"), "");
    let missing = "the mesh has surface `side`, which the problem neither uses nor lists in `unused`";
    assert_eq!(check("'tip'", "body", "base"), missing);
    assert!(check("'side'", "body", "base").contains("node set `tip`"));
    assert!(check("'side', 'tip'", "bod", "base").contains("`bod`"));
    assert_eq!(
        check("'side', 'tip'", "body", "bas"),
        "cases.a.temperature: the mesh has no surface or node set `bas`"
    );
    assert_eq!(
        check("'side', 'tip', 'x'", "body", "base"),
        "unused: the mesh has no surface or node set `x`"
    );

    // A flux applies to the surface only, so the node set of this name would go unnoticed.
    let text = VALID.replace("[\"joint\"]", "[]").replace("temperature = { base = 293.15 }", "");
    let text = &text[..text.find("[cases.cold]").expect("a case")];
    let text = text.replace("top = -100.0", "side = -100.0").replace("sink", "base");
    let text = text
        .replace("housing = { material = \"metal\" }\ncover", "body")
        .replace("source = { board = 6e5 }", "");
    let mut flux = parse_problem(&text).expect("valid");
    flux.model.conductivities.remove("board");
    assert!(
        flux.check_names(&mesh("base")).is_err_and(|e| e.to_string().contains("surface and of a node set"))
    );
    let message = flux.check_names(&mesh("side")).expect_err("two groups `side`").to_string();
    assert_eq!(message, "cases.warm.flux: `side` is the name of a surface and of a node set");

    let mut two = problem("'side', 'tip'", "body", "base");
    two.model.conductivities.clear();
    let message = two.check_names(&mesh("tip")).expect_err("no material").to_string();
    assert!(message.contains("region `body`"), "{message}");
}

#[test]
fn the_mesh_path_is_relative_to_the_problem_file() {
    let case = concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation/cases/two_material_block");
    let problem = read_problem(format!("{case}/problem.toml")).expect("valid");
    let mesh = thermo_fem_io::read_msh(&problem.mesh).expect("the mesh of the case");
    problem.check_names(&mesh).expect("the names of the case");

    let missing = read_problem(format!("{case}/missing.toml")).expect_err("no file");
    assert!(matches!(&missing, ProblemError::Io { .. }) && missing.to_string().contains("missing.toml"));
}

//! Problem files: values with their units, and an error that names the place for everything that cannot be used.

use thermo_fem::enclosure::Enclosure;
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem::thermal::Value;
use thermo_fem_io::{Course, Problem, ProblemError, parse_problem, read_problem};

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

fn uniform(value: &Course) -> f64 {
    match value {
        Course::Constant(value) => *value,
        other => panic!("not constant: {other:?}"),
    }
}

#[test]
fn a_problem_file_is_read_with_its_units() {
    let problem = parse_problem(VALID).expect("valid");
    assert_eq!(problem.meshes, [std::path::Path::new("part.msh")]);
    assert_eq!(problem.unused, ["joint"]);
    assert_eq!(problem.model.conductivities["cover"].tensor(300.0).expect("constant")[1], [0.0, 167.0, 0.0]);
    // k = Σ kₘ aₘ aₘᵀ with the axes a₁ = (0.8, 0.6, 0) and a₂ = (-0.6, 0.8, 0): a transposed matrix would give -7.2.
    let board = problem.model.conductivities["board"].tensor(300.0).expect("constant");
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
    let part = |n| book.split("```toml\n").nth(n).and_then(|rest| rest.split("```").next()).expect("a part");
    let simple = "[materials.m]\nconductivity = 1.0\n[regions]\nboard = { material = \"m\" }\n[cases.a]\n";
    let problem = parse_problem(&format!("format = 1\n{}\n{simple}", part(2))).expect("valid");
    assert_eq!((problem.meshes.len(), problem.ties.len(), problem.model.conductances.len()), (2, 1, 1));
    let problem = parse_problem(&format!(
        "format = 1\nmesh = \"block.msh\"\n{}{}",
        simple.replace("[cases.a]\n", ""),
        part(3)
    ));
    let enclosures = problem.expect("valid").model.enclosures;
    assert!(enclosures["fins"].is_open && !enclosures["housing"].is_open);
    let transient = part(4);
    // This part shows only what a transient problem has in addition.
    let materials = "\nformat = 1\nmesh = \"block.msh\"\nregions = { board = { material = \"board\" } }\n";
    let problem = parse_problem(&format!("{materials}{transient}")).expect("valid");
    assert!(problem.transient.is_some());
    let around = |part: &str| {
        format!(
            "format = 1\nmesh = \"block.msh\"\nstress_free = 293.15\n{part}\n[regions]\nbody = {{ material = \"steel\" }}\n\
             [supports]\nbase = \"fixed\"\n[transient]\ninitial = 293.15\noutput_times = [1.0]\ntolerance = 0.1\n\
             [cases.on]\nsource = {{ body = 1.0 }}\n"
        )
    };
    let problem = parse_problem(&around(part(5))).expect("valid");
    let tables = problem.elastic.expect("supports");
    assert!(tables.elasticities["body"].matrix(300.0).is_some());
    assert!(tables.elasticities["body"].matrix(500.0).is_none());
    let problem = parse_problem(&format!("format = 1\nmesh = \"block.msh\"\n{}", part(6))).expect("valid");
    assert_eq!(problem.elastic.expect("supports").supports.len(), 2);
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

/// The entries of a problem file as JSON.
fn json(text: &str) -> serde_json::Value {
    let entries: toml::Table = toml::from_str(text).expect("valid TOML");
    serde_json::to_value(entries).expect("no dates")
}

#[test]
fn a_description_in_another_format_is_the_same_problem() {
    for text in [VALID.to_owned(), TRANSIENT.to_owned(), parts(PARTS, GLUE)] {
        let problem = Problem::from_description(json(&text)).expect("valid");
        assert_eq!(format!("{problem:?}"), format!("{:?}", parse_problem(&text).expect("valid")));
    }
}

/// There are no lines, so the message has the keys.
#[test]
fn errors_in_a_description_name_the_entry() {
    for (pointer, value, expected) in [
        ("/materials/metal/conductivity", "\"x\"", "a number or a list of three numbers"),
        ("/materials/metal/conductivity", "\"x\"", "materials.metal.conductivity"),
        ("/materials/metal/conductivity", "-1.0", "materials.metal.conductivity"),
        ("/convection/sink", "true", "convection.sink"),
        ("/regions/cover", "{}", "regions.cover"),
        ("/regions/cover", "{}", "missing field `material`"),
        ("/regions/cover", "{ \"material\": \"metal\", \"axis\": 1 }", "unknown field `axis`"),
        ("/cases/warm/flux/top", "[1.0]", "cases.warm.flux.top"),
        ("/regions/cover/material", "null", "regions.cover.material: has no value"),
        ("/cases/warm/source", "{ \"board\": null }", "cases.warm.source.board: has no value"),
        ("/materials/board/conductivity", "[20.0, null, 0.4]", "materials.board.conductivity: has no value"),
        ("/format", "2", "format 2 is not supported, only format 1"),
    ] {
        let mut description = json(VALID);
        *description.pointer_mut(pointer).expect(pointer) = serde_json::from_str(value).expect("JSON");
        let message = Problem::from_description(description).expect_err(expected).to_string();
        assert!(message.contains(expected), "{message}\ndoes not contain {expected}");
    }
}

#[test]
fn a_description_without_entries_is_an_error() {
    let message = Problem::from_description(serde_json::json!(null)).expect_err("nothing").to_string();
    assert_eq!(message, "the description has no value");
}

/// Integers stand for physical values as well, also beyond those of TOML.
#[test]
fn large_integers_are_numbers() {
    let mut description = json(VALID);
    description["convection"]["sink"] = u64::MAX.into();
    let problem = Problem::from_description(description).expect("valid");
    assert_eq!(problem.model.film_coefficients["sink"], 2.0_f64.powi(64));
}

#[test]
fn a_mesh_can_come_from_memory() {
    let text = parts(PARTS, GLUE);
    let from_files = parse_problem(&text).expect("valid");
    let data = from_files.meshes.iter().map(|path| thermo_fem_io::read_msh_data(path).expect("a mesh"));
    let data = MeshData::join(data).expect("two parts");
    let mut description = json(&text);
    description.as_object_mut().expect("entries").remove("mesh").expect("files");
    let problem = Problem::from_description(description).expect("valid");
    assert!(problem.meshes.is_empty());
    let mesh = problem.build_mesh(data.clone()).expect("the same mesh");
    let expected = from_files.read_mesh().expect("the mesh");
    assert_eq!((mesh.nodes(), mesh.node_tags()), (expected.nodes(), expected.node_tags()));
    assert_eq!(
        mesh.tie("glue").map(|tie| tie.covered_area()),
        expected.tie("glue").map(|t| t.covered_area())
    );

    let message = problem.read_mesh().expect_err("no files").to_string();
    assert_eq!(message, "mesh: missing, so there is no file to read");
    let mut renamed = data;
    renamed.surfaces.retain(|(name, _)| name != "chip_bottom");
    let message = problem.build_mesh(renamed).expect_err("no such surface").to_string();
    assert_eq!(message, "ties.glue.dependent: the mesh has no surface `chip_bottom`");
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
    let check = |unused, region, load| match problem(unused, region, load).prepare_mesh(mesh("tip")) {
        Ok(_) => String::new(),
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
        flux.prepare_mesh(mesh("base")).is_err_and(|e| e.to_string().contains("surface and of a node set"))
    );
    let message = flux.prepare_mesh(mesh("side")).expect_err("two groups `side`").to_string();
    assert_eq!(message, "cases.warm.flux: `side` is the name of a surface and of a node set");

    let mut two = problem("'side', 'tip'", "body", "base");
    two.model.conductivities.clear();
    let message = two.prepare_mesh(mesh("tip")).expect_err("no material").to_string();
    assert!(message.contains("region `body`"), "{message}");
}

#[test]
fn the_mesh_path_is_relative_to_the_problem_file() {
    let case = concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation/cases/two_material_block");
    let problem = read_problem(format!("{case}/problem.toml")).expect("valid");
    let mesh = thermo_fem_io::read_msh(&problem.meshes[0]).expect("the mesh of the case");
    problem.prepare_mesh(mesh.clone()).expect("the names of the case");

    let missing = read_problem(format!("{case}/missing.toml")).expect_err("no file");
    assert!(matches!(&missing, ProblemError::Io { .. }) && missing.to_string().contains("missing.toml"));
}

const TRANSIENT: &str = r#"
format = 1
mesh = "part.msh"

[materials.metal]
conductivity = 167
density = 2700
specific_heat = 900.0

[regions]
housing = { material = "metal" }

[convection]
sink = 2500.0

[transient]
initial = "20 °C"
output_times = [0.0, 5.0, 60.0]
tolerance = 0.01

[cases.warm]
ambient = { sink = [[0, "15 °C"], [10.0, "25 °C"], [10.0, 300.0], [70.0, 310.0], [70.0, 320.0]] }
temperature = { base = 293.15 }
flux = { top = [[5.0, 0.0], [5, 100.0], [20.0, 50]] }
source = { housing = 6e5 }
"#;

#[test]
fn transient_problems_have_tables_and_output_times() {
    let problem = parse_problem(TRANSIENT).expect("valid");
    let transient = problem.transient.as_ref().expect("transient");
    assert!((transient.initial - 293.15).abs() < 1e-12);
    assert_eq!(transient.output_times, [0.0, 5.0, 60.0]);
    assert_eq!(transient.tolerance, 0.01);
    // 2700 kg/m³ * 900 J/(kg K).
    assert_eq!(transient.capacities["housing"].at(300.0), Some(2.43e6));

    let (_, case) = &problem.cases[0];
    let Course::Table(ambient) = &case.ambient["sink"] else { panic!("{case:?}") };
    let expected = [(0.0, 288.15), (10.0, 298.15), (10.0, 300.0), (70.0, 310.0), (70.0, 320.0)];
    assert_eq!(ambient.len(), expected.len());
    assert!(
        ambient.iter().zip(expected).all(|(a, b)| a.0 == b.0 && (a.1 - b.1).abs() < 1e-12),
        "{ambient:?}"
    );
    let Course::Table(flux) = &case.fluxes["top"] else { panic!("{case:?}") };
    assert_eq!(flux[..], [(5.0, 0.0), (5.0, 100.0), (20.0, 50.0)]);
    assert_eq!(uniform(&case.temperatures["base"]), 293.15);

    // Heat capacities are allowed, but not needed, in a steady problem.
    let steady = VALID.replace("conductivity = 167", "conductivity = 167\ndensity = 2700");
    assert!(parse_problem(&steady).expect("valid").transient.is_none());
}

#[test]
fn unusable_transient_values_are_located() {
    for (from, to, start) in [
        ("density = 2700", "", "materials.metal.density: "),
        ("specific_heat = 900.0", "", "materials.metal.specific_heat: "),
        ("density = 2700", "density = 0", "materials.metal.density: "),
        ("specific_heat = 900.0", "specific_heat = inf", "materials.metal.specific_heat: "),
        ("initial = \"20 °C\"", "initial = \"20 F\"", "transient.initial: "),
        ("initial = \"20 °C\"", "initial = 0", "transient.initial: "),
        ("[0.0, 5.0, 60.0]", "[]", "transient.output_times: "),
        ("[0.0, 5.0, 60.0]", "[0.0]", "transient.output_times: "),
        ("[0.0, 5.0, 60.0]", "[-1.0, 5.0]", "transient.output_times: "),
        ("[0.0, 5.0, 60.0]", "[5.0, 5.0]", "transient.output_times: "),
        ("[0.0, 5.0, 60.0]", "[5.0, 1.0]", "transient.output_times: "),
        ("[0.0, 5.0, 60.0]", "[5.0, inf]", "transient.output_times: "),
        ("tolerance = 0.01", "tolerance = 0.0", "transient.tolerance: "),
        ("tolerance = 0.01", "tolerance = nan", "transient.tolerance: "),
        ("[[5.0, 0.0], [5, 100.0], [20.0, 50]]", "[]", "cases.warm.flux.top: "),
        ("[20.0, 50]", "[20.0]", "cases.warm.flux.top: "),
        ("[20.0, 50]", "[20.0, 50, 60]", "cases.warm.flux.top: "),
        ("[20.0, 50]", "[4.0, 50]", "cases.warm.flux.top: "),
        ("[20.0, 50]", "[5.0, 50]", "cases.warm.flux.top: "),
        ("[20.0, 50]", "[inf, 50]", "cases.warm.flux.top: "),
        ("[20.0, 50]", "[20.0, nan]", "cases.warm.flux.top: "),
        ("[10.0, \"25 °C\"]", "[10.0, \"-300 °C\"]", "cases.warm.ambient.sink: "),
        ("[10.0, \"25 °C\"]", "[\"10 K\", \"25 °C\"]", "cases.warm.ambient.sink: "),
    ] {
        assert_eq!(TRANSIENT.matches(from).count(), 1, "{from}");
        match parse_problem(&TRANSIENT.replace(from, to)) {
            Err(error) => assert!(error.to_string().starts_with(start), "{to}: {error}"),
            Ok(problem) => panic!("accepted {to}: {problem:?}"),
        }
    }
    // A steady solution has no time.
    let message = error("source = { board = 6e5 }", "source = { board = [[0.0, 1.0], [1.0, 2.0]] }");
    assert!(message.starts_with("cases.warm.source.board: ") && message.contains("[transient]"), "{message}");
}

#[test]
fn joints_have_a_conductance() {
    let with = |entry: &str, unused: &str| {
        let text = VALID.replace("unused = [\"joint\"]", unused);
        parse_problem(&text.replace("[convection]", &format!("[conductance]\n{entry}\n\n[convection]")))
    };
    let problem = with("joint = 5000", "").expect("valid");
    assert_eq!(problem.model.conductances["joint"], 5000.0);
    // Zero separates the two sides.
    assert_eq!(with("joint = 0.0", "").expect("valid").model.conductances["joint"], 0.0);
    for value in ["-1.0", "inf", "nan"] {
        let message = with(&format!("joint = {value}"), "").expect_err("not usable").to_string();
        assert!(message.starts_with("conductance.joint: "), "{message}");
    }
    let message = with("joint = 5000.0", "unused = [\"joint\"]").expect_err("used and unused").to_string();
    assert_eq!(message, "unused: `joint` is used in conductance");

    // The name is one of a surface of the mesh, not of a node set.
    let mut problem = with("tip = 5000.0", "").expect("valid");
    problem.model.conductivities = [("body".into(), problem.model.conductivities["housing"].clone())].into();
    let message = problem.prepare_mesh(mesh("tip")).expect_err("a node set").to_string();
    assert!(message.contains("no surface `"), "{message}");
}

#[test]
fn radiating_surfaces_have_an_emissivity_and_surroundings() {
    let with = |emissivity: &str, warm: &str, cold: &str| {
        let text = VALID
            .replace("[convection]", &format!("[radiation]\n{emissivity}\n\n[convection]"))
            .replace("[cases.warm]", &format!("[cases.warm]\n{warm}"))
            .replace("[cases.cold]", &format!("[cases.cold]\n{cold}"));
        parse_problem(&text)
    };
    let (warm, cold) = ("surroundings = { sink = \"20 °C\" }", "surroundings = { sink = 77.0 }");
    // The same surface has convection to air of another temperature.
    let problem = with("sink = 0.85", warm, cold).expect("valid");
    assert_eq!(problem.model.emissivities["sink"], 0.85);
    let [(_, cold_loads), (_, warm_loads)] = &problem.cases[..] else { panic!("{:?}", problem.cases) };
    assert!((uniform(&warm_loads.surroundings["sink"]) - 293.15).abs() < 1e-12);
    assert!((uniform(&warm_loads.ambient["sink"]) - 288.15).abs() < 1e-12);
    assert_eq!(uniform(&cold_loads.surroundings["sink"]), 77.0);
    let loads = warm_loads.loads();
    assert!(matches!(loads.surroundings["sink"], Value::Uniform(t) if (t - 293.15).abs() < 1e-12));

    for (emissivity, warm, start) in [
        ("sink = 0.0", warm, "radiation.sink: "),
        ("sink = 1.01", warm, "radiation.sink: "),
        ("sink = nan", warm, "radiation.sink: "),
        ("sink = 0.85", "", "cases.warm.surroundings: "),
        ("sink = 0.85", "surroundings = { sink = 0.0 }", "cases.warm.surroundings.sink: "),
        ("sink = 0.85", "surroundings = { sink = 300.0, top = 300.0 }", "cases.warm.surroundings.top: "),
        ("joint = 0.85", warm, "cases.cold.surroundings.sink: "),
    ] {
        let message = with(emissivity, warm, cold).expect_err("not usable").to_string();
        assert!(message.starts_with(start), "{emissivity}, {warm}: {message}");
    }
    // A steady solution has no time.
    let course = "surroundings = { sink = [[0.0, 80.0], [60.0, 300.0]] }";
    let message = with("sink = 0.85", course, cold).expect_err("not steady").to_string();
    assert!(
        message.starts_with("cases.warm.surroundings.sink: ") && message.contains("[transient]"),
        "{message}"
    );
    let joint = "surroundings = { joint = 300.0 }";
    let message = with("joint = 0.85", joint, joint).expect_err("used and unused").to_string();
    assert_eq!(message, "unused: `joint` is used in radiation");
}

#[test]
fn enclosures_have_emissivities_and_open_ones_surroundings() {
    let with = |entries: &str, warm: &str, cold: &str| {
        let text = VALID
            .replace("[convection]", &format!("{entries}\n\n[convection]"))
            .replace("[cases.warm]", &format!("[cases.warm]\n{warm}"))
            .replace("[cases.cold]", &format!("[cases.cold]\n{cold}"));
        parse_problem(&text)
    };
    let (warm, cold) = ("surroundings = { duct = \"20 °C\" }", "surroundings = { duct = 77.0 }");
    let two = "[enclosures.housing]\nemissivities = { sink = 0.1 }\n\n[enclosures.duct]\nopen = true\nemissivities = { top = 0.9 }";
    let problem = with(two, warm, cold).expect("valid");
    assert_eq!(problem.model.enclosures["housing"], Enclosure::closed([("sink", 0.1)]));
    assert_eq!(problem.model.enclosures["duct"], Enclosure::open([("top", 0.9)]));
    let [(_, cold_loads), (_, warm_loads)] = &problem.cases[..] else { panic!("{:?}", problem.cases) };
    assert!((uniform(&warm_loads.surroundings["duct"]) - 293.15).abs() < 1e-12);
    assert_eq!(uniform(&cold_loads.surroundings["duct"]), 77.0);

    let duct = |rest: &str| format!("[enclosures.duct]\n{rest}");
    for (entries, warm, start) in [
        (duct("open = true\nemissivities = { top = 0.0 }"), warm, "enclosures.duct.emissivities.top: "),
        (duct("open = true\nemissivities = { top = 1.1 }"), warm, "enclosures.duct.emissivities.top: "),
        (duct("open = true\nemissivities = {}"), warm, "enclosures.duct.emissivities: "),
        (duct("open = true\nemissivities = { top = 0.9 }"), "", "cases.warm.surroundings: "),
        // A closed one has none.
        (duct("emissivities = { top = 0.9 }"), warm, "cases.cold.surroundings.duct: "),
        // Both temperatures would have the same name.
        (
            "[radiation]\nsink = 0.5\n\n[enclosures.sink]\nopen = true\nemissivities = { top = 0.9 }".into(),
            warm,
            "enclosures.sink: ",
        ),
    ] {
        let message = with(&entries, warm, cold).expect_err("not usable").to_string();
        assert!(message.starts_with(start), "{entries}, {warm}: {message}");
    }
    let message = with(&duct("open = true"), warm, cold).expect_err("no emissivities").to_string();
    assert!(message.contains("emissivities"), "{message}");

    let text = "format = 1\nmesh = 'm'\n[materials.m]\nconductivity = 1\n[regions]\nbody = { material = 'm' }\n\
                [enclosures.housing]\nemissivities = { lid = 0.1 }\n[cases.a]\ntemperature = { base = 300 }\n";
    let unknown = parse_problem(text).expect("valid");
    let message = unknown.prepare_mesh(mesh("tip")).expect_err("no such surface").to_string();
    assert!(message.contains("enclosures.housing.emissivities") && message.contains("`lid`"), "{message}");
}

/// Inside one region nothing tells the two sides apart, neither in the nodal results nor for the direction of the heat.
#[test]
fn joints_lie_between_regions() {
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation/cases/pressed_module/problem.toml");
    let mut problem = read_problem(file).expect("valid");
    let mesh = thermo_fem_io::read_msh(&problem.meshes[0]).expect("the mesh of the case");
    let prepared = problem.prepare_mesh(mesh.clone()).expect("a joint between base and layer");
    // Each side of the joint has nodes of its own.
    assert_eq!(prepared, mesh.split(&["seat"]).expect("a joint"));
    assert!(prepared.nodes().len() > mesh.nodes().len());

    // A flux surface has no other side at all.
    let value = problem.model.conductances.remove("seat").expect("the joint");
    problem.model.conductances.insert("lit".into(), value);
    for (_, case) in &mut problem.cases {
        case.fluxes.clear();
    }
    problem.unused = ["seat".into()].into_iter().collect();
    let message = problem.prepare_mesh(mesh.clone()).expect_err("a boundary").to_string();
    assert_eq!(message, "conductance.lit: the surface does not lie between two regions everywhere");
}

#[test]
fn joints_do_not_cut_a_region() {
    use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
    let text = VALID
        .replace("unused = [\"joint\"]", "")
        .replace("[convection]", "[conductance]\njoint = 5.0\n\n[convection]");
    let mut problem = parse_problem(&text).expect("valid");
    let metal = problem.model.conductivities["housing"].clone();
    problem.model.film_coefficients.clear();
    problem.cases.clear();
    for regions in [vec![("body", vec![0, 1])], vec![("lower", vec![0]), ("upper", vec![1])]] {
        problem.model.conductivities =
            regions.iter().map(|(name, _)| ((*name).into(), metal.clone())).collect();
        let is_cut = regions.len() == 1;
        let mesh = Mesh::new(MeshData {
            nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0; 3]],
            node_tags: vec![1, 2, 3, 4, 5],
            elements: Elements::Tet4(vec![[0, 1, 2, 3], [1, 2, 3, 4]]),
            element_tags: vec![1, 2],
            regions: regions.into_iter().map(|(name, elements)| (name.into(), elements)).collect(),
            surfaces: vec![("joint".into(), Triangles::Tri3(vec![[3, 1, 2]]))],
            node_sets: vec![],
        })
        .expect("valid mesh");
        let result = problem.prepare_mesh(mesh.clone());
        assert_eq!(result.is_err_and(|e| e.to_string().starts_with("conductance.joint: ")), is_cut);
    }
}

/// Two parts with a mesh file each, tied to each other.
fn parts(mesh: &str, ties: &str) -> String {
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation/tests/data/tied");
    let mesh = mesh.replace("DATA", data);
    format!(
        "format = 1\nmesh = {mesh}\nunused = ['board_x', 'board_y', 'chip_x', 'chip_y']\n{ties}\n\
         [materials.m]\nconductivity = 20.0\n\
         [regions]\nboard = {{ material = 'm' }}\nchip = {{ material = 'm' }}\n\
         [cases.a]\ntemperature = {{ board_bottom = 300.0, chip_top = 310.0 }}\n"
    )
}

const PARTS: &str = "['DATA/board.msh', 'DATA/chip.msh']";
const GLUE: &str = "[ties]\nglue = { dependent = 'chip_bottom', independent = 'board_top' }";

#[test]
fn parts_are_tied() {
    let ties = "[ties]\nglue = { dependent = 'chip_bottom', independent = 'board_top', max_gap = 1e-4 }\n\
                [conductance]\nglue = 5000.0";
    let problem = parse_problem(&parts(PARTS, ties)).expect("valid");
    assert_eq!(problem.meshes.len(), 2);
    assert_eq!(problem.ties[0].max_gap, Some(1e-4));
    let mesh = problem.read_mesh().expect("two parts");
    let glue = mesh.tie("glue").expect("the tie");
    assert_eq!((glue.dependent(), glue.independent()), ("chip_bottom", "board_top"));
    assert!((glue.covered_area() / 4e-4 - 1.0).abs() < 1e-9);
    // Numbers go on after those of the first file.
    let numbers = |file: &str| {
        let directory = concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation/tests/data/tied");
        thermo_fem_io::read_msh(format!("{directory}/{file}.msh")).expect("a mesh").node_tags().to_vec()
    };
    let [board, chip] = ["board", "chip"].map(numbers);
    let last = board.iter().max().expect("nodes");
    assert!(mesh.node_tags().iter().copied().eq(board.iter().copied().chain(chip.iter().map(|n| n + last))));

    // The mesh must have been built with the ties of the problem.
    let untied = parse_problem(&parts(PARTS, "")).expect("valid");
    let message = untied.prepare_mesh(mesh.clone()).expect_err("no ties").to_string();
    assert_eq!(message, "ties: the tie `glue` of the mesh is missing");
    let mut other = problem;
    other.ties[0].name = "solder".into();
    let message = other.prepare_mesh(mesh).expect_err("another name").to_string();
    assert_eq!(message, "ties.solder: the mesh was built without this tie");
}

#[test]
fn errors_of_parts_are_located() {
    let tie = |dependent: &str, rest: &str| format!("[ties]\nglue = {{ dependent = '{dependent}', {rest} }}");
    let top = "independent = 'board_top'";
    for (mesh, ties, expected) in [
        ("[]", GLUE.to_owned(), "mesh: the list is empty"),
        ("3", GLUE.to_owned(), "expected the path of a mesh file or a list of paths"),
        (PARTS, tie("chip_bottom", ""), "missing field `independent`"),
        (PARTS, tie("chip_bottom", "independent = 'board_top', gap = 1"), "unknown field `gap`"),
        (PARTS, tie("chip", top), "ties.glue.dependent: the mesh has no surface `chip`"),
        (PARTS, tie("chip_x", top), "unused: `chip_x` is used in ties.glue.dependent"),
        (PARTS, GLUE.replace("glue", "chip_x"), "`chip_x`"),
        (PARTS, String::new(), "the mesh of all parts: nodes "),
        (PARTS, "[conductance]\nglue = 1.0".to_owned(), "the mesh of all parts: nodes "),
        ("['DATA/board.msh', 'DATA/board.msh']", GLUE.to_owned(), "the mesh has no surface `chip_bottom`"),
        ("['DATA/board.msh', 'DATA/chip.msh', 'DATA/chip.msh']", GLUE.to_owned(), "the mesh of all parts: "),
        ("['DATA/board.msh', 'DATA/none.msh']", GLUE.to_owned(), "cannot read "),
    ] {
        let message = match parse_problem(&parts(mesh, &ties)) {
            Ok(problem) => problem.read_mesh().expect_err(expected).to_string(),
            Err(error) => error.to_string(),
        };
        assert!(message.contains(expected), "{message}\ndoes not contain {expected}");
    }
}

/// An error inside one file names that file.
#[test]
fn a_damaged_part_is_named() {
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation/tests/data/tied/chip.msh");
    let text = std::fs::read_to_string(source).expect("the mesh");
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("twice.msh");
    std::fs::write(&path, text.replace("\"chip_y\"", "\"chip_x\"")).expect("a file");
    let path = path.to_str().expect("UTF-8");
    let problem = parse_problem(&parts(&PARTS.replace("DATA/chip.msh", path), GLUE)).expect("valid");
    let message = problem.read_mesh().expect_err("two groups `chip_x`").to_string();
    assert!(message.starts_with(path) && message.contains("`chip_x`"), "{message}");
}

/// A mesh file with one linear tetrahedron for each name, whose first three nodes form the surface `NAME_side`.
fn tetrahedra(parts: &[(&str, [[f64; 3]; 4])]) -> String {
    let n = parts.len();
    let mut names = String::new();
    let (mut faces, mut volumes) = (String::new(), String::new());
    let (mut nodes, mut elements) = (String::new(), String::new());
    for (i, (name, corners)) in parts.iter().enumerate() {
        let (k, tags) = (i + 1, [1, 2, 3, 4].map(|corner| 4 * i + corner));
        names += &format!("2 {k} \"{name}_side\"\n3 {k} \"{name}\"\n");
        faces += &format!("{k} 0 0 0 1 1 1 1 {k} 0\n");
        volumes += &format!("{k} 0 0 0 1 1 1 1 {k} 1 {k}\n");
        nodes += &format!("3 {k} 0 4\n{}\n", tags.map(|tag| tag.to_string()).join("\n"));
        nodes += &corners.map(|[x, y, z]| format!("{x} {y} {z}\n")).concat();
        let [a, b, c, d] = tags;
        elements += &format!("2 {k} 2 1\n{} {a} {b} {c}\n3 {k} 4 1\n{} {a} {b} {c} {d}\n", 2 * k - 1, 2 * k);
    }
    format!(
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$PhysicalNames\n{}\n{names}$EndPhysicalNames\n\
         $Entities\n0 0 {n} {n}\n{faces}{volumes}$EndEntities\n\
         $Nodes\n{n} {} 1 {}\n{nodes}$EndNodes\n$Elements\n{} {} 1 {}\n{elements}$EndElements\n",
        2 * n,
        4 * n,
        4 * n,
        2 * n,
        2 * n,
        2 * n
    )
}

/// Two parts of one file touch along an edge, and both are tied to parts of another file, which are too far away. The edge is not the mistake.
#[test]
fn errors_of_ties_do_not_blame_a_file() {
    let directory = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("touching_parts");
    std::fs::create_dir_all(&directory).expect("a directory");
    let corner = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let below = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, -1.0]];
    let far = |x: f64| corner.map(|[a, b, c]| [a + x, b, c - 50.0]);
    let write = |name: &str, parts: &[_]| {
        std::fs::write(directory.join(name), tetrahedra(parts)).expect("a file");
    };
    write("house.msh", &[("floor", corner), ("wall", below)]);
    write("block.msh", &[("left", far(10.0)), ("right", far(20.0))]);
    let file = format!(
        "format = 1\nmesh = ['{0}/house.msh', '{0}/block.msh']\n[ties]\n\
         a = {{ dependent = 'floor_side', independent = 'left_side' }}\n\
         b = {{ dependent = 'wall_side', independent = 'right_side' }}\n[materials.m]\nconductivity = 1.0\n\
         [regions]\nfloor = {{ material = 'm' }}\nwall = {{ material = 'm' }}\nleft = {{ material = 'm' }}\n\
         right = {{ material = 'm' }}\n[cases.a]\nsource = {{ floor = 1.0 }}\n",
        directory.display()
    );
    let error = parse_problem(&file).expect("valid").read_mesh().expect_err("far apart").to_string();
    assert!(error.contains("lies opposite surface") && !error.contains("house.msh"), "{error}");
}

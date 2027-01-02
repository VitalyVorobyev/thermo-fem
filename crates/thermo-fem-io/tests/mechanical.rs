//! Elasticity, supports and mechanical loads in problem files.

use thermo_fem::elastic::{ElasticJoint, Formulation, Support};
use thermo_fem::material::{Elasticity, EngineeringConstants, Expansion, Orientation};
use thermo_fem::mesh::{Elements, Mesh, MeshData, Triangles};
use thermo_fem_io::{Problem, ProblemError, parse_problem};

const VALID: &str = r#"
format = 1
mesh = "part.msh"
stress_free = "20 °C"

[materials.metal]
conductivity = 167.0
density = 2700.0
young = 70e9
poisson = 0.33
expansion = 23e-6
[materials.board]
conductivity = [20.0, 5.0, 0.4]
density = 1850.0
young = [22e9, 19e9, 9e9]
poisson = { 12 = 0.15, 13 = 0.4, 23 = 0.38 }
shear = { 12 = 4e9, 13 = 2.5e9, 23 = 2.2e9 }
expansion = [14e-6, 17e-6, 45e-6]

[regions]
housing = { material = "metal" }
board = { material = "board", axes = [[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]], stress_free = "150 °C" }

[supports]
base = "fixed"
side = [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

[cases.loaded]
temperature = { base = 293.15 }
displacement = { base = [0.0, 0.0, 1e-6] }
pressure = { top = 1e5 }
traction = { side = [0.0, 1e4, 0.0] }
force = { tip = [0.0, 0.0, -1.0] }
body_force = { board = [0.0, -1e3, 0.0] }
gravity = [0.0, 0.0, -9.81]

[cases.warm]
temperature = { base = 320.0 }
"#;

/// The mechanical part alone.
const COLD: &str = r#"
format = 1
mesh = "part.msh"
materials = { metal = { young = 70e9, poisson = 0.33 } }
regions = { body = { material = "metal" } }
supports = { base = "fixed" }
cases = { pushed = { pressure = { side = 1e5 } } }
"#;

fn read(text: &str) -> Problem {
    parse_problem(text).unwrap_or_else(|error| panic!("{error}\n{text}"))
}

fn error(text: &str, from: &str, to: &str) -> String {
    assert_eq!(text.matches(from).count(), 1, "{from}");
    match parse_problem(&text.replace(from, to)) {
        Err(error) => error.to_string(),
        Ok(problem) => panic!("accepted {to}: {problem:?}"),
    }
}

#[test]
fn a_mechanical_problem_is_read_with_its_units() {
    let problem = read(VALID);
    assert!(problem.has_temperature());
    let model = problem.elastic.expect("supports");
    // The columns of the matrix are the axes that the file lists one after another.
    let axes = Orientation::from_matrix([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]).expect("axes");
    // In the order 23, 13, 12.
    let constants = EngineeringConstants {
        young: [22e9, 19e9, 9e9],
        poisson: [0.38, 0.4, 0.15],
        shear: [2.2e9, 2.5e9, 4e9],
    };
    assert_eq!(model.elasticities["board"], Elasticity::orthotropic(&constants, &axes).expect("stable"));
    assert_eq!(model.elasticities["housing"], Elasticity::isotropic(70e9, 0.33).expect("stable"));
    let expansion = Expansion::orthotropic([14e-6, 17e-6, 45e-6], &axes).expect("finite");
    assert_eq!(model.expansions["board"], expansion);
    assert_eq!(model.expansions["housing"], Expansion::isotropic(23e-6).expect("finite"));
    assert_eq!((model.densities["board"], model.densities["housing"]), (1850.0, 2700.0));
    let stress_free = &model.stress_free_temperatures;
    assert!((stress_free["housing"] - 293.15).abs() < 1e-12 && (stress_free["board"] - 423.15).abs() < 1e-12);
    assert_eq!(model.supports["base"], Support::fixed());
    let two = Support::along(&[[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).expect("independent");
    assert_eq!(model.supports["side"], two);

    let [(_, loaded), (_, warm)] = &problem.cases[..] else { panic!("{:?}", problem.cases) };
    let loads = &loaded.mechanical;
    assert_eq!(loads.displacements["base"], [0.0, 0.0, 1e-6]);
    assert_eq!(loads.pressures["top"], 1e5);
    assert_eq!(loads.tractions["side"], [0.0, 1e4, 0.0]);
    assert_eq!(loads.forces["tip"], [0.0, 0.0, -1.0]);
    assert_eq!(loads.body_forces["board"], [0.0, -1e3, 0.0]);
    assert_eq!(loads.gravity, Some([0.0, 0.0, -9.81]));
    assert_eq!(warm.mechanical, Default::default());
}

/// A silicone bond, by Young's modulus and bulk modulus.
#[test]
fn nearly_incompressible_regions_are_read() {
    const METAL: &str = "{ young = 70e9, poisson = 0.33 }";
    const REGION: &str = "material = \"metal\"";
    let silicone = |elasticity: &str, formulation: &str| {
        assert!(COLD.contains(METAL) && COLD.contains(REGION));
        let text = COLD.replace(METAL, &format!("{{ {elasticity} }}"));
        parse_problem(&text.replace(REGION, &format!("{REGION}{formulation}")))
    };
    let chosen = ", formulation = \"nearly_incompressible\"";
    let model = |problem: Problem| problem.elastic.expect("supports");

    let soft = model(silicone("young = 2e6, bulk = 1e9", chosen).expect("valid"));
    assert_eq!(soft.elasticities["body"], Elasticity::from_bulk_modulus(2e6, 1e9).expect("stable"));
    assert_eq!(soft.formulations["body"], Formulation::NearlyIncompressible);
    let standard = ", formulation = \"standard\"";
    let soft = model(silicone("young = 2e6, poisson = 0.499", standard).expect("valid"));
    assert_eq!(soft.formulations["body"], Formulation::Standard);
    // Ordinary materials need no choice, but can have one.
    assert!(model(silicone("young = 2e6, poisson = 0.48", "").expect("valid")).formulations.is_empty());
    assert!(silicone("young = 2e6, bulk = 1e7", "").is_ok());
    assert!(silicone("young = 2e6, poisson = 0.3", chosen).is_ok());

    for (elasticity, formulation, start) in [
        ("young = 2e6, poisson = 0.49", "", "regions.body.formulation: missing"),
        ("young = 2e6, bulk = 1e9", "", "regions.body.formulation: missing"),
        ("young = 2e6, poisson = 0.3", ", formulation = \"hybrid\"", "regions.body.formulation: "),
        ("young = 2e6, poisson = 0.499, bulk = 1e9", chosen, "materials.metal.bulk: "),
        ("bulk = 1e9", chosen, "materials.metal.young: missing"),
        ("young = 2e6, bulk = 2e5", chosen, "materials.metal: "),
        ("young = 2e6, bulk = nan", chosen, "materials.metal: "),
        (
            "young = 2e6, bulk = 1e9, shear = { 12 = 1e6, 13 = 1e6, 23 = 1e6 }",
            chosen,
            "materials.metal.shear: ",
        ),
        ("young = [2e6, 2e6, 2e6], bulk = 1e9", chosen, "materials.metal.bulk: "),
    ] {
        let message = silicone(elasticity, formulation).expect_err(elasticity).to_string();
        assert!(message.starts_with(start), "{elasticity}{formulation}: {message}");
    }
}

#[test]
fn joints_have_a_stiffness() {
    let with = |text: &str, entry: &str| {
        let conductance = if text == VALID { "[conductance]\nglue = 5000.0\n\n" } else { "" };
        let (before, after) = text.split_once("[regions]").unwrap_or((text, ""));
        let (before, after) = match after {
            "" => (before.to_owned(), format!("[stiffness]\n{entry}\n")),
            _ => (before.to_owned(), format!("{conductance}[stiffness]\n{entry}\n\n[regions]{after}")),
        };
        parse_problem(&(before + &after))
    };
    let glue = "glue = { normal = 1e13, tangential = 4e12 }";
    for text in [VALID, COLD] {
        let joints = with(text, glue).expect("valid").elastic.expect("supports").joints;
        assert_eq!(joints["glue"], ElasticJoint { normal: 1e13, tangential: 4e12 });
        assert!(with(text, "glue = { normal = 1, tangential = 0 }").is_ok(), "sliding");
        for (entry, start) in [
            ("glue = { normal = 0.0, tangential = 1.0 }", "stiffness.glue.normal: "),
            ("glue = { normal = inf, tangential = 1.0 }", "stiffness.glue.normal: "),
            ("glue = { normal = 1.0, tangential = -1.0 }", "stiffness.glue.tangential: "),
            ("glue = { normal = 1.0, tangential = nan }", "stiffness.glue.tangential: "),
        ] {
            let message = with(text, entry).expect_err(entry).to_string();
            assert!(message.starts_with(start), "{entry}: {message}");
        }
        for entry in ["glue = { normal = 1.0 }", "glue = 1.0"] {
            assert!(matches!(with(text, entry), Err(ProblemError::Syntax(_))), "{entry}");
        }
    }
    // Its sides can have different temperatures, so a problem with temperatures has to tell how heat passes.
    let message = with(VALID, &glue.replace("glue", "seat")).expect_err("no conductance").to_string();
    assert!(message.starts_with("stiffness.seat: ") && message.contains("`conductance`"), "{message}");
    let tied = COLD.replace("mesh =", "ties = { glue = { dependent = \"a\", independent = \"b\" } }\nmesh =");
    let message = with(&tied, glue).expect_err("a tie").to_string();
    assert!(message.starts_with("stiffness.glue: ") && message.contains("tied"), "{message}");
}

/// The mesh is split where the parts give way, and only between regions.
#[test]
fn meshes_are_split_at_joints_with_a_stiffness() {
    let text = COLD.replace("pressure = { side = 1e5 }", "")
        + "[stiffness]\nglue = { normal = 1.0, tangential = 1.0 }";
    for (regions, is_possible) in [(vec![vec![0], vec![1]], true), (vec![vec![0, 1]], false)] {
        let names: Vec<_> = ["body", "other"].into_iter().take(regions.len()).collect();
        let entries: String =
            names.iter().map(|name| format!("{name} = {{ material = \"metal\" }}, ")).collect();
        let problem = read(&text.replace("body = { material = \"metal\" }", entries.trim_end_matches(", ")));
        let mesh = Mesh::new(MeshData {
            nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0; 3]],
            node_tags: vec![1, 2, 3, 4, 5],
            elements: Elements::Tet4(vec![[0, 1, 2, 3], [1, 2, 3, 4]]),
            element_tags: vec![1, 2],
            regions: names.iter().map(|name| (*name).into()).zip(regions).collect(),
            surfaces: vec![("glue".into(), Triangles::Tri3(vec![[3, 1, 2]]))],
            node_sets: vec![("base".into(), vec![0])],
        })
        .expect("valid mesh");
        let found = problem.prepare_mesh(mesh.clone());
        if is_possible {
            assert_eq!(found.expect("a joint"), mesh.split(&["glue"]).expect("a joint"));
        } else {
            let message = found.expect_err("within a region").to_string();
            assert!(message.starts_with("stiffness.glue: "), "{message}");
        }
    }
}

#[test]
fn a_problem_without_conductivities_is_purely_mechanical() {
    let problem = read(COLD);
    assert!(!problem.has_temperature());
    assert!(problem.elastic.expect("supports").expansions.is_empty());
    for (from, to, start) in [
        ("format = 1", "format = 1\nstress_free = 300", "stress_free: "),
        ("format = 1", "format = 1\nconvection = { top = 10 }", "convection: "),
        ("format = 1", "format = 1\nconductance = { joint = 10 }", "conductance: "),
        ("material = \"metal\"", "material = \"metal\", stress_free = 300", "regions.body.stress_free: "),
        ("pressure = {", "temperature = { base = 300 }, pressure = {", "cases.pushed.temperature: "),
        ("pressure = {", "source = { body = 300 }, pressure = {", "cases.pushed.source: "),
        (
            "format = 1",
            "format = 1\ntransient = { initial = 300, output_times = [1.0], tolerance = 1 }",
            "transient: ",
        ),
    ] {
        let message = error(COLD, from, to);
        let rest = message.strip_prefix(start).unwrap_or_else(|| panic!("{to}: {message}"));
        assert_eq!(rest, "only used for temperatures, which need the conductivity of the materials");
    }
    // One material conducts: then the other must too.
    let other = "metal = { young = 70e9, poisson = 0.33 }, other = { conductivity = 1.0 }";
    let message = error(COLD, "metal = { young = 70e9, poisson = 0.33 }", other);
    assert_eq!(message, "materials.metal.conductivity: missing");
}

#[test]
fn a_problem_without_supports_is_purely_thermal() {
    let supports = "base = \"fixed\"\nside = [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]\n";
    let text = VALID.replace("[supports]\n", "").replace(supports, "");
    let (shared, _) = text.split_once("displacement").expect("loads");
    // Elastic constants may stay in the file, so that one list of materials serves both kinds of problems.
    let thermal = shared.replace("stress_free = \"20 °C\"", "").replace(", stress_free = \"150 °C\"", "");
    assert!(read(&thermal).elastic.is_none());
    for (text, start) in [
        (shared.replace(", stress_free = \"150 °C\"", ""), "stress_free: "),
        (shared.into(), "regions.board.stress_free: "),
        (
            thermal.replace("\"board\", axes", "\"board\", formulation = \"standard\", axes"),
            "regions.board.formulation: ",
        ),
        (
            thermal
                .replace("[regions]", "[stiffness]\nglue = { normal = 1.0, tangential = 1.0 }\n\n[regions]"),
            "stiffness.glue: ",
        ),
        (format!("{thermal}\ngravity = [0.0, 0.0, 1.0]"), "cases.loaded.gravity: "),
        (format!("{thermal}\npressure = {{ top = 1.0 }}"), "cases.loaded.pressure: "),
        (format!("{thermal}\nforce = {{ tip = [0.0, 0.0, 1.0] }}"), "cases.loaded.force: "),
    ] {
        let message = parse_problem(&text).expect_err(start).to_string();
        let rest = message.strip_prefix(start).unwrap_or_else(|| panic!("{start}: {message}"));
        assert_eq!(
            rest,
            "only used for deformation, which needs the section `[supports]` or `inertia_relief = true`"
        );
    }
}

#[test]
fn inertia_relief_takes_the_place_of_supports() {
    let free = COLD
        .replace("supports = { base = \"fixed\" }", "inertia_relief = true")
        .replace("poisson = 0.33", "poisson = 0.33, density = 2700.0");
    let problem = read(&free);
    assert!(problem.inertia_relief && problem.elastic.is_some_and(|model| model.supports.is_empty()));
    assert!(!read(COLD).inertia_relief);
    let off = COLD.replace("supports", "inertia_relief = false\nsupports");
    assert!(read(&off).elastic.is_some_and(|model| !model.supports.is_empty()));

    let with_supports = format!("inertia_relief = true\n{}", COLD.replace("0.33", "0.33, density = 2700.0"));
    for (text, start) in [
        (with_supports, "supports: not possible with `inertia_relief`"),
        (free.replace(", density = 2700.0", ""), "materials.metal.density: missing"),
        (
            free.replace("pressure = { side = 1e5 }", "displacement = { base = [0.0, 0.0, 1e-6] }"),
            "cases.pushed.displacement.base: ",
        ),
    ] {
        let message = parse_problem(&text).expect_err(start).to_string();
        assert!(message.starts_with(start), "{message}");
    }
}

#[test]
fn unusable_mechanical_values_are_located() {
    for (from, to, start) in [
        ("young = 70e9", "", "materials.metal.young: missing"),
        ("poisson = 0.33", "", "materials.metal.poisson: missing"),
        ("poisson = 0.33", "poisson = 0.5", "materials.metal: "),
        ("young = 70e9", "young = -70e9", "materials.metal: "),
        ("young = 70e9", "young = [70e9, 70e9, 70e9]", "materials.metal: `young` and `poisson`"),
        ("young = 70e9", "young = 70e9\nshear = { 12 = 1e9, 13 = 1e9, 23 = 1e9 }", "materials.metal.shear: "),
        ("shear = { 12 = 4e9, 13 = 2.5e9, 23 = 2.2e9 }", "", "materials.board.shear: missing"),
        // The inverse ratio, a common mix-up, makes the stiffness indefinite here.
        ("13 = 0.4", "13 = 1.6", "materials.board: "),
        ("expansion = 23e-6", "", "materials.metal.expansion: missing"),
        ("expansion = 23e-6", "expansion = nan", "materials.metal.expansion: "),
        ("stress_free = \"20 °C\"", "", "stress_free: missing"),
        ("stress_free = \"20 °C\"", "stress_free = -3", "stress_free: "),
        ("\"150 °C\"", "\"150 F\"", "regions.board.stress_free: "),
        ("density = 2700.0", "", "materials.metal.density: missing"),
        ("\"fixed\"", "\"free\"", "supports.base: "),
        ("[[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]", "[]", "supports.side: "),
        ("[[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]", "[[0.0, 0.0, 0.0]]", "supports.side: "),
        ("[[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]", "[[1.0, 1.0]]", "supports.side: "),
        ("[[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]", "[[1.0, 1.0, 0.0, 0.0]]", "supports.side: "),
        ("{ base = [0.0, 0.0, 1e-6] }", "{ tip = [0.0, 0.0, 1e-6] }", "cases.loaded.displacement.tip: "),
        ("top = 1e5", "top = inf", "cases.loaded.pressure.top: "),
        ("[0.0, 1e4, 0.0]", "[0.0, 1e4]", "cases.loaded.traction.side: "),
        ("[0.0, 0.0, -1.0]", "[0.0, 0.0, -1.0, 0.0]", "cases.loaded.force.tip: "),
        ("{ board = [0.0, -1e3, 0.0] }", "{ x = [0.0, -1e3, 0.0] }", "cases.loaded.body_force.x: "),
        ("gravity = [0.0, 0.0, -9.81]", "gravity = [0.0, 0.0, nan]", "cases.loaded.gravity: "),
    ] {
        let message = error(VALID, from, to);
        assert!(message.starts_with(start), "{to}: {message}");
    }
    // Wrong kinds of values are found by the TOML reader, which gives the line.
    for (from, to, part) in [
        ("13 = 0.4, ", "", "expected a number or a table"),
        ("12 = 0.15", "21 = 0.15", "expected a number or a table"),
        ("\"fixed\"", "1.0", "expected \"fixed\" or a list of directions"),
        ("gravity = [0.0, 0.0, -9.81]", "gravity = -9.81", "expected"),
        // The order of a list could be 12, 13, 23 or the also common 23, 13, 12.
        ("{ 12 = 0.15, 13 = 0.4, 23 = 0.38 }", "[0.15, 0.4, 0.38]", "expected a number or a table"),
        ("{ 12 = 4e9, 13 = 2.5e9, 23 = 2.2e9 }", "[4e9, 2.5e9, 2.2e9]", "expected a table"),
        ("{ 12 = 4e9, 13 = 2.5e9, 23 = 2.2e9 }", "{ 12 = 4e9, 13 = 2.5e9 }", "expected a table"),
        ("{ 12 = 4e9, 13 = 2.5e9, 23 = 2.2e9 }", "{ 12 = 4e9, 13 = 2.5e9, 32 = 2.2e9 }", "expected a table"),
    ] {
        let message = error(VALID, from, to);
        assert!(message.contains("line ") && message.contains(part), "{to}: {message}");
    }
}

/// A support cannot move a node at right angles to its directions, so such a component would have no effect.
#[test]
fn displacements_lie_along_the_directions_of_their_support() {
    let displacement = "displacement = { base = [0.0, 0.0, 1e-6] }";
    let side = |vector: &str| VALID.replace(displacement, &format!("displacement = {{ side = {vector} }}"));
    // The support holds (1, 1, 0) and z; the second vector has the rounding of numbers typed by hand.
    for vector in ["[2e-6, 2e-6, -5e-6]", "[0.7071e-6, 0.7072e-6, 0.0]", "[0.0, 0.0, 0.0]"] {
        read(&side(vector));
    }
    for vector in ["[1e-6, 0.0, 0.0]", "[1e-6, -1e-6, 0.0]", "[1e-6, 1.01e-6, 0.0]", "[1e-200, 0.0, 0.0]"] {
        let message = parse_problem(&side(vector)).expect_err(vector).to_string();
        assert!(
            message.starts_with("cases.loaded.displacement.side: the support does not hold"),
            "{message}"
        );
    }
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
fn mechanical_names_are_those_of_the_mesh() {
    let check = |from: &str, to: &str, node_set| {
        assert!(from.is_empty() || COLD.matches(from).count() == 1, "{from}");
        let text = if from.is_empty() { COLD.to_owned() } else { COLD.replace(from, to) };
        read(&text).prepare_mesh(mesh(node_set)).err().map(|e| e.to_string()).unwrap_or_default()
    };
    let force = |name: &str| format!("force = {{ {name} = [0.0, 0.0, 1.0] }}, pressure = {{");
    assert_eq!(check("pressure = {", &force("tip"), "tip"), "");
    assert!(check("", "", "tip").contains("node set `tip`"));
    // A force acts on nodes, a pressure on an area.
    assert_eq!(
        check("pressure = {", &force("base"), "tip"),
        "cases.pushed.force: the mesh has no node set `base`"
    );
    assert_eq!(
        check("side = 1e5", "tip = 1e5", "tip"),
        "cases.pushed.pressure: the mesh has no surface `tip`"
    );
    assert_eq!(
        check("base = \"fixed\"", "bas = \"fixed\"", "tip"),
        "supports: the mesh has no surface or node set `bas`"
    );
    assert_eq!(check("", "", "base"), "supports: `base` is the name of a surface and of a node set");
    assert_eq!(check("body = {", "bod = {", "tip"), "regions: the mesh has no region `bod`");
    let message = error(COLD, "format = 1", "format = 1\nunused = ['base']");
    assert_eq!(message, "unused: `base` is used in supports");
}

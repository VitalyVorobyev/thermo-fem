//! Material properties over temperature in problem files.

use thermo_fem::elastic::Formulation;
use thermo_fem::material::{
    Conductivity, Elasticity, EngineeringConstants, Expansion, HeatCapacity, Orientation,
};
use thermo_fem_io::{Problem, parse_problem};

/// A transient problem with one region, whose material has the given entries.
fn problem(material: &str, region: &str) -> Result<Problem, String> {
    let text = format!(
        "format = 1\nmesh = \"body.msh\"\nstress_free = \"20 °C\"\n\
         [transient]\ninitial = 300.0\noutput_times = [1.0]\ntolerance = 0.1\n\
         [materials.metal]\n{material}\n[regions]\nbody = {{ material = \"metal\" {region} }}\n\
         [supports]\nbase = \"fixed\"\n[cases.on]\nsource = {{ body = 1.0 }}\n"
    );
    parse_problem(&text).map_err(|error| error.to_string())
}

const CONSTANTS: [&str; 6] = [
    "conductivity = 10.0",
    "density = 2000.0",
    "specific_heat = 500.0",
    "young = 70e9",
    "poisson = 0.3",
    "expansion = 1e-5",
];

/// The constants with some entries replaced, or added if there is none of the same key.
fn with(entries: &[&str]) -> String {
    let key = |entry: &str| entry.split(' ').next().unwrap_or_default().to_owned();
    let kept = CONSTANTS.iter().filter(|entry| entries.iter().all(|new| key(new) != key(entry)));
    kept.chain(entries).copied().collect::<Vec<_>>().join("\n")
}

fn isotropic(young: f64, poisson: f64) -> Elasticity {
    Elasticity::isotropic(young, poisson).expect("valid")
}

/// Every property as a table, with temperatures in both notations.
#[test]
fn tables_are_read_with_their_units() {
    let entries = [
        "conductivity = [[\"0 °C\", 167.0], [373.15, 175.0]]",
        "specific_heat = [[273.15, 880.0], [\"400 K\", 950.0]]",
        "young = [[200.0, 72e9], [400.0, 60e9]]",
        "poisson = [[200.0, 0.33], [400.0, 0.35]]",
        "expansion = { reference = \"20 °C\", table = [[\"0 °C\", 20e-6], [400, 24e-6]] }",
    ];
    let problem = problem(&with(&entries), "").expect("valid");
    let of = |value| Conductivity::isotropic(value).expect("valid");
    let expected = Conductivity::table([(273.15, of(167.0)), (373.15, of(175.0))]).expect("ascending");
    assert_eq!(problem.model.conductivities["body"], expected);
    let expected = HeatCapacity::table([(273.15, 2000.0 * 880.0), (400.0, 2000.0 * 950.0)]).expect("valid");
    assert_eq!(problem.transient.expect("transient").capacities["body"], expected);
    let elastic = problem.elastic.expect("supports");
    let expected = Elasticity::table([(200.0, isotropic(72e9, 0.33)), (400.0, isotropic(60e9, 0.35))]);
    assert_eq!(elastic.elasticities["body"], expected.expect("ascending"));
    let of = |value| Expansion::isotropic(value).expect("finite");
    let expected = Expansion::table(293.15, [(273.15, of(20e-6)), (400.0, of(24e-6))]).expect("ascending");
    assert_eq!(elastic.expansions["body"], expected);
}

/// Values along the material axes have the same form in a table as alone.
#[test]
fn orthotropic_tables_follow_the_axes() {
    let entries = [
        "conductivity = [[200.0, [20.0, 5.0, 0.4]], [400.0, [18.0, 4.0, 0.3]]]",
        "young = [[200.0, [22e9, 19e9, 9e9]], [400.0, [20e9, 17e9, 5e9]]]",
        "poisson = { 12 = 0.15, 13 = 0.4, 23 = 0.38 }",
        "shear = [[200.0, { 12 = 4e9, 13 = 2.5e9, 23 = 2.2e9 }], [400.0, { 12 = 3e9, 13 = 1.5e9, 23 = 1.2e9 }]]",
        "expansion = { table = [[200.0, [14e-6, 17e-6, 45e-6]], [400.0, [15e-6, 18e-6, 60e-6]]], reference = 293.15 }",
    ];
    let axes = ", axes = [[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]";
    let problem = problem(&with(&entries), axes).expect("valid");
    let turned =
        Orientation::from_matrix([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]).expect("a rotation");
    let expected = Conductivity::orthotropic([18.0, 4.0, 0.3], &turned).expect("valid");
    assert_eq!(problem.model.conductivities["body"].tensor(400.0), expected.tensor(400.0));
    let elastic = problem.elastic.expect("supports");
    for (temperature, young, shear) in
        [(200.0, [22e9, 19e9, 9e9], [2.2e9, 2.5e9, 4e9]), (400.0, [20e9, 17e9, 5e9], [1.2e9, 1.5e9, 3e9])]
    {
        let constants = EngineeringConstants { young, poisson: [0.38, 0.4, 0.15], shear };
        let expected = Elasticity::orthotropic(&constants, &turned).expect("valid");
        assert_eq!(elastic.elasticities["body"].matrix(temperature), expected.matrix(temperature));
    }
    let expected = Expansion::orthotropic([15e-6, 18e-6, 60e-6], &turned).expect("finite");
    assert_eq!(elastic.expansions["body"].tensor(400.0), expected.tensor(400.0));
}

/// Young's modulus and Poisson's ratio can have different temperatures, or only one of them a table. Each stays linear between its own entries, and the elasticity is known where both are.
#[test]
fn elastic_constants_can_have_tables_of_their_own() {
    let entries =
        ["young = [[200.0, 80e9], [300.0, 70e9], [500.0, 50e9]]", "poisson = [[250.0, 0.30], [450.0, 0.34]]"];
    let elastic = problem(&with(&entries), "").expect("valid").elastic.expect("supports");
    let found = &elastic.elasticities["body"];
    for (temperature, young, poisson) in [
        (250.0, 75e9, 0.30),
        (275.0, 72.5e9, 0.305),
        (300.0, 70e9, 0.31),
        (400.0, 60e9, 0.33),
        (450.0, 55e9, 0.34),
    ] {
        let (found, expected) = (
            found.matrix(temperature).expect("inside"),
            isotropic(young, poisson).matrix(0.0).expect("constant"),
        );
        for (found, expected) in found.as_flattened().iter().zip(expected.as_flattened()) {
            assert!(
                (found - expected).abs() < 1e-12 * 1e11,
                "{temperature} K: {found} instead of {expected}"
            );
        }
    }
    assert_eq!([249.0, 451.0].map(|t| found.matrix(t)), [None, None]);

    let elastic = problem(&with(&["young = [[200.0, 80e9], [300.0, 70e9]]"]), "").expect("valid").elastic;
    let expected = Elasticity::table([(200.0, isotropic(80e9, 0.3)), (300.0, isotropic(70e9, 0.3))]);
    assert_eq!(elastic.expect("supports").elasticities["body"], expected.expect("ascending"));
}

/// One temperature with a Poisson's ratio close to 0.5 is enough to need the choice of an element.
#[test]
fn the_largest_poisson_ratio_decides_about_the_formulation() {
    let material = with(&["poisson = [[200.0, 0.45], [300.0, 0.495], [400.0, 0.48]]"]);
    let error = problem(&material, "").expect_err("no formulation");
    assert!(error.contains("regions.body.formulation"), "{error}");
    let elastic = problem(&material, ", formulation = \"nearly_incompressible\"").expect("valid").elastic;
    assert_eq!(elastic.expect("supports").formulations["body"], Formulation::NearlyIncompressible);
}

#[test]
fn unusable_tables_name_the_entry() {
    for (entry, at, problem_found) in [
        (
            "expansion = { reference = 293.15, table = [[200.0, 1e-5], [400.0, 2e-5]], kind = \"secant\" }",
            "materials.metal.expansion",
            "unknown key `kind`",
        ),
        ("conductivity = [[300.0, 1.0]]", "materials.metal.conductivity", "at least two temperatures"),
        ("conductivity = [[300.0, 1.0], [300.0, 2.0]]", "materials.metal.conductivity", "must ascend"),
        ("conductivity = [[300.0, 1.0], [\"20 °C\", 2.0]]", "materials.metal.conductivity", "must ascend"),
        (
            "conductivity = [[300.0, 1.0, 5.0], [400.0, 2.0]]",
            "materials.metal.conductivity",
            "pairs [temperature, value]",
        ),
        (
            "conductivity = [[300.0, 1.0], [400.0, [1.0, 2.0, 3.0]]]",
            "materials.metal.conductivity",
            "same form",
        ),
        (
            "conductivity = [[300.0, 1.0], [400.0, \"2\"]]",
            "materials.metal.conductivity",
            "three numbers at 400 K",
        ),
        ("conductivity = [[300.0, 1.0], [400.0, -2.0]]", "materials.metal.conductivity", "positive"),
        (
            "conductivity = [[0.0, 1.0], [400.0, 2.0]]",
            "materials.metal.conductivity",
            "not an absolute temperature",
        ),
        ("conductivity = [1.0, 2.0]", "materials.metal.conductivity", "list of pairs [temperature, value]"),
        ("specific_heat = [[300.0, 1.0], [400.0, 0.0]]", "materials.metal.specific_heat", "positive"),
        ("young = [[300.0, 1e9], [400.0, -1e9]]", "materials.metal", "positive"),
        ("density = [[300.0, 1.0], [400.0, 2.0]]", "density", "f64"),
        ("expansion = [[300.0, 1e-5], [400.0, 2e-5]]", "materials.metal.expansion", "reference = \"20 °C\""),
        ("expansion = { table = [[300.0, 1e-5], [400.0, 2e-5]] }", "materials.metal.expansion", "reference"),
        (
            "expansion = { reference = -5.0, table = [[300.0, 1e-5], [400.0, 2e-5]] }",
            "materials.metal.expansion",
            "absolute",
        ),
    ] {
        let error = problem(&with(&[entry]), "").expect_err(entry);
        println!("{error}\n");
        let key = at.rsplit('.').next().unwrap_or_default();
        assert!(error.contains(at) || error.contains(&format!("{key} =")), "{entry}: {error}");
        assert!(error.contains(problem_found), "{entry}: {error}");
    }
    // E1 and E2 cross, and with Poisson's ratio 0.9, this is impossible at the end.
    let laminate = [
        "young = [[200.0, [22e9, 19e9, 9e9]], [400.0, [1e9, 40e9, 9e9]]]",
        "poisson = { 12 = 0.9, 13 = 0.1, 23 = 0.1 }",
        "shear = { 12 = 4e9, 13 = 2.5e9, 23 = 2.2e9 }",
    ];
    let error = problem(&with(&laminate), "").expect_err("impossible at 400 K");
    assert!(error.contains("materials.metal") && error.contains("at 400 K: "), "{error}");
    // The stress-free temperature is 20 °C.
    let cold = "expansion = { reference = 300.0, table = [[300.0, 1e-5], [400.0, 2e-5]] }";
    let error = problem(&with(&[cold]), "").expect_err("the stress-free temperature is outside");
    assert!(error.contains("stress_free") && error.contains("293.15 K is outside"), "{error}");
    let error = problem(&with(&[cold]), ", stress_free = 290.0").expect_err("its own is outside too");
    assert!(error.contains("regions.body.stress_free") && error.contains("290 K is outside"), "{error}");
    let error = problem(&with(&["young = inf"]), "").expect_err("infinite");
    assert!(error.contains("not inf"), "{error}");
    let apart = ["young = [[200.0, 2e9], [300.0, 1e9]]", "poisson = [[300.0, 0.3], [400.0, 0.3]]"];
    let error = problem(&with(&apart), "").expect_err("no common range");
    assert!(error.contains("no temperatures in common"), "{error}");
    // The elasticity does not need the wrong values, because the other table does not reach their temperatures.
    for (entries, at, problem_found) in [
        (
            ["young = [[200.0, 0.0], [300.0, 70e9]]", "poisson = [[250.0, 0.3], [300.0, 0.3]]"],
            "materials.metal.young",
            "at 200 K must be positive",
        ),
        (
            [
                "young = [[200.0, 80e9], [300.0, 70e9]]",
                "poisson = [[250.0, 0.3], [300.0, 0.3], [400.0, 0.5]]",
            ],
            "materials.metal.poisson",
            "at 400 K must be between -1 and 0.5",
        ),
    ] {
        let error = problem(&with(&entries), "").expect_err("an impossible value");
        assert!(error.contains(at) && error.contains(problem_found), "{error}");
    }
    let mechanical = "format = 1\nmesh = \"body.msh\"\n[materials.metal]\nyoung = [[200.0, 2e9], [300.0, 1e9]]\npoisson = 0.3\n\
         [regions]\nbody = { material = \"metal\" }\n[supports]\nbase = \"fixed\"\n[cases.on]\ngravity = [0.0, 0.0, -9.81]\n";
    let error = parse_problem(mechanical).expect_err("no temperature").to_string();
    assert!(error.contains("materials.metal.young"), "{error}");
}

//! Nodal result files and checks of the VTU writer. The content of VTU files is checked with an
//! independent reader, see `validation/check_vtu.py`.

use thermo_fem::mesh::{Elements, Mesh, MeshData};
use thermo_fem::recover::RegionStress;
use thermo_fem_io::{Field, FieldValues, NodalRecord, format_nodal, parse_nodal, write_vtu};

fn record() -> NodalRecord {
    NodalRecord {
        time: 0.0,
        node: 7,
        position: [0.1, 0.2, 0.3],
        temperature: None,
        displacement: None,
        case: None,
        region: None,
    }
}

#[test]
fn nodal_files_have_the_documented_columns() {
    let full = NodalRecord {
        time: 1.5,
        temperature: Some(293.15),
        displacement: Some([1e-6, 0.0, -2.5e-6]),
        case: Some("load, side".into()),
        region: Some("lens \"1\"".into()),
        ..record()
    };
    let text = format_nodal(&[record(), full]).expect("valid names");
    assert_eq!(
        text,
        "time,node,x,y,z,T,ux,uy,uz,case,region\n\
         0.0,7,0.1,0.2,0.3,,,,,,\n\
         1.5,7,0.1,0.2,0.3,293.15,1e-6,0.0,-2.5e-6,\"load, side\",\"lens \"\"1\"\"\"\n"
    );
}

#[test]
fn nodal_values_survive_a_round_trip_bit_for_bit() {
    let records: Vec<_> = [1.0 / 3.0, f64::MIN_POSITIVE, 1.234_567_890_123_456_7e300, -0.0]
        .into_iter()
        .map(|v| NodalRecord {
            time: v,
            node: u64::MAX,
            position: [v, -v, v / 7.0],
            temperature: Some(v),
            displacement: Some([v, v / 3.0, -v]),
            case: Some("a b".into()),
            region: Some("lens \"1\", BK7".into()),
        })
        .collect();
    let read = parse_nodal(&format_nodal(&records).expect("valid names")).expect("valid file");
    assert_eq!(read, records);
    assert!(read[3].time.is_sign_negative());
}

#[test]
fn malformed_nodal_files_give_the_line() {
    let header = "time,node,x,y,z,T,ux,uy,uz";
    let cases = [
        ("", "line 1: expected the columns"),
        ("time,node,x,y,z,T\n", "line 1: expected the columns"),
        (",,,,,,,,", "line 3: column time: `` is not a finite number"),
        ("0,1,0,0,0,,,", "line 3: too few columns"),
        ("0,1,0,0,0,,,,,", "line 3: too many columns"),
        ("0,1.5,0,0,0,,,,", "line 3: `1.5` is not a node tag"),
        ("0,1,0,NaN,0,,,,", "line 3: column y: `NaN` is not a finite number"),
        ("0,1,0,0,0,x,,,", "line 3: column T: `x` is not a finite number"),
        ("0,1,0,0,0,,1,,2", "line 3: the displacement is incomplete"),
        ("0,1,0,0,\"0,,,,", "line 3: a quotation mark is not closed"),
        ("0,1,0,0,\"0\"0,,,,", "line 3: expected a comma after a quotation mark"),
    ];
    for (text, expected) in cases {
        let text = if expected.contains("line 1") {
            text.into()
        } else {
            format!("{header}\n0,1,0,0,0,,,,\n{text}\n")
        };
        let error = parse_nodal(&text).expect_err(expected).to_string();
        assert!(error.starts_with(expected), "`{error}` instead of `{expected}`");
    }
}

/// A failed calculation must not look like a result.
#[test]
fn unusable_nodal_values_are_not_written() {
    let error = |record| format_nodal(&[record]).expect_err("invalid record").to_string();
    for name in ["", "a\nb"] {
        assert!(error(NodalRecord { case: Some(name.into()), ..record() }).starts_with("the name "));
    }
    let expected = "node 7: a value is not finite";
    assert_eq!(error(NodalRecord { time: f64::INFINITY, ..record() }), expected);
    assert_eq!(error(NodalRecord { position: [0.0, f64::NAN, 0.0], ..record() }), expected);
    assert_eq!(error(NodalRecord { temperature: Some(f64::NAN), ..record() }), expected);
    assert_eq!(
        error(NodalRecord { displacement: Some([0.0, 0.0, f64::NEG_INFINITY]), ..record() }),
        expected
    );
}

#[test]
fn vtu_fields_must_fit_the_mesh() {
    let mesh = Mesh::new(MeshData {
        nodes: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        node_tags: vec![1, 2, 3, 4],
        elements: Elements::Tet4(vec![[0, 1, 2, 3]]),
        element_tags: vec![1],
        regions: vec![("body".into(), vec![0])],
        surfaces: vec![],
        node_sets: vec![],
    })
    .expect("valid mesh");
    let scalar = |name, values| Field { name, values: FieldValues::Scalar(values) };
    // Checked before the file is touched, so the invalid path does not matter.
    let error = |nodes: &[Field], elements: &[Field]| {
        write_vtu("no/such/directory/x.vtu", &mesh, nodes, elements).expect_err("invalid").to_string()
    };
    assert_eq!(error(&[scalar("T", &[1.0; 3])], &[]), "field `T` has 3 values for 4 nodes");
    assert_eq!(error(&[], &[scalar("q", &[1.0; 4])]), "field `q` has 4 values for 1 elements");
    assert_eq!(
        error(&[scalar("T", &[1.0; 4]), scalar("T", &[1.0; 4])], &[]),
        "there are two fields called `T` on the nodes"
    );
    assert_eq!(
        error(&[], &[scalar("region", &[1.0])]),
        "there are two fields called `region` on the elements"
    );
    // XML cannot hold control characters.
    for name in ["", "T\u{0}", "a\tb"] {
        let message = error(&[scalar(name, &[1.0; 4])], &[]);
        assert_eq!(message, format!("the field name {name:?} is empty or contains control characters"));
    }
    assert!(error(&[], &[]).starts_with("cannot write no/such/directory/x.vtu: "));
    // Stress belongs to all nodes of every region.
    let whole = RegionStress { nodes: vec![0, 1, 2, 3], values: vec![[1.0; 6]; 4] };
    let part = RegionStress { nodes: vec![0, 1, 2], values: vec![[1.0; 6]; 3] };
    let short = RegionStress { values: vec![[1.0; 6]; 3], ..whole.clone() };
    let expected = "field `stress` must have the stress at all nodes of every region";
    for regions in [&[][..], &[part][..], &[short][..], &[whole.clone(), whole.clone()][..]] {
        let field = Field { name: "stress", values: FieldValues::Stress(regions) };
        assert_eq!(error(&[field], &[]), expected);
    }
    let whole = [whole];
    let field = Field { name: "stress", values: FieldValues::VonMises(&whole) };
    assert_eq!(error(&[], &[field]), expected);
    assert!(error(&[field], &[]).starts_with("cannot write no/such/directory/x.vtu: "));
}

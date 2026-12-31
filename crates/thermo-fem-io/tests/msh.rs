//! Reading of `.msh` files: encodings, groups and errors.

use thermo_fem::mesh::{Elements, Face};
use thermo_fem_io::{Location, MshError, parse_msh};

/// One tetrahedron with every kind of group and a node that only the geometry uses.
const TETRAHEDRON: &str = r#"$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
4
0 1 "support"
1 2 "edge line"
2 3 "bottom"
3 4 "body"
$EndPhysicalNames
$Entities
2 1 1 1
1 0 0 0 1 1
2 5 5 5 0
1 0 0 0 1 0 0 1 2 2 1 -2
1 0 0 0 1 1 0 1 -3 1 1
1 0 0 0 1 1 1 1 4 1 1
$EndEntities
$Nodes
3 5 1 9
0 1 0 1
1
0 0 0
0 2 0 1
9
5 5 5
2 1 1 3
2
3
4
1 0 0 0.5 0.5
0 1 0 0.5 0.5
0 0 1 0.5 0.5
$EndNodes
$Elements
5 5 1 5
0 1 15 1
1 1
0 2 15 1
2 9
1 1 1 1
3 1 2
2 1 2 1
4 1 2 3
3 1 4 1
5 1 2 3 4
$EndElements
"#;

/// The numbers of `TETRAHEDRON` after its physical names in binary form. The type of each number
/// follows from the format description: `i` int, `s` size_t, `d` double.
fn binary(big_endian: bool) -> Vec<u8> {
    let types = [
        ("$Entities", "ssss idddsi iddds iddddddsisii iddddddsisi iddddddsisi"),
        ("$Nodes", "ssss iiis s ddd iiis s ddd iiis sss ddddd ddddd ddddd"),
        ("$Elements", "ssss iiis ss iiis ss iiis sss iiis ssss iiis sssss"),
    ];
    let start = TETRAHEDRON.find("$EndMeshFormat").expect("marker");
    let entities = TETRAHEDRON.find("$Entities").expect("marker");
    let mut out = b"$MeshFormat\n4.1 1 8\n".to_vec();
    out.extend(if big_endian { 1_i32.to_be_bytes() } else { 1_i32.to_le_bytes() });
    out.push(b'\n');
    out.extend(TETRAHEDRON[start..entities].bytes());
    for (section, types) in types {
        let body = TETRAHEDRON.split_once(&format!("{section}\n")).expect("section").1;
        let numbers = body.split('$').next().expect("body").split_whitespace();
        let types = types.chars().filter(|c| !c.is_whitespace());
        assert_eq!(numbers.clone().count(), types.clone().count(), "{section}");
        out.extend(format!("{section}\n").bytes());
        for (number, kind) in numbers.zip(types) {
            let little: Vec<u8> = match kind {
                'i' => number.parse::<i32>().expect("int").to_le_bytes().to_vec(),
                's' => number.parse::<u64>().expect("size").to_le_bytes().to_vec(),
                _ => number.parse::<f64>().expect("double").to_le_bytes().to_vec(),
            };
            if big_endian { out.extend(little.iter().rev()) } else { out.extend(little) }
        }
        out.extend(format!("\n$End{}\n", &section[1..]).bytes());
    }
    out
}

#[test]
fn groups_become_named_parts() {
    let mesh = parse_msh(TETRAHEDRON.as_bytes()).expect("valid file");
    // Node 9 is not part of the volume mesh.
    assert_eq!(mesh.node_tags(), [1, 2, 3, 4]);
    assert_eq!(mesh.nodes()[3], [0.0, 0.0, 1.0]);
    assert_eq!(*mesh.elements(), Elements::Tet4(vec![[0, 1, 2, 3]]));
    assert_eq!(mesh.element_tags(), [5]);
    assert_eq!(mesh.region("body").expect("region").elements(), [0]);
    assert_eq!(mesh.surface("bottom").expect("surface").facets()[0].face, Face { element: 0, local: 0 });
    assert_eq!(mesh.node_set("support").expect("node set").nodes(), [0]);
    assert_eq!(mesh.node_set("edge line").expect("node set").nodes(), [0, 1]);
}

#[test]
fn all_encodings_give_the_same_mesh() {
    let expected = parse_msh(TETRAHEDRON.as_bytes()).expect("valid file");
    for bytes in [binary(false), binary(true), TETRAHEDRON.replace('\n', "\r\n").into_bytes()] {
        assert_eq!(parse_msh(&bytes).expect("valid file"), expected);
    }
}

#[test]
fn other_sections_are_skipped() {
    let extra = "$Comments\nany text $Nodes\n$EndComments\n$Entities\n";
    let text = TETRAHEDRON.replace("$Entities\n", extra);
    assert_eq!(parse_msh(text.as_bytes()).expect("valid"), parse_msh(TETRAHEDRON.as_bytes()).expect("valid"));
}

/// Each case changes one thing in a valid file.
#[test]
fn errors_name_the_line_or_the_object() {
    let cases = [
        // Format
        ("$MeshFormat\n4.1", "$Mesh\n4.1", "not a Gmsh .msh file: it does not start with $MeshFormat"),
        (
            "4.1 0 8",
            "2.2 0 8",
            "format version 2.2 is not supported; save the mesh as version 4.1 (gmsh -format msh41)",
        ),
        ("4.1 0 8", "4.1 0", "line 2, section $MeshFormat: expected version, file type and data size"),
        ("4.1 0 8", "4.1 1 4", "file type 1 with data size 4 is not supported"),
        ("$EndMeshFormat", "$EndFormat", "line 3, section $MeshFormat: expected $EndMeshFormat"),
        (
            "$PhysicalNames",
            "Names",
            "line 4, section $MeshFormat: expected the start of a section, found `Names`",
        ),
        (
            "2 3 \"bottom\"",
            "2 3 bottom",
            "line 8, section $PhysicalNames: expected `dimension tag \"name\"`, found `2 3 bottom`",
        ),
        // Gmsh also writes the negative tag for reversed members of a group, so 3 and -3 cannot be told apart.
        (
            "4\n0 1 \"support\"",
            "5\n2 -3 \"top\"\n0 1 \"support\"",
            "line 9, section $PhysicalNames: the physical surface `bottom` has the same tag as `top`, apart from \
             its sign",
        ),
        // Numbers
        ("0 1 0 0.5 0.5", "0 1 x 0.5 0.5", "line 32, section $Nodes: expected z, found `x`"),
        ("0 1 0 0.5 0.5", "0 1", "line 32, section $Nodes: expected z, but the line ends"),
        ("5 1 2 3 4\n", "5 1 2 3 4 7\n", "line 46, section $Elements: unexpected `7` at the end of the line"),
        ("5 1 2 3 4\n", "5 1 2 3 -4\n", "line 46, section $Elements: expected a node tag, found `-4`"),
        (
            "2 1 1 3\n",
            "2 1 1 99999999999\n",
            "line 27, section $Nodes: the number of nodes is 99999999999, more than the file can hold",
        ),
        (
            "3 5 1 9",
            "3 6 1 9",
            "line 20, section $Nodes: the header announces 6 entries, but the blocks contain 5",
        ),
        ("$EndNodes", "", "line 35, section $Nodes: expected $EndNodes"),
        ("$EndElements\n", "$EndElements\n$Nodes\n", "line 48, section $Nodes: the section occurs twice"),
        (
            "$EndElements\n",
            "$EndElements\n$Periodic\n0\n",
            "line 48, section $Periodic: $EndPeriodic is missing",
        ),
        // Content
        ("$Entities", "$PartitionedEntities", "partitioned meshes are not supported"),
        (
            "3 1 4 1\n",
            "3 1 5 1\n",
            "volume 1 has elements of Gmsh type 5; supported are linear and quadratic tetrahedra with their \
             triangles, lines and points",
        ),
        ("3 1 4 1\n", "3 1 2 1\n", "line 45, section $Elements: volume 1 cannot have elements of type 2"),
        ("5 1 2 3 4\n", "5 1 2 3 7\n", "element 5 uses node 7, which is not defined"),
        (
            "4 1 2 3\n",
            "4 1 2 9\n",
            "physical surface `bottom` contains node 9, which belongs to no volume element",
        ),
        (
            "1 0 0 0 1 1 1 1 4 1 1",
            "1 0 0 0 1 1 1 0 1 1",
            "volume 1 belongs to no physical volume; add it to one or delete it from the geometry",
        ),
        ("1 0 0 0 1 1 1 1 4 1 1", "1 0 0 0 1 1 1 1 7 1 1", "the physical volume with tag 7 has no name"),
        ("2 1 2 1\n4 1 2 3", "2 7 2 1\n4 1 2 3", "the file has elements on surface 7, but does not list it"),
        (
            "5 5 1 5\n0 1 15 1\n1 1\n0 2 15 1\n2 9\n1 1 1 1\n3 1 2\n2 1 2 1\n4 1 2 3\n",
            "4 4 1 5\n0 1 15 1\n1 1\n0 2 15 1\n2 9\n1 1 1 1\n3 1 2\n",
            "surface 1 belongs to a physical group but has no elements: meshing it failed, or a compound merged it with a neighbour, \
             in which case it can be removed from the group",
        ),
        ("5 5 1 5\n", "4 4 1 5\n", "line 45, section $Elements: expected $EndElements"),
        // Found by the mesh checks
        ("1 0 0 0 1 1 0 1 -3 1 1", "1 0 0 0 1 1 0 0 1 1", "surface `bottom` is empty"),
        (
            "5 1 2 3 4\n",
            "5 2 1 3 4\n",
            "element 5 in region `body`: flat, inverted or folded element (Jacobian determinant -1e0 m³)",
        ),
    ];
    for (from, to, expected) in cases {
        assert_eq!(TETRAHEDRON.matches(from).count(), 1, "`{from}` must be unique");
        let error = parse_msh(TETRAHEDRON.replace(from, to).as_bytes()).expect_err(expected);
        assert_eq!(error.to_string(), expected, "after replacing `{from}` by `{to}`");
    }
    for section in ["Entities", "Nodes", "Elements"] {
        let (before, rest) = TETRAHEDRON.split_once(&format!("${section}\n")).expect("section");
        let after = rest.split_once(&format!("$End{section}\n")).expect("section").1;
        let error = parse_msh(format!("{before}{after}").as_bytes()).expect_err("missing section");
        assert_eq!(error.to_string(), format!("section ${section} is missing"));
    }
}

/// A volume in two groups would have two materials.
#[test]
fn a_volume_in_two_regions_is_rejected() {
    let text = TETRAHEDRON
        .replace("$PhysicalNames\n4\n", "$PhysicalNames\n5\n3 5 \"other\"\n")
        .replace("1 0 0 0 1 1 1 1 4 1 1", "1 0 0 0 1 1 1 2 4 5 1 1");
    let error = parse_msh(text.as_bytes()).expect_err("two regions");
    assert_eq!(error.to_string(), "element 5 belongs to both region `other` and region `body`");
}

/// Gmsh still writes a file if it fails to mesh a volume or if only surfaces were meshed.
#[test]
fn volumes_without_elements_are_reported() {
    let two = TETRAHEDRON
        .replace("$Entities\n2 1 1 1\n", "$Entities\n2 1 1 2\n")
        .replace("$EndEntities", "2 1 0 0 2 1 1 1 4 0\n$EndEntities");
    assert_eq!(
        parse_msh(two.as_bytes()).expect_err("unmeshed volume").to_string(),
        "volume 2 belongs to a physical group but has no elements: meshing it failed, or a compound merged it with \
         a neighbour, in which case it can be removed from the group"
    );
    let surface = TETRAHEDRON.replace("5 5 1 5\n", "4 4 1 5\n").replace("3 1 4 1\n5 1 2 3 4\n", "");
    let error = parse_msh(surface.as_bytes()).expect_err("surface mesh").to_string();
    assert_eq!(error, "mesh has no volume elements");
}

/// The curves at the poles of a sphere have no length and therefore no elements.
#[test]
fn curves_without_elements_are_accepted() {
    let text = TETRAHEDRON
        .replace("$Entities\n2 1 1 1\n", "$Entities\n2 2 1 1\n")
        .replace("1 0 0 0 1 1 0 1 -3 1 1\n", "2 0 0 1 0 0 1 1 2 0\n1 0 0 0 1 1 0 1 -3 1 1\n");
    let mesh = parse_msh(text.as_bytes()).expect("valid file");
    assert_eq!(mesh, parse_msh(TETRAHEDRON.as_bytes()).expect("valid file"));
}

#[test]
fn an_entity_listed_twice_is_reported() {
    let text = TETRAHEDRON.replace("2 5 5 5 0\n", "1 5 5 5 0\n");
    let error = parse_msh(text.as_bytes()).expect_err("repeated point").to_string();
    assert_eq!(error, "line 14, section $Entities: point 1 is listed twice");

    let mut bytes = binary(false);
    let counts = bytes.windows(10).position(|w| w == b"$Entities\n").expect("section") + 10;
    // Four counts, then the first point: tag, three coordinates, number of groups, one group.
    let second = counts + 4 * 8 + 4 + 3 * 8 + 8 + 4;
    assert_eq!(bytes[second], 2);
    bytes[second] = 1;
    let error = parse_msh(&bytes).expect_err("repeated point").to_string();
    assert_eq!(error, format!("byte {second}, section $Entities: point 1 is listed twice"));
}

/// Gmsh leaves the elements of a volume without a physical group out of the file, so a forgotten part
/// shows only in the list of entities.
#[test]
fn a_volume_without_region_and_elements_is_reported() {
    let text = TETRAHEDRON
        .replace("$Entities\n2 1 1 1\n", "$Entities\n2 1 1 2\n")
        .replace("$EndEntities", "2 1 0 0 2 1 1 0 0\n$EndEntities");
    let error = parse_msh(text.as_bytes()).expect_err("volume without region").to_string();
    assert_eq!(error, "volume 2 belongs to no physical volume; add it to one or delete it from the geometry");
}

/// The sign of a physical tag stands for an orientation, in both places.
#[test]
fn negative_physical_tags_find_their_name() {
    let text = TETRAHEDRON.replace("2 3 \"bottom\"", "2 -3 \"bottom\"");
    assert!(parse_msh(text.as_bytes()).expect("valid file").surface("bottom").is_some());
}

/// Both for a value that is cut off and for one that is wrong, the position is where the value starts.
#[test]
fn binary_errors_give_the_byte() {
    let bytes = binary(false);
    let start = bytes.windows(7).position(|w| w == b"$Nodes\n").expect("section") + 7;
    // Four sizes of the section header, then the dimension, tag and flag of the first block.
    let dimension = start + 4 * 8;
    let count = dimension + 3 * 4;
    let mut wrong_dimension = bytes.clone();
    wrong_dimension[dimension] = 9;
    let mut wrong_count = bytes.clone();
    wrong_count[count + 6] = 1;
    for (data, position) in
        [(&bytes[..dimension + 2], dimension), (&wrong_dimension[..], dimension), (&wrong_count[..], count)]
    {
        match parse_msh(data) {
            Err(MshError::Malformed { location, section, .. }) => {
                assert_eq!((location, section.as_str()), (Location::Byte(position), "Nodes"));
            }
            other => panic!("unexpected {other:?}"),
        }
    }
}

/// Damaged files must give an error or a mesh, never a panic, an endless loop or a huge allocation.
#[test]
fn damaged_files_never_panic() {
    for (bytes, end) in [
        (TETRAHEDRON.as_bytes().to_vec(), TETRAHEDRON.trim_end().len()),
        (binary(false), binary(false).len() - 1),
        (binary(true), binary(true).len() - 1),
    ] {
        for length in 0..bytes.len() {
            let result = parse_msh(&bytes[..length]);
            assert_eq!(result.is_ok(), length >= end, "{length} of {} bytes: {result:?}", bytes.len());
        }
        for position in 0..bytes.len() {
            for value in [0, 1, b' ', b'\n', b'$', b'-', b'9', 0x7f, 0x80, 0xff] {
                let mut damaged = bytes.clone();
                damaged[position] = value;
                let _ = parse_msh(&damaged);
            }
        }
    }
}

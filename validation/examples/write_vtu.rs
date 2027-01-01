//! Writes VTU files for `check_vtu.py`: `write_vtu <output directory>`.

use std::error::Error;
use std::path::PathBuf;

use thermo_fem::mesh::Mesh;
use thermo_fem::recover::RegionStress;
use thermo_fem_io::{Field, FieldValues, read_msh, write_vtu};
use validation::meshes::{Degree, ball, block, divide};

fn main() -> Result<(), Box<dyn Error>> {
    let directory = PathBuf::from(std::env::args().nth(1).ok_or("missing output directory")?);
    std::fs::create_dir_all(&directory)?;
    let meshes = [
        ("gmsh", read_msh(validation::reference_path("free_gradient_block", "mesh.msh"))?),
        ("ball", Mesh::new(ball(Degree::Quadratic, 2))?),
        ("linear", Mesh::new(block(Degree::Linear, [0.1, 0.02, 0.03], [3, 2, 2], 0.15))?),
    ];
    for (name, mesh) in meshes {
        // Asymmetric in x, y and z, so that exchanged components or nodes are noticed.
        let scalar: Vec<f64> = mesh.nodes().iter().map(|[x, y, z]| 300.0 + x + 2.0 * y + 3.0 * z).collect();
        let vector: Vec<[f64; 3]> = mesh.nodes().iter().map(|&[x, y, z]| [x * y, y * z, x - z]).collect();
        let on_elements: Vec<f64> = mesh.element_tags().iter().map(|&t| t as f64 / 3.0).collect();
        write_vtu(
            directory.join(name).with_extension("vtu"),
            &mesh,
            &[
                Field { name: "T", values: FieldValues::Scalar(&scalar) },
                Field { name: "u < \"1\" & more", values: FieldValues::Vector(&vector) },
            ],
            &[Field { name: "third", values: FieldValues::Scalar(&on_elements) }],
        )?;
    }

    // Two regions with different stress at their common nodes.
    let data = block(Degree::Quadratic, [0.1, 0.02, 0.03], [4, 2, 2], 0.0);
    let mesh = Mesh::new(divide(data, ["left", "right"], "between", |x| x[0] > 0.05))?;
    let stress: Vec<_> = (0..2)
        .map(|region| {
            let elements = (0..mesh.elements().len()).filter(|&e| mesh.element_regions()[e] == region);
            let mut nodes: Vec<_> = elements.flat_map(|e| mesh.elements().nodes(e)).copied().collect();
            nodes.sort_unstable();
            nodes.dedup();
            let of_node = |&node: &usize| {
                let [x, y, z] = mesh.nodes()[node];
                [x, y, z, 1.0 + y, 2.0 + x, 3.0 + z].map(|s| s * (1.0 + region as f64))
            };
            RegionStress { values: nodes.iter().map(of_node).collect(), nodes }
        })
        .collect();
    let scalar: Vec<f64> = mesh.nodes().iter().map(|[x, y, z]| 300.0 + x + 2.0 * y + 3.0 * z).collect();
    // Components xx, yy, zz, yz, xz, xy.
    let tensors = |count: usize| -> Vec<[f64; 6]> {
        (0..count).map(|i| [0.0, 1.0, 2.0, 3.0, 4.0, 5.0].map(|c| 10.0 * i as f64 + c)).collect()
    };
    let (node_tensors, element_tensors) = (tensors(mesh.nodes().len()), tensors(mesh.elements().len()));
    write_vtu(
        directory.join("stress.vtu"),
        &mesh,
        &[
            Field { name: "T", values: FieldValues::Scalar(&scalar) },
            Field { name: "stress", values: FieldValues::Stress(&stress) },
            Field { name: "von_mises", values: FieldValues::VonMises(&stress) },
            Field { name: "node_tensor", values: FieldValues::Tensor(&node_tensors) },
        ],
        &[Field { name: "element_tensor", values: FieldValues::Tensor(&element_tensors) }],
    )?;
    Ok(())
}

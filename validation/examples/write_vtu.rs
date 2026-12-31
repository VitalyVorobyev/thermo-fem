//! Writes VTU files for `check_vtu.py`: `write_vtu <output directory>`.

use std::error::Error;
use std::path::PathBuf;

use thermo_fem::mesh::Mesh;
use thermo_fem_io::{Field, FieldValues, read_msh, write_vtu};
use validation::meshes::{Degree, ball, block};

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
    Ok(())
}

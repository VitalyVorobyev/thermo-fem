# thermo-fem

A Rust finite element library for **heat conduction** and **linear thermo-elasticity**, made for precision mechanical and
optical assemblies: compute the temperature field, then the deformation it causes.

It solves steady and transient heat conduction and the thermo-elastic deformation from Rust, from [Python](https://vitalyvorobyev.github.io/thermo-fem/python.html) or on the command line.
[Capabilities](https://vitalyvorobyev.github.io/thermo-fem/capabilities.html) lists what works. Before version 1.0, a new minor version can change the interface.

A steady problem from a file, and what it does to a mirror:

```rust,no_run
use thermo_fem::linsolve::SparseCholesky;
use thermo_fem::surface::SurfaceView;
use thermo_fem::thermal::SteadyConduction;
use thermo_fem_io::read_problem;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let problem = read_problem("housing.toml")?; // or describe the models in Rust
    let mesh = problem.read_mesh()?;
    let (_, case) = &problem.cases[0];
    assert!(problem.transient.is_none(), "needs `TransientConduction`");

    let conduction = SteadyConduction::new(&mesh, &problem.model, &SparseCholesky)?;
    let temperature = conduction.solve(&case.loads())?;

    let elastic = problem.elastostatics(&mesh, &SparseCholesky)?.ok_or("the problem has no deformation")?;
    let displacement = elastic.solve(&case.mechanical.loads(Some(&temperature.values)))?;

    let motion = SurfaceView::new(&mesh, "mirror")?.rigid_fit(&displacement.values)?;
    println!("the mirror turns by {:?} rad", motion.rotation);
    Ok(())
}
```

## Goals

- **Embeddable.** A library with a small interface, permissive licence, and no C or Fortran toolchain.
- **Verified.** Every feature is tested against exact solutions, published benchmarks or CalculiX.
- **Accurate in bending.** Optical housings fail by warping, not by uniform expansion. Quadratic tetrahedra (Tet10) are the
  standard element.
- **Ready for optical analysis.** Results can be evaluated on named surfaces, as structural-thermal-optical performance (STOP)
  analysis needs.

## Scope

The library reads [Gmsh](https://gmsh.info) meshes and solves conduction first, then elasticity with the resulting thermal
strain. It does not mesh geometry, read CAD files, or simulate contact mechanics, plasticity or fluid flow. Meshes of adjacent
parts match at their interface or are tied there.

## Packages

| Package | Purpose |
|---|---|
| `thermo-fem` | The solver: meshes, materials, conduction, elasticity, evaluation of results |
| `thermo-fem-io` | Gmsh meshes, problem files, VTU and CSV results |
| `thermo-fem-cli` | The program `thermo-fem`, which solves a problem file |
| `thermo-fem-wasm` | The demo in the book, in this repository only |
| `thermo-fem-py` | The Python package, `thermo-fem` on PyPI |

`cargo add thermo-fem thermo-fem-io` adds the libraries to a Rust program, and `cargo install thermo-fem-cli` installs the program. They need Rust 1.90 or newer and nothing else. `pip install thermo-fem` installs the Python package.

## Documentation

[Embedding the library](https://vitalyvorobyev.github.io/thermo-fem/embedding.html) is the guide for Rust programs, and
[Solving a problem](https://vitalyvorobyev.github.io/thermo-fem/usage.html) that for the command line. The [book](https://vitalyvorobyev.github.io/thermo-fem/) also covers theory, algorithms, literature and benchmarks, and compares
the project with related software.

## Development

Requires Rust, [just](https://just.systems) and, for reference data, [pixi](https://pixi.sh).

```sh
just tools    # install pinned documentation and reference tools
just verify   # checks, tests and book
just parity   # compare reference data with CalculiX
```

## License

[MIT](https://github.com/VitalyVorobyev/thermo-fem/blob/main/LICENSE)

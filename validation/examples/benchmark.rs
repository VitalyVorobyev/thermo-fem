//! Time and memory of a large linear elastic problem, the speed-up of the assembly by threads, both solvers for heat conduction, and radiation between surfaces with shadows.
//!
//! `cargo run --release -p validation --example benchmark [-- <cells> <cells> <cells>]`

#![allow(clippy::print_stdout, reason = "a report")]

use std::error::Error;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use thermo_fem::assembly::SymmetricMatrix;
use thermo_fem::elastic::{ElasticLoads, ElasticModel, Elastostatics};
use thermo_fem::enclosure::{Enclosure, ViewFactors};
use thermo_fem::linsolve::{
    Analysis, ConjugateGradients, Factorization, LinearSolver, SolveError, SparseCholesky, Structure,
};
use thermo_fem::material::{Conductivity, MaterialError};
use thermo_fem::mesh::{Mesh, MeshData};
use thermo_fem::recover::nodal_stress;
use thermo_fem::thermal::{ConductionModel, SteadyConduction, ThermalLoads, Value};
use validation::elasticity::{IDENTITY, Material, along, named};
use validation::meshes::{Degree, add_outer_faces, block, grid};
use validation::ties::{join, part, without};

/// Notes when the solver gets the matrix, and how long its steps take.
struct Timed {
    start: Instant,
    assembled: Mutex<Duration>,
    /// Without it, stops with an error once the matrix is assembled.
    solves: bool,
}

struct TimedAnalysis(Box<dyn Analysis>);

impl LinearSolver for Timed {
    fn analyse(
        &self,
        matrix: &SymmetricMatrix,
        structure: &Structure<'_>,
    ) -> Result<Box<dyn Analysis>, SolveError> {
        *self.assembled.lock().expect("one thread") = self.start.elapsed();
        if !self.solves {
            return Err(SolveError::NotFinite("nothing"));
        }
        println!("  {:<28}{:>9.3} s", "checks and assembly", self.start.elapsed().as_secs_f64());
        let analysis = timed("order of elimination", || SparseCholesky.analyse(matrix, structure))?;
        println!("  {} unknowns, factor of {:.2} GB", matrix.size(), analysis.factor_bytes() as f64 * 1e-9);
        Ok(Box::new(TimedAnalysis(analysis)))
    }
}

impl Analysis for TimedAnalysis {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn factor_bytes(&self) -> usize {
        self.0.factor_bytes()
    }

    fn factorize(&self, matrix: SymmetricMatrix) -> Result<Box<dyn Factorization>, SolveError> {
        timed("factorization", || self.0.factorize(matrix))
    }
}

fn timed<T>(name: &str, work: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = work();
    println!("  {name:<28}{:>9.3} s", start.elapsed().as_secs_f64());
    result
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments = std::env::args().skip(1).map(|argument| argument.parse());
    let cells: Vec<usize> = arguments.collect::<Result<_, _>>()?;
    let cells =
        if cells.is_empty() { [20; 3] } else { cells.try_into().map_err(|_| "three numbers of cells")? };
    let data = block(Degree::Quadratic, cells.map(|n| 0.01 * n as f64), cells, 0.1);
    let model = ElasticModel {
        elasticities: named([("body", Material::isotropic(70e9, 0.33).elasticity())]),
        supports: named([("z0", along(&IDENTITY))]),
        ..Default::default()
    };
    let loads = ElasticLoads { pressures: named([("z1", Value::Uniform(1e6))]), ..Default::default() };

    println!("{cells:?} cells of six quadratic tetrahedra");
    let start = Instant::now();
    let mesh = timed("check of the mesh", || Mesh::new(data))?;
    let solver = Timed { start: Instant::now(), assembled: Mutex::default(), solves: true };
    let problem = Elastostatics::new(&mesh, &model, &solver)?;
    let displacement = timed("solution", || problem.solve(&loads))?;
    let stresses = timed("stress in the elements", || problem.stresses(&displacement, None))?;
    timed("stress at the nodes", || nodal_stress(&mesh, &stresses))?;
    println!("  {:<28}{:>9.3} s", "total", start.elapsed().as_secs_f64());
    timed("solution of a further load", || problem.solve(&loads))?;
    drop(problem);

    println!("checks and assembly by threads, best of five");
    let mut single = None;
    for threads in [1, 2, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
        let run = |_| {
            let solver = Timed { start: Instant::now(), assembled: Mutex::default(), solves: false };
            let stopped = pool.install(|| Elastostatics::new(&mesh, &model, &solver).is_err());
            assert!(stopped, "the solver stops");
            solver.assembled.into_inner().expect("one thread").as_secs_f64()
        };
        let best = (0..5).map(run).fold(f64::INFINITY, f64::min);
        let speed_up = *single.get_or_insert(best) / best;
        println!("  {threads} threads: {best:.3} s, {speed_up:.2} times as fast as one");
    }

    let data = block(Degree::Quadratic, [0.3; 3], [30; 3], 0.1);
    let mesh = Mesh::new(data)?;
    println!("heat conduction, {} nodes", mesh.nodes().len());
    let model = ConductionModel {
        conductivities: [("body".into(), Conductivity::isotropic(200.0)?)].into(),
        prescribed: ["z0".into()].into(),
        ..Default::default()
    };
    let loads = ThermalLoads {
        temperatures: [("z0".into(), Value::Uniform(300.0))].into(),
        sources: [("body".into(), Value::Uniform(1e5))].into(),
        ..Default::default()
    };
    let solvers: [(&str, &dyn LinearSolver); 2] =
        [("direct solver", &SparseCholesky), ("conjugate gradients", &ConjugateGradients::default())];
    for (name, solver) in solvers {
        timed(name, || SteadyConduction::new(&mesh, &model, solver)?.solve(&loads))?;
    }

    for degree in [Degree::Linear, Degree::Quadratic] {
        let mesh = Mesh::new(box_in_a_room(degree, 26))?;
        let surfaces = ["room_walls", "box_walls"];
        let factors = timed("view factors", || ViewFactors::new(&mesh, &surfaces))?;
        let (faces, deficit) = (factors.face_count(), factors.largest_deficit());
        println!("  {degree:?} elements, {faces} faces, sums of the factors within {deficit:.1e} of 1");

        let model = ConductionModel {
            conductivities: mesh
                .regions()
                .iter()
                .map(|region| Ok((region.name().to_owned(), Conductivity::isotropic(1.0)?)))
                .collect::<Result<_, MaterialError>>()?,
            prescribed: ["room_outside".into()].into(),
            enclosures: [("room".into(), Enclosure::closed([("room_walls", 0.3), ("box_walls", 0.8)]))]
                .into(),
            ..Default::default()
        };
        let loads = ThermalLoads {
            temperatures: [("room_outside".into(), Value::Uniform(300.0))].into(),
            sources: [("box".into(), Value::Uniform(1e3))].into(),
            ..Default::default()
        };
        let problem =
            timed("the same for a solution", || SteadyConduction::new(&mesh, &model, &SparseCholesky))?;
        let found = timed("solution with radiation", || problem.solve(&loads))?;
        println!("  {} steps of Newton's method", found.corrections.len());
    }
    Ok(())
}

/// A room of 1 m with `cells` cells along each side, and a box of half its size that hides parts of the walls from each other.
fn box_in_a_room(degree: Degree, cells: usize) -> MeshData {
    const LOW: [f64; 3] = [0.38, 0.16, 0.29];
    let planes = |low: f64, size: f64, cells: usize| {
        (0..=cells).map(|i| low + size * i as f64 / cells as f64).collect::<Vec<_>>()
    };
    let mut outer = planes(0.0, 1.0, cells);
    outer.insert(0, -0.1);
    outer.push(1.1);
    let is_inside = |x: [f64; 3]| x.iter().all(|x| (-1e-9..=1.0 + 1e-9).contains(x));
    let mut room = without(&grid(degree, [&outer, &outer, &outer]), is_inside);
    add_outer_faces(&mut room, "walls", is_inside);
    add_outer_faces(&mut room, "outside", |x| !is_inside(x));
    let [x, y, z] = LOW.map(|low| planes(low, 0.5, cells / 2));
    let mut inner = grid(degree, [&x, &y, &z]);
    add_outer_faces(&mut inner, "walls", |_| true);
    join([part(room, "room"), part(inner, "box")])
}

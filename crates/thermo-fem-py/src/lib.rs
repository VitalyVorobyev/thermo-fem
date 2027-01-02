//! Native module of the Python package `thermo-fem`. It only passes data between Python and the Rust library.
//! What users see is in `python/thermo_fem`.

mod mesh;
mod solve;

use std::io;

use pyo3::prelude::*;
use pyo3::types::PyAnyMethods;
use thermo_fem::elastic::ElasticError;
use thermo_fem::mesh::MeshError;
use thermo_fem::recover::RecoveryError;
use thermo_fem::surface::SurfaceError;
use thermo_fem::thermal::ThermalError;
use thermo_fem_io::{MshError, ProblemError, VtuError};

/// Reason for an exception. It can arise without access to Python, where no exception object can be made.
enum Failure {
    /// The input is wrong.
    Input(String),
    /// The input may be right, but there is no solution or it cannot be found.
    Solve(String),
    /// A file cannot be read or written.
    File(io::Error),
    /// An exception of Python, such as `KeyboardInterrupt`.
    Python(PyErr),
}

impl Failure {
    fn input(error: impl ToString) -> Self {
        Self::Input(error.to_string())
    }

    fn solve(error: impl ToString) -> Self {
        Self::Solve(error.to_string())
    }

    /// Tells where it happened, such as the load case.
    fn at(self, place: &str) -> Self {
        let at = |message: String| format!("{place}: {message}");
        match self {
            Self::Input(message) => Self::Input(at(message)),
            Self::Solve(message) => Self::Solve(at(message)),
            other => other,
        }
    }
}

/// An error of the operating system whose kind selects the exception, such as `FileNotFoundError`, with the message of `error`.
fn file(source: &io::Error, error: impl ToString) -> Failure {
    Failure::File(io::Error::new(source.kind(), error.to_string()))
}

impl From<PyErr> for Failure {
    fn from(error: PyErr) -> Self {
        Self::Python(error)
    }
}

impl From<MeshError> for Failure {
    fn from(error: MeshError) -> Self {
        Self::input(error)
    }
}

impl From<SurfaceError> for Failure {
    fn from(error: SurfaceError) -> Self {
        Self::input(error)
    }
}

impl From<RecoveryError> for Failure {
    fn from(error: RecoveryError) -> Self {
        Self::solve(error)
    }
}

impl From<MshError> for Failure {
    fn from(error: MshError) -> Self {
        match &error {
            MshError::Io { source, .. } => file(source, &error),
            _ => Self::input(error),
        }
    }
}

impl From<VtuError> for Failure {
    fn from(error: VtuError) -> Self {
        match &error {
            VtuError::Io { source, .. } => file(source, &error),
            _ => Self::input(error),
        }
    }
}

impl From<ProblemError> for Failure {
    fn from(error: ProblemError) -> Self {
        match &error {
            ProblemError::Io { source, .. }
            | ProblemError::MeshFile { source: MshError::Io { source, .. }, .. } => file(source, &error),
            _ => Self::input(error),
        }
    }
}

impl From<ThermalError> for Failure {
    fn from(error: ThermalError) -> Self {
        match error {
            ThermalError::BelowAbsoluteZero { .. }
            | ThermalError::NoConvergence { .. }
            | ThermalError::OutsideTable { .. }
            | ThermalError::Solve(_)
            | ThermalError::StepTooSmall { .. }
            | ThermalError::ViewFactors { .. } => Self::solve(error),
            _ => Self::input(error),
        }
    }
}

impl From<ElasticError> for Failure {
    fn from(error: ElasticError) -> Self {
        match error {
            ElasticError::Imprecise | ElasticError::OutsideTable { .. } | ElasticError::Solve(_) => {
                Self::solve(error)
            }
            _ => Self::input(error),
        }
    }
}

impl From<Failure> for PyErr {
    fn from(failure: Failure) -> Self {
        // The classes are written in Python, where they can have two bases.
        let raise = |class: &str, message: String| {
            Python::attach(|py| {
                let class = py.import("thermo_fem._errors").and_then(|module| module.getattr(class));
                match class.and_then(|class| class.call1((message,))) {
                    Ok(error) => PyErr::from_value(error),
                    Err(error) => error,
                }
            })
        };
        match failure {
            Failure::Input(message) => raise("InputError", message),
            Failure::Solve(message) => raise("SolveError", message),
            Failure::File(error) => error.into(),
            Failure::Python(error) => error,
        }
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_class::<mesh::Mesh>()?;
    module.add_class::<solve::State>()?;
    module.add_class::<solve::Solution>()?;
    module.add_function(wrap_pyfunction!(mesh::read_mesh, module)?)?;
    module.add_function(wrap_pyfunction!(solve::read_entries, module)?)?;
    module.add_function(wrap_pyfunction!(solve::solve, module)?)?;
    module.add_function(wrap_pyfunction!(solve::von_mises, module)?)?;
    Ok(())
}

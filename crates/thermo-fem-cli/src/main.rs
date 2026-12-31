//! Command-line interface for `thermo-fem`.

use std::process::ExitCode;

fn main() -> ExitCode {
    eprintln!("thermo-fem {}: no commands available yet", env!("CARGO_PKG_VERSION"));
    ExitCode::FAILURE
}

//! Benchmarks and cross-checks for `thermo-fem`.
//!
//! Case inputs live in `cases/`, committed reference data in `reference/`.

use std::path::{Path, PathBuf};

/// Reference values at one mesh node.
#[derive(Debug, Clone, PartialEq)]
pub struct NodalRecord {
    /// Node tag used in the mesh file.
    pub node: u64,
    /// Coordinates in metres.
    pub position: [f64; 3],
    /// Absolute temperature in kelvin.
    pub temperature: f64,
    /// Displacement in metres.
    pub displacement: [f64; 3],
}

/// Path of a committed reference file.
pub fn reference_path(case: &str, file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("reference").join(case).join(file)
}

/// Reads the committed `nodal.csv` of a case that has both temperature and displacement.
pub fn read_nodal(case: &str) -> Result<Vec<NodalRecord>, String> {
    let path = reference_path(case, "nodal.csv");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    text.lines()
        .skip(1)
        .enumerate()
        .map(|(i, line)| {
            let context = |what: &str| format!("{}:{}: {what}", path.display(), i + 2);
            let v = line
                .split(',')
                .map(str::parse::<f64>)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| context(&e.to_string()))?;
            let &[node, x, y, z, t, ux, uy, uz] = v.as_slice() else {
                return Err(context("expected 8 columns"));
            };
            Ok(NodalRecord {
                node: node as u64,
                position: [x, y, z],
                temperature: t,
                displacement: [ux, uy, uz],
            })
        })
        .collect()
}

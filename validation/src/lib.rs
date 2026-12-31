//! Benchmarks and cross-checks for `thermo-fem`.
//!
//! Case inputs live in `cases/`, committed reference data in `reference/`.

pub mod meshes;

use std::path::{Path, PathBuf};

/// Reference values at one mesh node and output time.
#[derive(Debug, Clone, PartialEq)]
pub struct NodalRecord {
    /// Output time in seconds; steady results use the solver's step time.
    pub time: f64,
    /// Node tag used in the mesh file.
    pub node: u64,
    /// Coordinates in metres.
    pub position: [f64; 3],
    /// Absolute temperature in kelvin, if computed.
    pub temperature: Option<f64>,
    /// Displacement in metres, if computed.
    pub displacement: Option<[f64; 3]>,
}

/// Path of a committed reference file.
pub fn reference_path(case: &str, file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("reference").join(case).join(file)
}

/// Reads the committed `nodal.csv` of a case.
pub fn read_nodal(case: &str) -> Result<Vec<NodalRecord>, String> {
    let path = reference_path(case, "nodal.csv");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    text.lines()
        .skip(1)
        .enumerate()
        .map(|(i, line)| parse_record(line).map_err(|e| format!("{}:{}: {e}", path.display(), i + 2)))
        .collect()
}

fn parse_record(line: &str) -> Result<NodalRecord, String> {
    let values = line
        .split(',')
        .map(|v| if v.is_empty() { Ok(None) } else { v.parse::<f64>().map(Some) })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    let &[Some(time), Some(node), Some(x), Some(y), Some(z), temperature, ux, uy, uz] = values.as_slice()
    else {
        return Err("expected 9 columns with time, node and coordinates".into());
    };
    let displacement = match (ux, uy, uz) {
        (Some(ux), Some(uy), Some(uz)) => Some([ux, uy, uz]),
        (None, None, None) => None,
        _ => return Err("incomplete displacement".into()),
    };
    Ok(NodalRecord { time, node: node as u64, position: [x, y, z], temperature, displacement })
}

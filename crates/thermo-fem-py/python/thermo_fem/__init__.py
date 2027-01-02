"""Finite elements for heat conduction and thermo-elasticity of precision assemblies.

All values are in SI units and all temperatures are absolute. Temperatures can also be texts such as ``"20 °C"``.
"""

from thermo_fem._errors import Error, InputError, MissingResultError, SolveError
from thermo_fem._mesh import Mesh, join_meshes, read_mesh
from thermo_fem._model import (
    FIXED,
    AxisPairs,
    Enclosure,
    ExpansionTable,
    LoadCase,
    Material,
    Model,
    Region,
    Stiffness,
    Table,
    Tie,
    Transient,
    celsius,
    to_celsius,
)
from thermo_fem._native import __version__
from thermo_fem._problem import Problem, read_problem
from thermo_fem._result import (
    Acceleration,
    EnclosureView,
    Forces,
    HeatFlows,
    NodalStress,
    Result,
    RigidMotion,
    SurfacePoints,
    SurfaceResult,
    TieFit,
    TransientResult,
    von_mises,
)

__all__ = [
    "FIXED",
    "Acceleration",
    "AxisPairs",
    "Enclosure",
    "EnclosureView",
    "Error",
    "ExpansionTable",
    "Forces",
    "HeatFlows",
    "InputError",
    "LoadCase",
    "Material",
    "Mesh",
    "MissingResultError",
    "Model",
    "NodalStress",
    "Problem",
    "Region",
    "Result",
    "RigidMotion",
    "SolveError",
    "Stiffness",
    "SurfacePoints",
    "SurfaceResult",
    "Table",
    "Tie",
    "TieFit",
    "Transient",
    "TransientResult",
    "__version__",
    "celsius",
    "join_meshes",
    "read_mesh",
    "read_problem",
    "to_celsius",
    "von_mises",
]

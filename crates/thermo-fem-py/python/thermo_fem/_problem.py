"""Problem files of the command line."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from thermo_fem import _native
from thermo_fem._errors import InputError
from thermo_fem._mesh import read_mesh
from thermo_fem._model import (
    AxisPairs,
    Enclosure,
    ExpansionTable,
    LoadCase,
    Material,
    Model,
    Region,
    SolverName,
    Stiffness,
    Table,
    Tie,
    Transient,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Mapping

    from thermo_fem._result import Result, TransientResult


@dataclass(frozen=True, eq=False)
class Problem:
    """Content of a problem file."""

    model: Model
    cases: Mapping[str, LoadCase]
    transient: Transient | None = None
    """Time axis, or None for a steady problem."""

    def solve(self, *, solver: SolverName = "automatic") -> dict[str, Result]:
        """Solve all load cases of a steady problem, see `Model.solve_all`."""
        if self.transient is not None:
            raise InputError("the problem is transient; use `solve_transient`")
        return self.model.solve_all(self.cases, solver=solver)

    def solve_transient(self, *, solver: SolverName = "automatic") -> dict[str, TransientResult]:
        """Solve all load cases of a transient problem, see `Model.solve_all_transient`."""
        if self.transient is None:
            raise InputError("the problem is steady; use `solve`")
        return self.model.solve_all_transient(self.cases, self.transient, solver=solver)


# The native module has checked the file before it is converted here, so that its entries have the types of the fields.


def _property(entry: Any) -> Any:  # noqa: ANN401
    if isinstance(entry, dict):
        fields = cast("dict[str, Any]", entry)
        if "table" in fields:
            return ExpansionTable(_property(fields["table"]).values, reference=fields["reference"])
        return AxisPairs(a12=fields["12"], a13=fields["13"], a23=fields["23"])
    if isinstance(entry, list):
        values = cast("list[Any]", entry)  # type: ignore[redundant-cast] # only for pyright
        if isinstance(values[0], list):
            return Table({temperature: _property(value) for temperature, value in values})
    return cast("Any", entry)


def read_problem(path: str | os.PathLike[str]) -> Problem:
    """Read a problem file with its mesh.

    Raises:
        OSError: A file cannot be read, such as ``FileNotFoundError``.
        InputError: A file is not valid. The message names the line or the entry.

    """
    path = Path(path)
    entries = _native.read_entries(path)
    del entries["format"]
    files = entries.pop("mesh")
    first, *further = [files] if isinstance(files, str) else files
    mesh = read_mesh(path.parent / first, *(path.parent / file for file in further))
    materials = {
        name: Material(**{key: _property(value) for key, value in properties.items()})
        for name, properties in entries.pop("materials").items()
    }
    regions = {
        name: Region(materials[region.pop("material")], **region) for name, region in entries.pop("regions").items()
    }
    ties = {name: Tie(**tie) for name, tie in entries.pop("ties", {}).items()}
    enclosures = {name: Enclosure(**values) for name, values in entries.pop("enclosures", {}).items()}
    stiffness = {name: Stiffness(**values) for name, values in entries.pop("stiffness", {}).items()}
    cases = {name: LoadCase(**loads) for name, loads in entries.pop("cases").items()}
    transient = entries.pop("transient", None)
    model = Model(mesh, regions=regions, ties=ties, enclosures=enclosures, stiffness=stiffness, **entries)
    return Problem(model, cases, None if transient is None else Transient(**transient))

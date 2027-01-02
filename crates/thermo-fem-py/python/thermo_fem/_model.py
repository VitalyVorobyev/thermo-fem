"""Description of a problem: materials, conditions and loads.

The names of all fields are those of the entries in problem files, which the book describes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, cast, overload

import numpy as np

from thermo_fem import _native
from thermo_fem._errors import InputError, SolveError
from thermo_fem._mesh import unwrap
from thermo_fem._result import Result, TransientResult, results

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from thermo_fem._mesh import FloatArray, Mesh

Temperature: TypeAlias = float | str
"""Absolute temperature in K, or a text with a unit such as ``"20 °C"``."""
Vector: TypeAlias = "Sequence[float] | FloatArray"
"""Three components in global coordinates."""
Principal: TypeAlias = "float | Vector"
"""One value, or three along the material axes."""
TemperatureCourse: TypeAlias = "Temperature | Sequence[tuple[float, Temperature]] | FloatArray"
"""Constant temperature, or pairs of time in s and temperature, linear in between."""
Course: TypeAlias = "float | Sequence[tuple[float, float]] | FloatArray"
"""Constant value, or pairs of time in s and value, linear in between."""
Support: TypeAlias = "Literal['fixed'] | Sequence[Vector]"
"""`FIXED`, or one to three directions along which a support cannot move."""
SolverName: TypeAlias = Literal["automatic", "direct", "iterative"]
"""``"direct"`` is best for thin parts, many load cases and time steps, but needs much memory for large models.
``"automatic"`` is direct as long as that takes little memory."""

FIXED: Final = "fixed"
"""Support that cannot move in any direction."""


def celsius(temperature: float) -> float:
    """Convert a temperature from °C to K."""
    return temperature + 273.15


@overload
def to_celsius(temperature: float) -> float: ...
@overload
def to_celsius(temperature: FloatArray) -> FloatArray: ...
def to_celsius(temperature: float | FloatArray) -> float | FloatArray:
    """Convert a temperature, or an array of them, from K to °C."""
    return temperature - 273.15


@dataclass(frozen=True)
class Table:
    """Property that depends on temperature, linear in between and not known outside.

    Example:
        >>> Table({"20 °C": 167.0, "100 °C": 175.0})
        Table(values={'20 °C': 167.0, '100 °C': 175.0})

    """

    values: Mapping[Temperature, Principal | AxisPairs]
    """Value at each temperature, in ascending order."""


@dataclass(frozen=True)
class ExpansionTable:
    """Mean coefficients of thermal expansion from a reference temperature to each temperature."""

    values: Mapping[Temperature, Principal]
    """Coefficient in 1/K at each temperature, in ascending order."""
    reference: Temperature = field(kw_only=True)
    """Temperature from which the coefficients count, usually 20 °C. It is not the one without stress."""


@dataclass(frozen=True, kw_only=True)
class AxisPairs:
    """Values for the three pairs of material axes, such as Poisson's ratios or shear moduli."""

    a12: float
    """Poisson's ratio: contraction along axis 2 under stress along axis 1."""
    a13: float
    a23: float


@dataclass(frozen=True, kw_only=True)
class Material:
    """Properties of a material. Only those that a calculation uses are needed."""

    conductivity: Principal | Table | None = None
    """Thermal conductivity in W/(m K)."""
    density: float | None = None
    """Density in kg/m³, for transient problems, gravity and inertia relief."""
    specific_heat: float | Table | None = None
    """Specific heat in J/(kg K), for transient problems."""
    young: Principal | Table | None = None
    """Young's modulus in Pa."""
    poisson: float | AxisPairs | Table | None = None
    """Poisson's ratio."""
    shear: AxisPairs | Table | None = None
    """Shear moduli in Pa, only for materials with values by axis."""
    bulk: float | Table | None = None
    """Bulk modulus in Pa of an isotropic material, instead of `poisson`."""
    expansion: Principal | ExpansionTable | None = None
    """Coefficient of thermal expansion in 1/K."""


@dataclass(frozen=True)
class Region:
    """Material of a region with settings that belong to the region alone."""

    material: Material
    axes: Sequence[Vector] | FloatArray | None = field(default=None, kw_only=True)
    """Material axes 1, 2 and 3 as rows of unit vectors in global coordinates, which are their default."""
    stress_free: Temperature | None = field(default=None, kw_only=True)
    """Temperature without thermal stress, instead of that of the model."""
    formulation: Literal["standard", "nearly_incompressible"] | None = field(default=None, kw_only=True)
    """Elements of the region. Poisson's ratios from 0.49 on need a choice."""


@dataclass(frozen=True)
class Tie:
    """Connection of two surfaces whose triangles do not have to match.

    The parts are bonded. If the joint resists the heat, `Model.conductance` has its conductance under the name of the
    tie. `Result.ties` tells how much of the surfaces it connects.

    Example:
        >>> model = Model(  # doctest: +SKIP
        ...     join_meshes(board, chip),
        ...     regions={"board": laminate, "chip": ceramic},
        ...     ties={"glue": Tie("chip_bottom", "board_top")},
        ...     conductance={"glue": 5000.0},
        ... )

    """

    dependent: str
    """Surface that lies entirely on the other one, or the one with the smaller elements."""
    independent: str
    """The other surface."""
    max_gap: float | None = field(default=None, kw_only=True)
    """Largest distance in m between faces that belong together."""


@dataclass(frozen=True, kw_only=True)
class Joint:
    """Stiffness of a surface between two regions that gives way, such as soft glue or parts that slide on each other.

    Each value is the stress in Pa for each metre by which the sides move against each other. The joint pulls as well as it
    pushes. For a thin layer of soft glue with the thickness ``t``, Poisson's ratio ``v`` and the shear modulus ``G``,
    ``tangential`` is ``G / t`` and ``normal`` is ``2 * G * (1 - v) / (1 - 2 * v) / t``.

    Example:
        >>> model = Model(  # doctest: +SKIP
        ...     mesh,
        ...     regions={"board": laminate, "chip": ceramic},
        ...     joints={"glue": Joint(normal=2e12, tangential=5e11)},
        ...     conductance={"glue": 5000.0},
        ...     supports={"base": FIXED},
        ... )

    """

    normal: float
    """Resistance to opening and closing in N/m³, above zero."""
    tangential: float
    """Resistance to sliding in N/m³. With zero, the sides slide without friction."""


@dataclass(frozen=True)
class Enclosure:
    """Surfaces that exchange radiation with each other."""

    emissivities: Mapping[str, float]
    """Emissivity of every surface that sees another one."""
    open: bool = field(default=False, kw_only=True)
    """Whether radiation escapes and comes in from outside, where `LoadCase.surroundings` has the temperature."""


@dataclass(frozen=True, kw_only=True)
class LoadCase:
    """Loads and prescribed values. All keys are names in the mesh.

    Those of heat can be pairs of time and value in transient problems.
    """

    temperature: Mapping[str, TemperatureCourse] = field(default_factory=dict[str, TemperatureCourse])
    """Prescribed temperatures of surfaces and node sets."""
    ambient: Mapping[str, TemperatureCourse] = field(default_factory=dict[str, TemperatureCourse])
    """Ambient temperature of every surface in `Model.convection`."""
    surroundings: Mapping[str, TemperatureCourse] = field(default_factory=dict[str, TemperatureCourse])
    """Temperature that every surface in `Model.radiation` and every open enclosure radiates to."""
    flux: Mapping[str, Course] = field(default_factory=dict[str, Course])
    """Heat flux in W/m² through surfaces, positive into the body."""
    source: Mapping[str, Course] = field(default_factory=dict[str, Course])
    """Heat in W/m³ released in regions."""
    displacement: Mapping[str, Vector] = field(default_factory=dict[str, Vector])
    """Displacement in m of supports. Others stay at zero."""
    pressure: Mapping[str, float] = field(default_factory=dict[str, float])
    """Pressure in Pa on surfaces, positive if it pushes on the body."""
    traction: Mapping[str, Vector] = field(default_factory=dict[str, Vector])
    """Force per area in Pa on surfaces."""
    force: Mapping[str, Vector] = field(default_factory=dict[str, Vector])
    """Force in N on every single node of node sets."""
    body_force: Mapping[str, Vector] = field(default_factory=dict[str, Vector])
    """Force per volume in N/m³ in regions."""
    gravity: Vector | None = None
    """Acceleration in m/s² that acts on all regions."""


@dataclass(frozen=True, kw_only=True)
class Transient:
    """Time axis of a transient problem."""

    initial: Temperature
    """Temperature of the whole body at time 0."""
    output_times: Sequence[float] | FloatArray
    """Times of the results in s, ascending. The last one ends the calculation."""
    tolerance: float
    """Largest estimated error in K of one time step."""


def _raise_failures(solution: _native.Solution, found: Mapping[str, Result | TransientResult]) -> None:
    if solution.failures:
        message = "; ".join(message for message, _ in solution.failures)
        is_wrong_input = any(is_input for _, is_input in solution.failures)
        raise (InputError if is_wrong_input else SolveError)(message, found)


def _entry(value: object) -> object:
    """Turn a value into the numbers, texts, lists and dictionaries of a problem file."""
    entry = value
    match value:
        case Table():
            entry = [list(pair) for pair in value.values.items()]
        case ExpansionTable():
            entry = {"reference": value.reference, "table": Table(value.values)}
        case AxisPairs():
            entry = {"12": value.a12, "13": value.a13, "23": value.a23}
        case np.ndarray() | np.generic():
            return cast("object", value.tolist())
        case _:
            pass
    if isinstance(entry, Mapping):
        return {str(key): _entry(inner) for key, inner in cast("Mapping[object, object]", entry).items()}
    if isinstance(entry, Sequence) and not isinstance(entry, str):
        return [_entry(inner) for inner in cast("Sequence[object]", entry)]
    return entry


def _entries(described: DataclassInstance, *names: str) -> dict[str, object]:
    """Entries for the fields of these names, or for all fields, if they have a value."""
    values = {name: getattr(described, name) for name in names or [f.name for f in fields(described)]}
    return {name: _entry(value) for name, value in values.items() if value is not None}


def _names(case: LoadCase) -> set[str]:
    """Surfaces and node sets with a load."""
    return {*case.temperature, *case.flux, *case.pressure, *case.traction, *case.force}


@dataclass(frozen=True, eq=False)
class Model:
    """Mesh with materials and the conditions that all load cases share.

    Every region needs a material. Every surface and node set needs a role here or in the load case, or is listed in
    `unused`, so that a misspelt name cannot go unnoticed. ``dataclasses.replace`` makes a copy with changes.

    Example:
        >>> model = Model(mesh, regions={"body": Material(conductivity=167.0)})  # doctest: +SKIP
        >>> result = model.solve(LoadCase(temperature={"base": "20 °C"}, flux={"top": 1e3}))  # doctest: +SKIP

    """

    mesh: Mesh
    regions: Mapping[str, Material | Region] = field(kw_only=True)
    """Material of every region."""
    ties: Mapping[str, Tie] = field(default_factory=dict[str, Tie], kw_only=True)
    """Connections between parts by name."""
    convection: Mapping[str, float] = field(default_factory=dict[str, float], kw_only=True)
    """Film coefficient in W/(m² K) of surfaces that exchange heat with the air."""
    radiation: Mapping[str, float] = field(default_factory=dict[str, float], kw_only=True)
    """Emissivity of surfaces that radiate to their surroundings."""
    enclosures: Mapping[str, Enclosure] = field(default_factory=dict[str, Enclosure], kw_only=True)
    """Groups of surfaces that radiate to each other."""
    conductance: Mapping[str, float] = field(default_factory=dict[str, float], kw_only=True)
    """Conductance in W/(m² K) of surfaces between two regions, and of ties. Without it, parts are bonded."""
    joints: Mapping[str, Joint] = field(default_factory=dict[str, Joint], kw_only=True)
    """Surfaces between two regions whose sides move against each other. If heat is calculated, they need a `conductance` too."""
    supports: Mapping[str, Support] | None = field(default=None, kw_only=True)
    """Surfaces and node sets that are held. With them, the model also calculates the deformation."""
    inertia_relief: bool = field(default=False, kw_only=True)
    """Whether the body has no supports and inertia balances the loads."""
    stress_free: Temperature | None = field(default=None, kw_only=True)
    """Temperature without thermal stress."""
    unused: Sequence[str] = field(default=(), kw_only=True)
    """Surfaces and node sets without a role in the model. Load cases can still use them."""

    def solve(self, case: LoadCase | None = None, *, solver: SolverName = "automatic") -> Result:
        """Solve the steady state of one load case.

        Every call prepares the solution anew. `solve_all` does this once for all its cases.

        Raises:
            InputError: The model and the mesh or the load do not fit together. The message names the entry.
            SolveError: There is no solution, or it cannot be found.

        """
        return self.solve_all({"load": case or LoadCase()}, solver=solver)["load"]

    def solve_all(self, cases: Mapping[str, LoadCase], *, solver: SolverName = "automatic") -> dict[str, Result]:
        """Solve the steady state of several load cases, which takes little longer than one.

        Names of cases consist of letters, digits, ``-`` and ``_``. All cases prescribe temperatures for the same names.

        Raises:
            InputError: The model and the mesh or a load do not fit together. The message names the entry.
            SolveError: A case has no solution, or it cannot be found.

        If only some cases fail, the attribute ``results`` of the exception has the others.

        """
        solution = _native.solve(unwrap(self.mesh), self._description(cases, None), solver)
        found = {name: states[0] for name, states in results(solution).items() if states}
        _raise_failures(solution, found)
        return found

    def solve_transient(
        self,
        case: LoadCase | None = None,
        *,
        initial: Temperature,
        output_times: Sequence[float] | FloatArray,
        tolerance: float,
        solver: SolverName = "automatic",
    ) -> TransientResult:
        """Solve the course in time of one load case.

        Args:
            case: Loads, whose values can be pairs of time and value.
            initial: Temperature of the whole body at time 0.
            output_times: Times of the results in s, ascending. The last one ends the calculation.
            tolerance: Largest estimated error in K of one time step. Errors of many steps add up.
            solver: How to solve the equations.

        Raises:
            InputError: The model and the mesh or the load do not fit together. The message names the entry.
            SolveError: There is no solution, or it cannot be found.

        """
        transient = Transient(initial=initial, output_times=output_times, tolerance=tolerance)
        return self.solve_all_transient({"load": case or LoadCase()}, transient, solver=solver)["load"]

    def solve_all_transient(
        self, cases: Mapping[str, LoadCase], transient: Transient, *, solver: SolverName = "automatic"
    ) -> dict[str, TransientResult]:
        """Solve the course in time of several load cases with the same time axis.

        Raises:
            InputError: The model and the mesh or a load do not fit together. The message names the entry.
            SolveError: A case has no solution, or it cannot be found.

        If only some cases fail, the attribute ``results`` of the exception has the others, and the output times that
        these ones reached.

        """
        solution = _native.solve(unwrap(self.mesh), self._description(cases, transient), solver)
        found = {name: TransientResult(states) for name, states in results(solution).items() if states}
        _raise_failures(solution, found)
        return found

    def _description(self, cases: Mapping[str, LoadCase], transient: Transient | None) -> dict[str, object]:
        """Entries of a problem file. Materials have the names of their regions."""
        regions = {n: r if isinstance(r, Region) else Region(r) for n, r in self.regions.items()}
        named = set[str]().union(*(_names(case) for case in cases.values()))
        description: dict[str, object] = {
            "format": 1,
            "unused": [name for name in self.unused if name not in named],
            "ties": {n: _entries(tie) for n, tie in self.ties.items()},
            "materials": {name: _entries(region.material) for name, region in regions.items()},
            "regions": {
                name: {"material": name, **_entries(region, "axes", "stress_free", "formulation")}
                for name, region in regions.items()
            },
            "enclosures": {n: _entries(e) for n, e in self.enclosures.items()},
            "joints": {n: _entries(joint) for n, joint in self.joints.items()},
            "cases": {name: _entries(case) for name, case in cases.items()},
            **_entries(self, "convection", "radiation", "conductance", "supports", "inertia_relief", "stress_free"),
        }
        if transient is not None:
            description["transient"] = _entries(transient)
        return description

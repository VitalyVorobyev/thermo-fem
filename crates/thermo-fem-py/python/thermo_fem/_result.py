"""Results."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from thermo_fem import _native
from thermo_fem._errors import InputError, MissingResultError
from thermo_fem._mesh import FloatArray, IntArray, Mesh, floats, read_only, wrap

if TYPE_CHECKING:
    import os

    import numpy.typing as npt
    import pyvista as pv


def von_mises(stress: npt.ArrayLike) -> FloatArray:
    """Equivalent stress in Pa of rows with the components xx, yy, zz, yz, xz and xy."""
    rows = floats(stress)
    return _native.von_mises(rows.reshape(-1, rows.shape[-1])).reshape(rows.shape[:-1])


def _vectors(entries: Mapping[str, Sequence[float]] | None) -> Mapping[str, FloatArray]:
    return MappingProxyType({name: _vector(value) for name, value in (entries or {}).items()})


def _vector(value: Sequence[float]) -> FloatArray:
    return read_only(np.array(value, dtype=np.float64))


@dataclass(frozen=True, kw_only=True)
class HeatFlows:
    """Heat by name, in W for a steady state, and in J since time 0 for a transient one.

    It is positive into the body, except for `conductance` and `ties`, through which heat passes inside the body.
    """

    temperature: Mapping[str, float]
    """Through surfaces and nodes with a prescribed temperature."""
    convection: Mapping[str, float]
    radiation: Mapping[str, float]
    flux: Mapping[str, float]
    source: Mapping[str, float]
    conductance: Mapping[str, float]
    """Through joints between two regions, positive out of the region that comes first in the mesh."""
    ties: Mapping[str, float]
    """Through ties, positive from the dependent to the independent side."""
    imbalance: float
    """Heat that entered but is not stored, which is zero apart from rounding."""


@dataclass(frozen=True, kw_only=True, eq=False)
class Forces:
    """Forces on the body in N by name."""

    supports: Mapping[str, FloatArray]
    """Of every support."""
    pressure: Mapping[str, FloatArray]
    traction: Mapping[str, FloatArray]
    force: Mapping[str, FloatArray]
    body_force: Mapping[str, FloatArray]
    gravity: Mapping[str, FloatArray]
    inertia: Mapping[str, FloatArray]
    """Of every region, only without supports."""
    ties: Mapping[str, FloatArray]
    """On the part with the dependent surface. The opposite force acts on the other one."""
    joints: Mapping[str, FloatArray]
    """Of joints that give way, on the part whose region comes first. The opposite force acts on the other one.

    A joint with the same region on both sides is not listed."""
    imbalance: FloatArray
    """Sum of all others except those of ties and joints, which is zero apart from rounding."""


@dataclass(frozen=True, kw_only=True, eq=False)
class Acceleration:
    """Motion of a body without supports, starting from rest."""

    mass: float
    """In kg."""
    centre: FloatArray
    """Centre of mass in m."""
    linear: FloatArray
    """Acceleration of the centre of mass in m/s²."""
    angular: FloatArray
    """Angular acceleration in rad/s²."""


@dataclass(frozen=True, kw_only=True, eq=False)
class NodalStress:
    """Smooth stress at the nodes of one region. Where regions meet, each has its own values."""

    nodes: IntArray
    """Indices of the nodes, ascending."""
    values: FloatArray
    """Stress in Pa with the shape ``(nodes, 6)`` and the components xx, yy, zz, yz, xz and xy."""

    @cached_property
    def von_mises(self) -> FloatArray:
        """Equivalent stress in Pa at each of the nodes."""
        return read_only(von_mises(self.values))


@dataclass(frozen=True, kw_only=True)
class TieFit:
    """How the surfaces of a tie fit. Compare the area with what you expect, because faces too far apart stay open."""

    covered_area: float
    """Connected area in m²."""
    largest_gap: float
    """Largest distance in m between faces that are connected."""


@dataclass(frozen=True, kw_only=True)
class EnclosureView:
    """What the surfaces of an enclosure see."""

    to_surroundings: Mapping[str, float]
    """Share of the radiation of every surface that meets no other one. In a closed enclosure, this is an error of
    the view factors. In an open one, a share larger than expected reveals a forgotten surface."""
    largest_uncertainty: float
    """Largest sum of the estimated errors of the view factors of one face."""


@dataclass(frozen=True, kw_only=True, eq=False)
class RigidMotion:
    """Translation and small rotation closest to the displacement of a surface."""

    centroid: FloatArray
    """Centroid of the surface before the deformation in m."""
    translation: FloatArray
    """Displacement of the centroid in m."""
    rotation: FloatArray
    """Rotation vector in rad."""
    residual: float
    """Root mean square over the area of the displacement that is left, in m."""


AXES_OF_ROWS = 2


@dataclass(frozen=True, kw_only=True, eq=False)
class SurfacePoints:
    """Results at points of a surface, with the accuracy of the elements between the nodes."""

    positions: FloatArray
    """Positions in m with the shape ``(points, 3)``, without displacement."""
    distances: FloatArray
    """Distance in m of each of them from the position asked for."""
    nodes: IntArray
    """Nodes of the triangle around each point."""
    weights: FloatArray
    """Weight of each of these nodes in the value at the point."""
    result: Result = field(repr=False)
    """Result that they belong to."""

    def values(self, values: npt.ArrayLike) -> FloatArray:
        """Interpolate values at all nodes of the mesh, either one or several for each node."""
        array = np.asarray(values, dtype=np.float64)
        if array.shape[:1] != (len(self.result.mesh.points),):
            raise InputError(f"values: expected one row for each node, not the shape {array.shape}")
        found: FloatArray = np.einsum("pn,pn...->p...", self.weights, array[self.nodes])
        return found

    @property
    def temperature(self) -> FloatArray:
        """Temperature in K at each point."""
        return self.values(self.result.temperature)

    @property
    def displacement(self) -> FloatArray:
        """Displacement in m with the shape ``(points, 3)``."""
        return self.values(self.result.displacement)


class SurfaceResult:
    """Results on one side of a named surface."""

    def __init__(self, state: _native.State, result: Result, name: str, *, opposite: bool) -> None:
        self.name = name
        self._state = state
        self._result = result
        self._opposite = opposite
        self.nodes: IntArray = read_only(state.surface_nodes(name, opposite))
        """Indices of the nodes, ascending."""

    def mean(self, values: npt.ArrayLike) -> float:
        """Mean over the area of values at all nodes of the mesh."""
        array = floats(values)
        if array.ndim != 1:
            raise InputError(f"values: expected one number for each node, not the shape {array.shape}")
        return self._state.surface_mean(self.name, self._opposite, array)

    def mean_temperature(self) -> float:
        """Mean temperature over the area in K."""
        return self.mean(self._result.temperature)

    def at(self, points: npt.ArrayLike) -> SurfacePoints:
        """Evaluate results at the points of the surface closest to the given ones.

        Args:
            points: Positions in m, three coordinates in each row. They need not be nodes.

        Example:
            >>> centre = result.surface("lid").at([[0.05, 0.03, 0.02]])  # doctest: +SKIP
            >>> centre.displacement[0]  # doctest: +SKIP

        """
        array = floats(points)
        if array.ndim != AXES_OF_ROWS:
            raise InputError(f"points: expected rows of three coordinates, not the shape {array.shape}")
        nodes, weights, positions = self._state.surface_points(self.name, self._opposite, array)
        return SurfacePoints(
            positions=read_only(positions),
            distances=read_only(np.linalg.norm(positions - array, axis=1)),
            nodes=read_only(nodes),
            weights=read_only(weights),
            result=self._result,
        )

    def rigid_motion(self) -> RigidMotion:
        """Fit a rigid motion to the displacement, such as the shift and tilt of a mirror."""
        motion = self._state.rigid_motion(self.name, self._opposite)
        if motion is None:
            raise MissingResultError(NO_DEFORMATION)
        centroid, translation, rotation, residual = motion
        return RigidMotion(
            centroid=_vector(centroid),
            translation=_vector(translation),
            rotation=_vector(rotation),
            residual=residual,
        )

    def __repr__(self) -> str:
        return f"<SurfaceResult of {self.name}: {len(self.nodes)} nodes>"


NO_DEFORMATION = "there is no deformation, because the model has neither `supports` nor `inertia_relief`"


class Result:
    """Results of a load case, or of one output time. Arrays are read-only.

    Results that the model does not calculate raise `MissingResultError`, so that ``hasattr`` tells what there is.
    """

    def __init__(self, state: _native.State, mesh: Mesh, report: Mapping[str, Any], common: Mapping[str, Any]) -> None:
        self._state = state
        self.mesh = mesh
        """Mesh that the results belong to. Joints with a conductance have their own nodes on each side, which makes
        it differ from the mesh of the model."""
        self.report: Mapping[str, Any] = MappingProxyType(dict(report))
        """Summary of this case with the entries of ``report.json`` of the command line, which also has the accuracy of
        the solution and the differences between both sides of ties."""
        self.time: float | None = report.get("time")
        """Time in s, or None for a steady state."""
        self.solver: str = common["solver"]
        """How the equations were solved."""
        ties = {
            n: TieFit(covered_area=t["covered_area"], largest_gap=t["largest_gap"]) for n, t in common["ties"].items()
        }
        self.ties: Mapping[str, TieFit] = MappingProxyType(ties)
        """How the surfaces of every tie fit."""
        views = {
            name: EnclosureView(
                to_surroundings=MappingProxyType(view["to_surroundings"]),
                largest_uncertainty=view["largest_uncertainty"],
            )
            for name, view in common["enclosures"].items()
        }
        self.enclosures: Mapping[str, EnclosureView] = MappingProxyType(views)
        """What the surfaces of every enclosure see."""

    @cached_property
    def temperature(self) -> FloatArray:
        """Temperature in K at every node."""
        values = self._state.temperature()
        if values is None:
            raise MissingResultError("there is no temperature, because no material has a conductivity")
        return read_only(values)

    @cached_property
    def displacement(self) -> FloatArray:
        """Displacement in m at every node with the shape ``(nodes, 3)``."""
        return self._deformation(self._state.displacement())

    @cached_property
    def element_stress(self) -> FloatArray:
        """Mean stress of every element in Pa with the components xx, yy, zz, yz, xz and xy."""
        return self._deformation(self._state.element_stress())

    @cached_property
    def nodal_stress(self) -> Mapping[str, NodalStress]:
        """Smooth stress at the nodes of every region."""
        regions = self._state.nodal_stress()
        if not regions:
            raise MissingResultError(NO_DEFORMATION)
        stress = {n: NodalStress(nodes=read_only(i), values=read_only(v)) for n, i, v in regions}
        return MappingProxyType(stress)

    @cached_property
    def heat(self) -> HeatFlows:
        """Where the heat comes from and where it goes."""
        if "heat" not in self.report:
            raise MissingResultError("there is no temperature, because no material has a conductivity")
        heat: dict[str, Any] = {"ties": {}, **self.report["heat"]}
        return HeatFlows(**heat)

    @cached_property
    def forces(self) -> Forces:
        """Forces of supports and loads."""
        forces = dict(self._report_of_deformation()["force"])
        imbalance = _vector(forces.pop("imbalance"))
        named = {"inertia": None, "ties": None, "joints": None, **forces}
        return Forces(**{name: _vectors(values) for name, values in named.items()}, imbalance=imbalance)

    @cached_property
    def acceleration(self) -> Acceleration:
        """Acceleration of a body without supports."""
        acceleration = self._report_of_deformation().get("acceleration")
        if acceleration is None:
            raise MissingResultError("there is no acceleration, because the body has supports")
        vectors = {name: _vector(acceleration[name]) for name in ("centre", "linear", "angular")}
        return Acceleration(mass=acceleration["mass"], **vectors)

    def surface(self, name: str, *, opposite: bool = False) -> SurfaceResult:
        """Evaluate results on a surface.

        Args:
            name: Name of the surface in the mesh.
            opposite: Whether to take the other side of a surface between two regions, instead of the side of the region
                that comes first in the mesh.

        Raises:
            InputError: There is no such surface or side.

        """
        return SurfaceResult(self._state, self, name, opposite=opposite)

    def write_vtu(self, path: str | os.PathLike[str]) -> None:
        """Write all fields to a file for ParaView.

        Raises:
            OSError: The file cannot be written.

        """
        self._state.write_vtu(path)

    def to_pyvista(self) -> pv.UnstructuredGrid:
        """Convert to a mesh of `PyVista <https://pyvista.org>`_ with all fields, named as in a file.

        For example, ``T`` is the temperature and ``u`` the displacement.
        This needs PyVista: ``pip install "thermo-fem[pyvista]"``.

        Example:
            >>> grid = result.to_pyvista()  # doctest: +SKIP
            >>> grid.warp_by_vector("u", factor=1000).plot(scalars="T")  # doctest: +SKIP

        """
        import pyvista  # noqa: PLC0415 # optional

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.vtu"
            self.write_vtu(path)
            return pyvista.UnstructuredGrid(path)

    def _report_of_deformation(self) -> Mapping[str, Any]:
        if "deformation" not in self.report:
            raise MissingResultError(NO_DEFORMATION)
        deformation: Mapping[str, Any] = self.report["deformation"]
        return deformation

    @staticmethod
    def _deformation(values: FloatArray | None) -> FloatArray:
        if values is None:
            raise MissingResultError(NO_DEFORMATION)
        return read_only(values)

    def __repr__(self) -> str:
        parts = [] if self.time is None else [f"at {self.time:g} s"]
        if "temperature" in self.report:
            extremes = self.report["temperature"]
            parts.append(f"{extremes['minimum']:.2f} to {extremes['maximum']:.2f} K")
        if "deformation" in self.report:
            parts.append(f"displacement up to {self.report['deformation']['maximum']:.3g} m")
        return f"<Result: {', '.join(parts)}>"


class TransientResult(Sequence[Result]):
    """Results at the output times of a transient load case, as a sequence."""

    def __init__(self, states: Sequence[Result]) -> None:
        self._states = tuple(states)

    @cached_property
    def times(self) -> FloatArray:
        """Output times in s."""
        return read_only(np.array([state.time for state in self._states], dtype=np.float64))

    @cached_property
    def temperature(self) -> FloatArray:
        """Temperature in K with the shape ``(times, nodes)``."""
        return read_only(np.stack([state.temperature for state in self._states]))

    @property
    def mesh(self) -> Mesh:
        """Mesh that the results belong to, see `Result.mesh`."""
        return self._states[0].mesh

    @overload
    def __getitem__(self, index: int) -> Result: ...
    @overload
    def __getitem__(self, index: slice) -> Sequence[Result]: ...
    def __getitem__(self, index: int | slice) -> Result | Sequence[Result]:
        return self._states[index]

    def __len__(self) -> int:
        return len(self._states)

    def __repr__(self) -> str:
        return f"<TransientResult: {len(self)} output times from {self.times[0]:g} to {self.times[-1]:g} s>"


def results(solution: _native.Solution) -> dict[str, list[Result]]:
    """Results of every case: one of a steady problem, otherwise one for each output time."""
    whole: dict[str, Any] = json.loads(solution.report)
    common: dict[str, Any] = {"ties": {}, "enclosures": {}, **{key: whole[key] for key in whole if key != "cases"}}
    mesh = wrap(solution.mesh())
    found: dict[str, list[Result]] = {}
    for name, states in solution.cases:
        report: dict[str, Any] = whole["cases"][name]
        # A steady case is its own output, and has none if it failed.
        outputs: list[dict[str, Any]] = report.get("outputs", [report] if states else [])
        found[name] = [Result(state, mesh, output, common) for state, output in zip(states, outputs, strict=True)]
    return found

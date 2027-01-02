"""Meshes."""

from __future__ import annotations

from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import numpy.typing as npt

from thermo_fem import _native
from thermo_fem._errors import InputError

if TYPE_CHECKING:
    import os
    from collections.abc import Mapping

FloatArray: TypeAlias = npt.NDArray[np.float64]
IntArray: TypeAlias = npt.NDArray[np.int64]


def read_only(array: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Protect an array that several users share."""
    array.flags.writeable = False
    return array


def floats(values: npt.ArrayLike) -> FloatArray:
    """Convert values for the native module, which reads columns of packed records at wrong places."""
    return np.require(np.asarray(values, dtype=np.float64), requirements=["ALIGNED", "C_CONTIGUOUS"])


def _floats(name: str, values: npt.ArrayLike, axes: int) -> FloatArray:
    array = floats(values)
    if array.ndim != axes:
        raise InputError(f"{name}: expected an array with {axes} axes, not {array.ndim}")
    return array


def _indices(name: str, values: npt.ArrayLike, axes: int) -> IntArray:
    array = np.asarray(values)
    # An empty list has the type of floating-point numbers.
    if array.size and array.dtype.kind not in "iu":
        raise InputError(f"{name}: expected integer indices, not {array.dtype}")
    if array.ndim != axes:
        raise InputError(f"{name}: expected an array with {axes} axes, not {array.ndim}")
    return np.require(array.astype(np.int64, copy=False), requirements=["ALIGNED", "C_CONTIGUOUS"])


class Mesh:
    """Tetrahedra with named regions, surfaces and sets of nodes.

    Args:
        points: Coordinates in m, one row for each node.
        tetrahedra: Indices of 4 or 10 nodes in each row. With 10, the nodes on the edges 0-1, 1-2, 0-2, 0-3, 1-3 and
            2-3 follow the corners, which is the order of VTK, meshio and CalculiX. Gmsh swaps the last two.
            The four corners have a positive volume: node 3 lies on the side to which 0, 1, 2 turn right-handed.
        regions: Indices of the elements of each region. Together they contain each element once. Without it, all
            elements belong to the region ``"body"``.
        surfaces: Triangles of each surface as rows of 3 or 6 nodes, which are faces of the tetrahedra. The nodes on the
            edges 0-1, 1-2 and 0-2 follow the corners.
        node_sets: Indices of the nodes of each set.

    Raises:
        InputError: An array has the wrong shape or an index that does not exist.

    """

    def __init__(
        self,
        points: npt.ArrayLike,
        tetrahedra: npt.ArrayLike,
        *,
        regions: Mapping[str, npt.ArrayLike] | None = None,
        surfaces: Mapping[str, npt.ArrayLike] | None = None,
        node_sets: Mapping[str, npt.ArrayLike] | None = None,
    ) -> None:
        elements = _indices("tetrahedra", tetrahedra, 2)
        named_regions: Mapping[str, npt.ArrayLike] = {"body": np.arange(len(elements))} if regions is None else regions
        self._native = _native.Mesh(
            _floats("points", points, 2),
            elements,
            [(name, _indices(f"regions: `{name}`", v, 1)) for name, v in named_regions.items()],
            [(name, _indices(f"surfaces: `{name}`", v, 2)) for name, v in (surfaces or {}).items()],
            [(name, _indices(f"node_sets: `{name}`", v, 1)) for name, v in (node_sets or {}).items()],
        )

    @cached_property
    def points(self) -> FloatArray:
        """Coordinates in m with the shape ``(nodes, 3)``."""
        return read_only(self._native.points())

    @cached_property
    def tetrahedra(self) -> IntArray:
        """Nodes of every element with the shape ``(elements, 4)`` or ``(elements, 10)``."""
        return read_only(self._native.tetrahedra())

    @cached_property
    def regions(self) -> Mapping[str, IntArray]:
        """Indices of the elements of every region."""
        return MappingProxyType({name: read_only(values) for name, values in self._native.regions()})

    @cached_property
    def surfaces(self) -> Mapping[str, IntArray]:
        """Triangles of every surface with the shape ``(triangles, 3)`` or ``(triangles, 6)``."""
        return MappingProxyType({name: read_only(values) for name, values in self._native.surfaces()})

    @cached_property
    def node_sets(self) -> Mapping[str, IntArray]:
        """Indices of the nodes of every set."""
        return MappingProxyType({name: read_only(values) for name, values in self._native.node_sets()})

    def nearest_node(self, point: npt.ArrayLike) -> int:
        """Index of the node closest to a point in m. Compare its position if the distance matters."""
        return int(np.argmin(np.linalg.norm(self.points - _floats("point", point, 1), axis=1)))

    def with_node_sets(self, node_sets: Mapping[str, npt.ArrayLike]) -> Mesh:
        """Copy the mesh and add sets of nodes, such as points that hold the body.

        Example:
            >>> mesh.with_node_sets({"corner": [mesh.nearest_node([0, 0, 0])]})  # doctest: +SKIP

        """
        return Mesh(
            self.points,
            self.tetrahedra,
            regions=self.regions,
            surfaces=self.surfaces,
            node_sets={**self.node_sets, **node_sets},
        )

    def __repr__(self) -> str:
        nodes, (elements, corners) = len(self.points), self.tetrahedra.shape
        groups = (("regions", self.regions), ("surfaces", self.surfaces), ("node sets", self.node_sets))
        names = "".join(f", {kind}: {', '.join(found)}" for kind, found in groups if found)
        return f"<Mesh: {nodes} nodes, {elements} tetrahedra with {corners} nodes{names}>"


# Only these two functions know how a mesh holds the one of the native module.


def wrap(native: _native.Mesh) -> Mesh:
    """Make a mesh of one from the native module."""
    mesh = Mesh.__new__(Mesh)
    mesh._native = native  # noqa: SLF001 # pyright: ignore[reportPrivateUsage]
    return mesh


def unwrap(mesh: Mesh) -> _native.Mesh:
    """Give the mesh of the native module."""
    return mesh._native  # noqa: SLF001 # pyright: ignore[reportPrivateUsage]


def read_mesh(path: str | os.PathLike[str], *further: str | os.PathLike[str]) -> Mesh:
    """Read a mesh file of Gmsh, or several files with one part each, whose names must differ.

    Raises:
        OSError: A file cannot be read, such as ``FileNotFoundError``.
        InputError: A file is not a valid mesh.

    """
    return wrap(_native.read_mesh([path, *further]))


def join_meshes(*parts: Mesh) -> Mesh:
    """Put parts into one mesh, which a `Tie` can connect.

    Indices of every further part continue after those of the parts before.

    Raises:
        InputError: There is no part, or linear and quadratic elements occur together.

    """
    return wrap(_native.Mesh.join([unwrap(part) for part in parts]))

"""Use with other packages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

import thermo_fem as tf

BOARD = Path(__file__).parents[3] / "validation" / "reference" / "bonded_board" / "mesh.msh"


def test_meshio_has_the_same_order_of_nodes() -> None:
    meshio = pytest.importorskip("meshio")
    source, expected = meshio.read(BOARD), tf.read_mesh(BOARD)
    triangles, lid = source.cells_dict["triangle6"], source.cell_sets_dict["lid"]["triangle6"]
    mesh = tf.Mesh(source.points, source.cells_dict["tetra10"], surfaces={"lid": triangles[lid]})

    def positions(mesh: tf.Mesh, elements: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        rows = mesh.points[elements].reshape(len(elements), -1)
        return rows[np.lexsort(rows.T)]

    np.testing.assert_array_equal(positions(mesh, mesh.tetrahedra), positions(expected, expected.tetrahedra))
    np.testing.assert_array_equal(positions(mesh, mesh.surfaces["lid"]), positions(expected, expected.surfaces["lid"]))


def test_pyvista_has_the_fields_of_a_result() -> None:
    pytest.importorskip("pyvista")
    mesh = tf.read_mesh(BOARD)
    model = tf.Model(
        mesh,
        regions=dict.fromkeys(mesh.regions, tf.Material(conductivity=20.0)),
        convection={"lid": 15.0},
        unused=[name for name in (*mesh.surfaces, *mesh.node_sets) if name != "lid"],
    )
    result = model.solve(tf.LoadCase(ambient={"lid": 300.0}, source={"chip": 1e6}))
    grid = result.to_pyvista()
    np.testing.assert_array_equal(grid.points, mesh.points)
    np.testing.assert_array_equal(grid.point_data["T"], result.temperature)
    assert grid.n_cells == len(mesh.tetrahedra)
    # The volume uses the order of the nodes.
    region = np.asarray(grid.cell_data["region"])
    assert sorted(np.bincount(region.astype(np.int64))) == sorted(len(cells) for cells in mesh.regions.values())


def test_pyvista_warps_by_the_displacement(bar: tf.Mesh) -> None:
    pytest.importorskip("pyvista")
    steel = tf.Material(conductivity=15.0, young=200e9, poisson=0.3, expansion=12e-6)
    model = tf.Model(bar, regions={"body": steel}, supports={"left": tf.FIXED}, stress_free="20 °C", unused=["right"])
    result = model.solve(tf.LoadCase(temperature={"left": "60 °C"}))
    grid = result.to_pyvista()
    moved = np.asarray(grid.warp_by_vector("u", factor=1000).points) - np.asarray(grid.points)
    np.testing.assert_allclose(moved, 1000 * result.displacement, atol=1e-12)

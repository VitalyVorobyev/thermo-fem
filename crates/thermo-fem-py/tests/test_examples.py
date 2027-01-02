"""The examples in the book run, and agree with CalculiX or an exact value."""

from __future__ import annotations

import csv
import runpy
from pathlib import Path

import numpy as np
import pytest

import thermo_fem as tf

EXAMPLES = Path(__file__).parents[1] / "examples"
REFERENCE = Path(__file__).parents[3] / "validation" / "reference" / "bonded_board"


def test_assembly(tmp_path: Path) -> None:
    main = runpy.run_path(str(EXAMPLES / "assembly.py"))["main"]
    result: tf.Result = main(str(REFERENCE / "mesh.msh"), str(tmp_path / "assembly.vtu"))
    assert (tmp_path / "assembly.vtu").stat().st_size > 0
    with (REFERENCE / "nodal.csv").open() as file:
        rows = [row for row in csv.DictReader(file) if float(row["time"]) == 1.0]
    # Nodes of the reference can have another order, but no two are at the same place.
    nodes = {tuple(np.round(point, 9)): index for index, point in enumerate(result.mesh.points)}
    found = [nodes[tuple(np.round([float(row[c]) for c in "xyz"], 9))] for row in rows]
    assert len(set(found)) == len(nodes)
    temperature = np.array([float(row["T"]) for row in rows])
    displacement = np.array([[float(row[c]) for c in ("ux", "uy", "uz")] for row in rows])
    # 1e-4 of the ranges of 32 K and 65 µm.
    np.testing.assert_allclose(result.temperature[found], temperature, rtol=0, atol=3.2e-3)
    np.testing.assert_allclose(result.displacement[found], displacement, rtol=0, atol=6.5e-9)


def test_arrays() -> None:
    states: tf.TransientResult = runpy.run_path(str(EXAMPLES / "arrays.py"))["main"]()
    # All heat stays in the plate: 5 kW/m² for 5 s and then 50 s, in 0.01 m with a heat capacity of 4 MJ/(m³ K).
    heat = states[-1].heat.flux["top"]
    assert heat == pytest.approx(5e3 * 55 * 0.01, rel=1e-9)
    assert states[-1].report["stored"] == pytest.approx(heat, rel=1e-9)
    rise = float(np.mean(states[-1].temperature)) - 293.15
    assert rise == pytest.approx(5e3 * 55 / (0.01 * 4e6), rel=0.05)


def test_parts() -> None:
    meshes = Path(__file__).parents[3] / "validation" / "tests" / "data" / "tied"
    main = runpy.run_path(str(EXAMPLES / "parts.py"))["main"]
    result: tf.Result = main(str(meshes / "board.msh"), str(meshes / "chip.msh"))
    # 5 kW/m² through 2 mm of the board, the glue and, as a parabola, 1 mm of the chip.
    rise = 5e3 * 0.002 / 20 + 5e3 / 5e3 + 5e6 * 0.001**2 / (2 * 150)
    assert result.surface("chip_top").mean_temperature() == pytest.approx(293.15 + rise, abs=1e-9)
    assert result.ties["glue"].covered_area == pytest.approx(4e-4)


def test_problem_with_a_joint_that_gives_way() -> None:
    validation = Path(__file__).parents[3] / "validation"
    problem = tf.read_problem(validation / "cases" / "glued_carrier" / "problem.toml")
    result = problem.solve()["operation"]
    with (validation / "reference" / "glued_carrier" / "nodal.csv").open() as file:
        rows = list(csv.DictReader(file))
    # Both sides of the joint have the same position, so each row takes the closest value there.
    nodes: dict[tuple[float, ...], list[int]] = {}
    for index, point in enumerate(result.mesh.points):
        nodes.setdefault(tuple(np.round(point, 9)), []).append(index)
    largest = 1e-4 * max(float(np.hypot.reduce([float(row[c]) for c in ("ux", "uy", "uz")])) for row in rows)
    for row in rows:
        here = nodes[tuple(np.round([float(row[c]) for c in "xyz"], 9))]
        expected = np.array([float(row[c]) for c in ("ux", "uy", "uz")])
        difference = np.linalg.norm(result.displacement[here] - expected, axis=1).min()
        assert difference <= largest

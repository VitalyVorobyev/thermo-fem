"""Every problem file gives the same results as the command line, whose results are compared with CalculiX."""

from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

import thermo_fem as tf

if TYPE_CHECKING:
    from collections.abc import Iterator

CASES = Path(__file__).parents[3] / "validation" / "cases"
PROGRAM = os.environ.get("THERMO_FEM_PROGRAM")
SLOW = {"cold_start_assembly", "orbiting_module", "warmup_assembly"}
"""Transient cases with many time steps."""
PROBLEMS = [
    pytest.param(path, id=path.parent.name, marks=[pytest.mark.slow] if path.parent.name in SLOW else [])
    for path in sorted(CASES.glob("*/problem.toml"))
]
ROUNDING = 1e-9
"""Relative to the largest value. Parallel sums differ in their last digits from run to run."""


def numbers(entry: object, at: str = "") -> Iterator[tuple[str, float]]:
    """All numbers of a report with their keys."""
    if isinstance(entry, dict):
        for key, value in cast("dict[str, object]", entry).items():
            yield from numbers(value, f"{at}.{key}")
    elif isinstance(entry, list):
        for index, value in enumerate(cast("list[object]", entry)):
            yield from numbers(value, f"{at}[{index}]")
    elif isinstance(entry, float | int):
        yield at, float(entry)


@pytest.mark.skipif(PROGRAM is None, reason="THERMO_FEM_PROGRAM is not the path of the command-line program")
@pytest.mark.parametrize("path", PROBLEMS)
def test_results_are_those_of_the_command_line(path: Path, tmp_path: Path) -> None:
    assert PROGRAM is not None
    subprocess.run([PROGRAM, "solve", path, "--output", tmp_path, "--csv"], check=True, capture_output=True)
    report = json.loads((tmp_path / "report.json").read_text())["cases"]
    with (tmp_path / "nodal.csv").open() as file:
        rows = list(csv.DictReader(file))

    problem = tf.read_problem(path)
    states: list[tuple[str, tf.Result]]
    if problem.transient is None:
        states = list(problem.solve().items())
    else:
        states = [(name, state) for name, all_states in problem.solve_transient().items() for state in all_states]
    assert {name for name, _ in states} == set(report)

    compared = 0
    for name, state in states:
        expected = report[name]
        if state.time is not None:
            expected = next(output for output in expected["outputs"] if output["time"] == state.time)
        found = dict(numbers(dict(state.report)))
        for key, value in numbers(expected):
            if not any(part in key for part in ("error", "imbalance", "corrections", "difference")):
                group = [abs(v) for k, v in numbers(expected) if k.split(".")[:3] == key.split(".")[:3]]
                assert found[key] == pytest.approx(value, rel=ROUNDING, abs=ROUNDING * max(group)), key

        own = [row for row in rows if row["case"] == name and float(row["time"]) == (state.time or 0.0)]
        np.testing.assert_array_equal([[float(row[c]) for c in "xyz"] for row in own], state.mesh.points)
        for columns, attribute in ((("T",), "temperature"), (("ux", "uy", "uz"), "displacement")):
            if hasattr(state, attribute):
                values = np.array([[float(row[c]) for c in columns] for row in own])
                found_values = getattr(state, attribute).reshape(values.shape)
                np.testing.assert_allclose(found_values, values, rtol=0, atol=ROUNDING * np.abs(values).max())
                compared += values.size
    assert compared > 0

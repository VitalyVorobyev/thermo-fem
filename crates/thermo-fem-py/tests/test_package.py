"""What users see: names, types, errors, and results with simple exact values."""

from __future__ import annotations

import dataclasses
import inspect
import math
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import thermo_fem as tf

CONDUCTIVITY = 50.0
STEEL = tf.Material(
    conductivity=CONDUCTIVITY, young=200e9, poisson=0.3, expansion=12e-6, density=8000.0, specific_heat=500.0
)


@pytest.fixture
def model(bar: tf.Mesh) -> tf.Model:
    return tf.Model(bar, regions={"body": STEEL})


def heated(flux: float = 1e3) -> tf.LoadCase:
    return tf.LoadCase(temperature={"left": "20 °C"}, flux={"right": flux})


def test_public_names_are_documented_and_typed() -> None:
    assert tf.__version__ == version("thermo-fem")
    assert files("thermo_fem").joinpath("py.typed").is_file()
    for name in tf.__all__:
        value = getattr(tf, name)
        if inspect.isclass(value) or inspect.isfunction(value):
            assert value.__doc__, name
            assert value.__module__.startswith("thermo_fem"), name


def test_temperature_of_a_heated_bar_is_linear(model: tf.Model) -> None:
    result = model.solve(heated())
    expected = 293.15 + 1e3 / CONDUCTIVITY * model.mesh.points[:, 0]
    np.testing.assert_allclose(result.temperature, expected, rtol=1e-12)
    assert result.heat.flux["right"] == pytest.approx(1e3)
    assert result.heat.temperature["left"] == pytest.approx(-1e3)
    assert abs(result.heat.imbalance) < 1e-9
    right = result.surface("right")
    assert right.mean_temperature() == pytest.approx(293.15 + 40.0)
    assert set(right.nodes) == set(np.flatnonzero(model.mesh.points[:, 0] == 2.0))


def test_free_expansion_has_no_stress(bar: tf.Mesh) -> None:
    sides = ((1.0, 0.0, 0.0),)
    held = tf.Mesh(
        bar.points,
        bar.tetrahedra,
        surfaces=bar.surfaces,
        node_sets={"corner": [0], "edge": np.flatnonzero((bar.points == [0.0, 1.0, 0.0]).all(axis=1))},
    )
    model = tf.Model(
        held,
        regions={"body": STEEL},
        supports={"left": sides, "corner": tf.FIXED, "edge": [[0, 0, 1]]},
        stress_free=tf.celsius(20),
    )
    result = model.solve(tf.LoadCase(temperature={"left": "120 °C"}, flux={"right": 0}))
    np.testing.assert_allclose(result.displacement, 12e-4 * held.points, atol=1e-14)
    assert np.abs(result.element_stress).max() < 1e-3 * 200e9 * 12e-4 * 1e-6
    assert result.nodal_stress["body"].values.shape == (len(held.points), 6)
    motion = result.surface("right").rigid_motion()
    np.testing.assert_allclose(motion.translation, [24e-4, 6e-4, 6e-4], atol=1e-14)
    np.testing.assert_allclose(motion.rotation, 0, atol=1e-14)
    assert not hasattr(result, "acceleration")


def test_a_pushed_free_body_accelerates(bar: tf.Mesh) -> None:
    model = tf.Model(bar, regions={"body": STEEL}, inertia_relief=True, stress_free=300, unused=["left"])
    model = dataclasses.replace(model, regions={"body": dataclasses.replace(STEEL, conductivity=None)})
    model = dataclasses.replace(model, stress_free=None)
    result = model.solve(tf.LoadCase(pressure={"right": 16e3}))
    assert result.acceleration.mass == pytest.approx(16e3)
    np.testing.assert_allclose(result.acceleration.linear, [-1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(result.forces.pressure["right"], [-16e3, 0, 0], atol=1e-6)
    assert not hasattr(result, "temperature")
    with pytest.raises(tf.MissingResultError, match="no material has a conductivity"):
        _ = result.temperature


def test_uniform_heating_in_time(model: tf.Model) -> None:
    """Without exchange, dT/dt = q / (density * specific heat): 4 MW/m³ give 1 K/s. The source starts after 10 s."""
    model = dataclasses.replace(model, unused=["left", "right"])
    case = tf.LoadCase(source={"body": [(0, 0.0), (10, 0.0), (10, 4e6)]})
    results = model.solve_transient(case, initial=300, output_times=[10, 20, 30.0], tolerance=1e-3)
    np.testing.assert_array_equal(results.times, [10, 20, 30])
    np.testing.assert_allclose(results.temperature.mean(axis=1), [300, 310, 320], rtol=1e-9)
    assert [round(float(state.temperature[0])) for state in results] == [300, 310, 320]
    assert results[-1].time == 30.0
    assert len(results[1:]) == 2


def test_cases_share_a_model(model: tf.Model) -> None:
    results = model.solve_all({"weak": heated(1.0), "strong": heated(1e4)}, solver="direct")
    assert list(results) == ["strong", "weak"] or list(results) == ["weak", "strong"]
    assert results["strong"].temperature.max() == pytest.approx(293.15 + 400)


def test_arrays_belong_to_the_result(model: tf.Model) -> None:
    result = model.solve(heated())
    with pytest.raises(ValueError, match="read-only"):
        result.temperature[0] = 0
    assert result.temperature is result.temperature


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"regions": {"body": tf.Material(conductivity=-1.0)}}, r"materials\.body\.conductivity"),
        ({"regions": {"body": tf.Material(conductivity=float("nan"))}}, r"materials\.body\.conductivity"),
        ({"regions": {"bodi": STEEL}}, "no region `bodi`"),
        ({"convection": {"left": 10.0}}, r"cases\.load\.ambient"),
        ({"unused": ["top"]}, "no surface or node set `top`"),
        ({"radiation": {"left": "high"}}, r"radiation\.left"),
    ],
)
def test_wrong_entries_are_named(model: tf.Model, change: dict[str, Any], message: str) -> None:
    with pytest.raises(tf.InputError, match=message) as error:
        dataclasses.replace(model, **change).solve(heated())
    assert isinstance(error.value, ValueError)
    assert isinstance(error.value, tf.Error)


def test_forgotten_surfaces_are_errors_but_unused_ones_can_have_loads(model: tf.Model) -> None:
    only_left = tf.LoadCase(temperature={"left": 300})
    with pytest.raises(tf.InputError, match="surface `right`"):
        model.solve(only_left)
    model = dataclasses.replace(model, unused=["right"])
    model.solve(only_left)
    model.solve(heated())


def test_no_solution_is_another_error(model: tf.Model) -> None:
    table = tf.Table({300.0: 50.0, 310.0: 51.0})
    model = dataclasses.replace(model, regions={"body": tf.Material(conductivity=table)})
    with pytest.raises(tf.SolveError, match=r"load case `load`: .*310"):
        model.solve(tf.LoadCase(temperature={"left": 305}, flux={"right": 1e3}))


def test_other_cases_survive_one_without_solution(model: tf.Model) -> None:
    steel = dataclasses.replace(STEEL, conductivity=tf.Table({250.0: 50.0, 400.0: 50.0}))
    model = dataclasses.replace(model, regions={"body": steel})
    with pytest.raises(tf.SolveError, match="load case `hot`") as error:
        model.solve_all({"hot": heated(1e6), "warm": heated()})
    assert list(error.value.results) == ["warm"]
    assert error.value.results["warm"].temperature.max() == pytest.approx(333.15)

    rising = tf.LoadCase(source={"body": [(0, 0.0), (10, 0.0), (10, 4e7)]})
    model = dataclasses.replace(model, unused=["left", "right"])
    with pytest.raises(tf.SolveError) as error:
        model.solve_transient(rising, initial=300, output_times=[10, 1000], tolerance=1.0)
    np.testing.assert_array_equal(error.value.results["load"].times, [10])


def test_other_cases_survive_wrong_loads_of_one(bar: tf.Mesh) -> None:
    """Both surfaces share an edge, whose temperatures are compared only when the case is solved."""
    below = [
        triangle
        for nodes in bar.tetrahedra
        for triangle in (nodes[[0, 2, 1]], nodes[[0, 1, 3]], nodes[[1, 2, 3]], nodes[[0, 3, 2]])
        if np.all(bar.points[triangle, 2] == 0)
    ]
    mesh = tf.Mesh(bar.points, bar.tetrahedra, surfaces={**bar.surfaces, "below": np.array(below)})
    model = tf.Model(mesh, regions={"body": STEEL}, unused=["right"])
    cases = {
        "good": tf.LoadCase(temperature={"left": 300, "below": 300}),
        "bad": tf.LoadCase(temperature={"left": 300, "below": 310}),
    }
    with pytest.raises(tf.InputError, match="load case `bad`") as error:
        model.solve_all(cases)
    np.testing.assert_allclose(error.value.results["good"].temperature, 300)


def test_temperatures_survive_a_failed_deformation(bar: tf.Mesh) -> None:
    steel = dataclasses.replace(STEEL, young=tf.Table({290.0: 200e9, 320.0: 190e9}))
    model = tf.Model(bar, regions={"body": steel}, supports={"left": tf.FIXED}, stress_free=300, unused=["right"])
    with pytest.raises(tf.SolveError, match="load case `load`") as error:
        model.solve(tf.LoadCase(temperature={"left": 330}))
    result = error.value.results["load"]
    np.testing.assert_allclose(result.temperature, 330)
    with pytest.raises(tf.MissingResultError):
        _ = result.displacement

    # It warms up by 1 K in each second.
    heating = tf.LoadCase(source={"body": 8000 * 500.0})
    with pytest.raises(tf.SolveError, match="load case `load`: deformation at 30") as error:
        model.solve_transient(heating, initial=300, output_times=[10, 30, 50], tolerance=0.1)
    states = error.value.results["load"]
    assert [state.temperature.max() for state in states] == pytest.approx([310, 330, 350])
    assert states[0].displacement.shape == bar.points.shape
    with pytest.raises(tf.MissingResultError):
        _ = states[1].displacement


def test_columns_of_packed_records_are_read_correctly(bar: tf.Mesh) -> None:
    nodes = np.zeros(len(bar.points), dtype=[("id", "<i4"), ("xyz", "<f8", 3), ("value", "<f8")])
    nodes["xyz"], nodes["value"] = bar.points, bar.points[:, 1]
    cells = np.zeros(len(bar.tetrahedra), dtype=[("id", "<i2"), ("nodes", "<i8", 4)])
    cells["nodes"] = bar.tetrahedra
    mesh = tf.Mesh(nodes["xyz"], cells["nodes"], surfaces=bar.surfaces)
    np.testing.assert_array_equal(mesh.points, bar.points)
    np.testing.assert_array_equal(mesh.tetrahedra, bar.tetrahedra)
    result = tf.Model(mesh, regions={"body": STEEL}).solve(heated())
    assert result.surface("left").mean(nodes["value"]) == pytest.approx(0.5)


def test_steps_that_become_too_small_are_no_wrong_input(model: tf.Model) -> None:
    """A rise within the smallest difference of two times is no jump, and no step resolves it."""
    model = dataclasses.replace(model, unused=["left", "right"])
    steep = tf.LoadCase(source={"body": [(0.3, 0.0), (math.nextafter(0.3, 1), 1e37)]})
    with pytest.raises(tf.SolveError, match="load case `load`") as error:
        model.solve_transient(steep, initial=300, output_times=[0.1, 1.0], tolerance=1.0)
    np.testing.assert_array_equal(error.value.results["load"].times, [0.1])


def test_node_sets_can_be_added(bar: tf.Mesh) -> None:
    corner = bar.nearest_node([1.99, 1.0, 0.98])
    np.testing.assert_allclose(bar.points[corner], [2, 1, 1])
    mesh = bar.with_node_sets({"corner": [corner]})
    assert list(mesh.node_sets) == ["corner"]
    assert list(mesh.surfaces) == list(bar.surfaces)
    assert not bar.node_sets


def test_problem_files_are_read_as_by_the_command_line(tmp_path: Path) -> None:
    """Line breaks and a comma at the end of an inline table are new in TOML 1.1."""
    mesh = Path(__file__).parents[3] / "validation" / "tests" / "data" / "tied" / "chip.msh"
    text = f"""format = 1
mesh = '{mesh}'
unused = ["chip_x", "chip_y"]
[materials.m]
conductivity = [["0 °C", 20], ["100 °C", 20.0]]
[regions]
chip = {{
    material = "m",
}}
[cases.a]
temperature = {{ chip_bottom = 300 }}
flux = {{ chip_top = 2e4 }}
"""
    path = tmp_path / "problem.toml"
    path.write_text(text, encoding="utf-8")
    result = tf.read_problem(path).solve()["a"]
    assert result.surface("chip_top").mean_temperature() == pytest.approx(301)
    path.write_text(text.replace("format = 1", "format = 1\nnew = 2"), encoding="utf-8")
    with pytest.raises(tf.InputError, match=r"problem\.toml: .*line 2"):
        tf.read_problem(path)
    broken = tmp_path / "broken.msh"
    broken.write_text("nothing", encoding="utf-8")
    with pytest.raises(tf.InputError, match=r"broken\.msh"):
        tf.read_mesh(mesh, broken)


def test_meshes_are_checked(bar: tf.Mesh) -> None:
    points, tetrahedra = bar.points, bar.tetrahedra
    for arguments, message in [
        ((points[:, :2], tetrahedra), "three coordinates"),
        ((points, tetrahedra[:, :3]), "4 or 10 nodes"),
        ((points, tetrahedra.astype(float)), "integer indices"),
        ((points, tetrahedra[0]), "2 axes"),
        ((points[:4], tetrahedra), "node"),
        ((points, -tetrahedra), "not an index"),
    ]:
        with pytest.raises(tf.InputError, match=message):
            tf.Mesh(*arguments)
    with pytest.raises(FileNotFoundError, match=r"none\.msh"):
        tf.read_mesh("none.msh")


def test_values_between_nodes(model: tf.Model) -> None:
    result = model.solve(heated())
    points = result.surface("right").at([[2.3, 0.3, 0.41], [2.0, 0.77, 0.9]])
    np.testing.assert_allclose(points.positions, [[2, 0.3, 0.41], [2, 0.77, 0.9]], atol=1e-14)
    np.testing.assert_allclose(points.distances, [0.3, 0], atol=1e-14)
    np.testing.assert_allclose(points.temperature, 333.15)
    np.testing.assert_allclose(points.values(model.mesh.points), points.positions, atol=1e-14)
    with pytest.raises(tf.InputError, match="rows of three"):
        result.surface("right").at([2.0, 0.5, 0.5])
    with pytest.raises(tf.InputError, match="no finite distance"):
        result.surface("right").at([[np.nan, 0.5, 0.5]])
    with pytest.raises(tf.InputError, match="one row for each node"):
        points.values([1.0, 2.0])


def test_parts_can_be_tied(bar: tf.Mesh) -> None:
    names = {"left": "start", "right": "end"}
    moved = tf.Mesh(
        bar.points + np.array([2.0, 0.0, 0.0]),
        bar.tetrahedra,
        regions={"second": range(len(bar.tetrahedra))},
        surfaces={names[name]: triangles for name, triangles in bar.surfaces.items()},
    )
    both = tf.join_meshes(bar, moved)
    assert len(both.points) == 2 * len(bar.points)
    model = tf.Model(both, regions={"body": STEEL, "second": STEEL}, ties={"glue": tf.Tie("right", "start")})
    case = tf.LoadCase(temperature={"left": 300}, flux={"end": 1e3})
    result = model.solve(case)
    assert result.surface("end").mean_temperature() == pytest.approx(300 + 80)
    joint = dataclasses.replace(model, conductance={"glue": 100.0}).solve(case)
    assert joint.surface("end").mean_temperature() == pytest.approx(300 + 80 + 10)
    assert joint.heat.ties["glue"] == pytest.approx(-1e3)
    assert joint.ties["glue"].covered_area == pytest.approx(1.0)
    assert joint.ties["glue"].largest_gap == pytest.approx(0, abs=1e-12)


def test_a_joint_gives_way(bar: tf.Mesh) -> None:
    is_left = bar.points[bar.tetrahedra].mean(axis=1)[:, 0] < 1.0
    faces = np.concatenate([bar.tetrahedra[is_left][:, f] for f in ([0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2])])
    middle = faces[(bar.points[faces][:, :, 0] == 1.0).all(axis=1)]
    parts = tf.Mesh(
        bar.points,
        bar.tetrahedra,
        regions={"a": np.flatnonzero(is_left), "b": np.flatnonzero(~is_left)},
        surfaces={**bar.surfaces, "glue": middle},
    )
    metal = tf.Material(young=200e9, poisson=0.0)
    model = tf.Model(
        parts,
        regions={"a": metal, "b": metal},
        supports={"left": tf.FIXED},
        stiffness={"glue": tf.Stiffness(normal=1e10, tangential=0.5e10)},
    )
    result = model.solve(tf.LoadCase(traction={"right": [1e6, 0, 0]}))
    # Strain of 1e6 / 200e9 over 2 m, and a gap of 1e6 / 1e10 m.
    motion = result.surface("right").rigid_motion()
    np.testing.assert_allclose(motion.translation, [10e-6 + 100e-6, 0, 0], atol=1e-14)
    np.testing.assert_allclose(result.forces.joints["glue"], [1e6, 0, 0], atol=1e-4)
    np.testing.assert_allclose(result.forces.imbalance, 0, atol=1e-4)
    loose = dataclasses.replace(model, stiffness={"glue": tf.Stiffness(normal=1e10, tangential=0)})
    with pytest.raises(tf.InputError, match="free to move"):
        loose.solve(tf.LoadCase(traction={"right": [1e6, 0, 0]}))


def test_results_can_be_written(model: tf.Model, tmp_path: Path) -> None:
    result = model.solve(heated())
    result.write_vtu(tmp_path / "bar.vtu")
    assert 'Name="T"' in (tmp_path / "bar.vtu").read_text(errors="replace")
    with pytest.raises(OSError, match="missing"):
        result.write_vtu(tmp_path / "missing" / "bar.vtu")


def test_equivalent_stress() -> None:
    np.testing.assert_allclose(
        tf.von_mises([[3.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]), [3.0, 3**0.5]
    )
    assert tf.von_mises([1.0, 1.0, 1.0, 0, 0, 0]) == pytest.approx(0)


def test_short_descriptions(model: tf.Model) -> None:
    assert "nodes, 96 tetrahedra with 4 nodes, regions: body, surfaces: left, right" in repr(model.mesh)
    assert repr(model.solve(heated())) == "<Result: 293.15 to 333.15 K>"

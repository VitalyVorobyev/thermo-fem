"""How far a mirror tilts as its mount warms up, as a program of a user would calculate it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

import thermo_fem as tf

if TYPE_CHECKING:
    from pathlib import Path

ALUMINIUM = tf.Material(
    conductivity=167.0, density=2700.0, specific_heat=896.0, young=69e9, poisson=0.33, expansion=23.6e-6
)
GLASS = tf.Material(
    conductivity=tf.Table({"20 °C": 1.1, "80 °C": 1.2}),
    density=2510.0,
    specific_heat=858.0,
    young=82e9,
    poisson=0.21,
    expansion=7.1e-6,
)


@dataclass(frozen=True)
class Tilt:
    """Answer of the calculation."""

    time: float
    angle: float
    warmest: float
    centre: tuple[float, float, float]


def model(path: Path) -> tf.Model:
    """Describe the mirror in its mount."""
    return tf.Model(
        tf.read_mesh(path),
        regions={"mount": ALUMINIUM, "mirror": tf.Region(GLASS)},
        convection={"outside": 12.0},
        supports={"base": tf.FIXED},
        stress_free="20 °C",
    )


def tilts(path: Path, powers: dict[str, float], centre: tuple[float, float, float]) -> dict[str, list[Tilt]]:
    """Calculate the tilt over an hour for several powers of the heater in W/m³."""
    cases = {
        name: tf.LoadCase(ambient={"outside": tf.celsius(20.0)}, source={"mount": power})
        for name, power in powers.items()
    }
    hour = tf.Transient(initial="20 °C", output_times=[600.0, 3600.0], tolerance=0.01)
    try:
        results = model(path).solve_all_transient(cases, hour)
    except tf.SolveError as error:
        error.add_note(f"finished: {list(error.results)}")
        raise
    found: dict[str, list[Tilt]] = {}
    for name, result in results.items():
        found[name] = []
        for state in result:
            face = state.surface("front")
            x, y, z = face.at([centre]).displacement[0]
            found[name].append(
                Tilt(
                    time=state.time or 0.0,
                    angle=float(np.linalg.norm(face.rigid_motion().rotation)),
                    warmest=float(state.temperature.max()),
                    centre=(float(x), float(y), float(z)),
                )
            )
    return found

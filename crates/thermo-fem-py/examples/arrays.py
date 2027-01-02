"""A plate that heats up, with a mesh from arrays."""

import numpy as np

import thermo_fem as tf


def main() -> tf.TransientResult:
    """Heat one side of a plate and print how its temperature rises."""
    # ANCHOR: mesh
    points = np.array([[x, y, z] for x in (0.0, 0.1) for y in (0.0, 0.1) for z in (0.0, 0.01)])  # m
    tetrahedra = [[0, 4, 6, 7], [0, 6, 2, 7], [0, 2, 3, 7], [0, 3, 1, 7], [0, 1, 5, 7], [0, 5, 4, 7]]
    top = [[1, 5, 7], [1, 7, 3]]
    mesh = tf.Mesh(points, tetrahedra, surfaces={"top": top})
    # ANCHOR_END: mesh

    # ANCHOR: transient
    steel = tf.Material(
        conductivity=tf.Table({"0 °C": 14.6, "200 °C": 17.5}),
        density=8000.0,
        specific_heat=500.0,
    )
    model = tf.Model(mesh, regions={"body": steel})
    heater = tf.LoadCase(flux={"top": [(0.0, 0.0), (10.0, 5e3), (60.0, 5e3)]})  # rises for 10 s
    states = model.solve_transient(heater, initial="20 °C", output_times=[10.0, 30.0, 60.0], tolerance=1e-3)
    for state in states:
        print(f"{state.time:.0f} s: {state.surface('top').mean_temperature():.2f} K")
    # ANCHOR_END: transient
    return states


if __name__ == "__main__":
    main()

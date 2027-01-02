"""Temperature and deformation of a circuit board glued into a housing.

Usage: python assembly.py mesh.msh result.vtu
"""

import sys
from dataclasses import replace

import thermo_fem as tf


def main(mesh_file: str, output: str) -> tf.Result:
    """Solve the problem, print what matters and write a file for ParaView."""
    # ANCHOR: materials
    aluminium = tf.Material(conductivity=167.0, young=69e9, poisson=0.33, expansion=23.6e-6)
    epoxy = tf.Material(conductivity=1.0, young=2.5e9, poisson=0.38, expansion=60e-6)
    ceramic = tf.Material(conductivity=25.0, young=300e9, poisson=0.22, expansion=7e-6)
    laminate = tf.Material(
        conductivity=[20.0, 5.0, 0.4],  # along the three material axes
        young=[22e9, 19e9, 9e9],
        poisson=tf.AxisPairs(a12=0.15, a13=0.4, a23=0.38),
        shear=tf.AxisPairs(a12=4e9, a13=2.5e9, a23=2.2e9),
        expansion=[14e-6, 17e-6, 45e-6],
    )
    # ANCHOR_END: materials

    # ANCHOR: model
    model = tf.Model(
        tf.read_mesh(mesh_file),
        regions={
            "housing": aluminium,
            "adhesive": tf.Region(epoxy, stress_free="80 °C"),  # where it cured
            "board": tf.Region(
                laminate,
                axes=[[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],
                stress_free="120 °C",
            ),
            "chip": ceramic,
        },
        convection={"underside": 60.0, "upper": 15.0, "lid": 15.0},  # W/(m² K)
        supports={
            "p_fixed": tf.FIXED,
            "p_guide": [[-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],  # held along these directions
            "p_rest": [[0.0, 0.0, 1.0]],
        },
        stress_free="20 °C",
        unused=["edge", "tip"],  # have no condition
    )
    # ANCHOR_END: model

    # ANCHOR: solve
    warm = tf.LoadCase(
        temperature={"cold": "20 °C"},
        ambient={"underside": "25 °C", "upper": "35 °C", "lid": "35 °C"},
        source={"chip": 4e6},  # W/m³
    )
    result = model.solve(warm)
    # ANCHOR_END: solve

    # ANCHOR: evaluate
    lid = result.surface("lid")
    motion = lid.rigid_motion()
    print(f"mean temperature of the lid: {lid.mean_temperature():.2f} K")
    print(f"its centre moves by {motion.translation} m")
    print(f"it turns by {motion.rotation} rad")
    print(f"and is {motion.residual:.1e} m from flat (root mean square)")
    corner = lid.at([[0.0, 0.0, 0.02]])  # the closest point of the surface
    print(f"its point at {corner.positions[0]} m moves by {corner.displacement[0]} m")
    print(f"heat through the cold end: {result.heat.temperature['cold']:.3f} W")
    print(f"largest stress in the chip: {result.nodal_stress['chip'].von_mises.max():.2e} Pa")
    result.write_vtu(output)
    # ANCHOR_END: evaluate

    # ANCHOR: variants
    cases = {f"chip_{power}": replace(warm, source={"chip": power * 1e6}) for power in (0, 2, 4)}
    for name, variant in model.solve_all(cases).items():
        print(name, variant.surface("lid").rigid_motion().rotation)

    glue = tf.Region(replace(epoxy, conductivity=3.0), stress_free="80 °C")
    better_glue = replace(model, regions={**model.regions, "adhesive": glue})
    print(f"with better glue: {better_glue.solve(warm).temperature.max():.2f} K")
    # ANCHOR_END: variants
    return result


if __name__ == "__main__":
    main(*sys.argv[1:])

"""A chip glued onto a board, where each part has a mesh of its own.

Usage: python parts.py board.msh chip.msh
"""

import sys

import thermo_fem as tf


def main(board: str, chip: str) -> tf.Result:
    """Solve the steady state and print the temperature of the chip."""
    # ANCHOR: tie
    model = tf.Model(
        tf.read_mesh(board, chip),
        regions={"board": tf.Material(conductivity=20.0), "chip": tf.Material(conductivity=150.0)},
        ties={"glue": tf.Tie("chip_bottom", "board_top")},
        conductance={"glue": 5000.0},  # W/(m² K)
        unused=["board_x", "board_y", "chip_x", "chip_y", "chip_top"],
    )
    result = model.solve(tf.LoadCase(temperature={"board_bottom": "20 °C"}, source={"chip": 5e6}))
    print(f"covered: {result.ties['glue'].covered_area:.2e} m², heat: {abs(result.heat.ties['glue']):.2f} W")
    print(f"chip: {tf.to_celsius(result.surface('chip_top').mean_temperature()):.2f} °C")
    # ANCHOR_END: tie
    return result


if __name__ == "__main__":
    main(*sys.argv[1:])

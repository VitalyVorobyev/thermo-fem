#!/usr/bin/env python3
"""Read VTU files written by thermo-fem with meshio and compare them with independent values.

Usage: pixi run python check_vtu.py DIRECTORY   (files from `cargo run -p validation --example write_vtu`)
"""
import pathlib
import sys

import meshio
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
# Edges of the mid-edge nodes 4 to 9 of VTK_QUADRATIC_TETRA.
EDGES = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]
# Volume of the ball with 512 elements, computed by a separate script from the surface and volume integrals.
BALL_VOLUME = 4.184405572078


def quadratic_volume(x):
    """Volume of Tet10 elements (element, node, xyz) by a tensor-product Gauss rule on the collapsed cube."""
    points, weights = np.polynomial.legendre.leggauss(5)
    points, weights = (points + 1) / 2, weights / 2
    grad_l = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    total = 0.0
    for a, wa in zip(points, weights):
        for b, wb in zip(points, weights):
            for c, wc in zip(points, weights):
                xi = np.array([a, b * (1 - a), c * (1 - a) * (1 - b)])
                lam = np.array([1 - xi.sum(), *xi])
                grad = [(4 * lam[i] - 1) * grad_l[i] for i in range(4)]
                grad += [4 * (lam[i] * grad_l[j] + lam[j] * grad_l[i]) for i, j in EDGES]
                jacobian = np.einsum("eni,nd->eid", x, np.array(grad))
                total += wa * wb * wc * (1 - a) ** 2 * (1 - b) * np.linalg.det(jacobian).sum()
    return total


def check(condition, message):
    if not condition:
        sys.exit(f"FAILED: {message}")


def read(directory, name, cell):
    """Read a file and check what holds for all of them."""
    grid = meshio.read(directory / f"{name}.vtu")
    check([b.type for b in grid.cells] == [cell], f"{name}: cell type")
    x, y, z = grid.points.T
    check(np.array_equal(grid.point_data["T"], 300 + x + 2 * y + 3 * z), f"{name}: scalar field")
    vector = grid.point_data['u < "1" & more']
    check(np.array_equal(vector, np.stack([x * y, y * z, x - z], axis=1)), f"{name}: vector field")
    check(np.array_equal(grid.cell_data["third"][0], grid.cell_data["element"][0] / 3), f"{name}: element field")
    check(not grid.cell_data["region"][0].any(), f"{name}: region")
    return grid


def main():
    directory = pathlib.Path(sys.argv[1])

    # meshio reads the same .msh with its own code, including the change of node order.
    ours, theirs = read(directory, "gmsh", "tetra10"), meshio.read(HERE / "reference/free_gradient_block/mesh.msh")
    check(np.array_equal(ours.points, theirs.points), "gmsh: coordinates")
    check(np.array_equal(ours.cells_dict["tetra10"], theirs.cells_dict["tetra10"]), "gmsh: connectivity")
    volume = quadratic_volume(ours.points[ours.cells_dict["tetra10"]])
    check(abs(volume / 4e-5 - 1) < 1e-12, f"gmsh: volume {volume}")

    ball = read(directory, "ball", "tetra10")
    volume = quadratic_volume(ball.points[ball.cells_dict["tetra10"]])
    check(abs(volume / BALL_VOLUME - 1) < 1e-12, f"ball: volume {volume}")

    linear = read(directory, "linear", "tetra")
    x = linear.points[linear.cells_dict["tetra"]]
    volume = np.linalg.det(x[:, 1:] - x[:, :1]).sum() / 6
    check(abs(volume / 6e-5 - 1) < 1e-12, f"linear: volume {volume}")

    # Nodes between the two regions occur twice, because stress jumps there. VTK stores xx, yy, zz, xy, yz, xz.
    grid = meshio.read(directory / "stress.vtu")
    cells, region = grid.cells_dict["tetra10"], grid.cell_data["region"][0]
    check(len(cells) == 96 and np.array_equal(np.unique(region), [0, 1]), "stress: elements")
    # 9 x 5 x 5 nodes, and 5 x 5 again.
    check(len(grid.points) == 250 and len(np.unique(grid.points, axis=0)) == 225, "stress: nodes")
    _, first, count = np.unique(grid.point_data["node"], return_index=True, return_counts=True)
    check(np.array_equal(np.sort(first), np.arange(225)), "stress: copies follow the nodes")
    check(count.sum() == 250 and np.allclose(grid.points[first[count == 2]][:, 0], 0.05), "stress: copied nodes")
    factor = np.full(len(grid.points), np.nan)
    for r in (0, 1):
        nodes = np.unique(cells[region == r])
        check(np.isnan(factor[nodes]).all(), "stress: regions share no node")
        factor[nodes] = 1 + r
    x, y, z = grid.points.T
    check(np.array_equal(grid.point_data["T"], 300 + x + 2 * y + 3 * z), "stress: scalar field")
    expected = np.stack([x, y, z, 3 + z, 1 + y, 2 + x], axis=1) * factor[:, None]
    check(np.array_equal(grid.point_data["stress"], expected), "stress: values")
    xx, yy, zz, xy, yz, xz = expected.T
    mises = np.sqrt(((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) / 2 + 3 * (xy**2 + yz**2 + xz**2))
    check(np.allclose(grid.point_data["von_mises"], mises, rtol=1e-14, atol=0), "stress: von Mises")
    order = np.array([0, 1, 2, 5, 3, 4])  # Of xx, yy, zz, yz, xz, xy in the file.
    of_first = 10 * first[np.searchsorted(np.unique(grid.point_data["node"]), grid.point_data["node"])]
    check(np.array_equal(grid.point_data["node_tensor"], of_first[:, None] + order), "stress: tensor on nodes")
    expected = 10 * np.arange(96)[:, None] + order
    check(np.array_equal(grid.cell_data["element_tensor"][0], expected), "stress: tensor on elements")
    volume = quadratic_volume(grid.points[cells])
    check(abs(volume / 6e-5 - 1) < 1e-12, f"stress: volume {volume}")
    print("vtu: ok, read back by meshio with exact coordinates, connectivity, fields and volumes")


if __name__ == "__main__":
    main()

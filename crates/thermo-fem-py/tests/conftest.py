"""A block that several tests use."""

from __future__ import annotations

from itertools import permutations, product

import numpy as np
import pytest

import thermo_fem as tf

SIZE = (2.0, 1.0, 1.0)


def block(cells: tuple[int, int, int], size: tuple[float, float, float] = SIZE) -> tf.Mesh:
    """Divide each cell of a block into six linear tetrahedra along its diagonal."""
    counts = [n + 1 for n in cells]
    points = np.array(list(product(*(np.linspace(0, s, n) for s, n in zip(size, counts, strict=True)))))

    def index(corner: tuple[int, ...]) -> int:
        return int(np.ravel_multi_index(corner, counts))

    tetrahedra: list[list[int]] = []
    for cell in product(*(range(n) for n in cells)):
        for axes in permutations(range(3)):
            corner = list(cell)
            nodes = [index(tuple(corner))]
            for axis in axes:
                corner[axis] += 1
                nodes.append(index(tuple(corner)))
            a, b, c, d = points[nodes]
            if np.dot(np.cross(b - a, c - a), d - a) < 0:
                nodes[1], nodes[2] = nodes[2], nodes[1]
            tetrahedra.append(nodes)
    elements = np.array(tetrahedra)
    faces = np.concatenate([elements[:, f] for f in ([0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2])])

    def side(axis: int, value: float) -> np.ndarray[tuple[int, int], np.dtype[np.int64]]:
        return faces[np.all(np.isclose(points[faces][:, :, axis], value), axis=1)]

    surfaces = {"left": side(0, 0.0), "right": side(0, size[0])}
    return tf.Mesh(points, elements, surfaces=surfaces)


@pytest.fixture
def bar() -> tf.Mesh:
    return block((4, 2, 2))

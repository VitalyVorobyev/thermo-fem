"""Forces of inertia of a body without supports, for CalculiX, which cannot calculate them.

The loads give the mass m the acceleration a of its centre c and the angular acceleration α, from rest:

    m a = F ,    J α = M ,    f = -ρ (a + α × (x - c))

with the resultant F and the moment M of the loads about c, and the moments of inertia J about c. All integrals use the
shape functions of quadratic tetrahedra, so the nodal forces of inertia balance nodal loads exactly.
"""
import numpy as np

# Corners joined by the mid-edge nodes, in the order of CalculiX.
EDGES = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]


def rule():
    """Return the shape functions, their derivatives and the weights at the points of a rule of degree 5.

    Gauss points (u, v, w) of the unit cube are mapped to (u, v (1 - u), w (1 - u) (1 - v)), with the determinant
    (1 - u)^2 (1 - v). With four points per direction, a polynomial of degree 5 stays exact.
    """
    points, weights = np.polynomial.legendre.leggauss(4)
    points, weights = (points + 1) / 2, weights / 2
    u, v, w = (a.ravel() for a in np.meshgrid(points, points, points, indexing="ij"))
    weight = np.einsum("i,j,k->ijk", weights, weights, weights).ravel() * (1 - u) ** 2 * (1 - v)
    xi = np.stack([u, v * (1 - u), w * (1 - u) * (1 - v)], axis=1)
    b = np.column_stack([1 - xi.sum(axis=1), xi])
    db = np.vstack([-np.ones(3), np.eye(3)])
    shape = np.column_stack([b * (2 * b - 1)] + [4 * b[:, i] * b[:, j] for i, j in EDGES])
    corners = [(4 * b[:, i] - 1)[:, None] * db[i] for i in range(4)]
    middles = [4 * (b[:, [i]] * db[j] + b[:, [j]] * db[i]) for i, j in EDGES]
    return shape, np.stack(corners + middles, axis=1), weight


class Body:
    """Mass distribution of a mesh. `regions` has the connectivity of the elements and the density of every region."""

    def __init__(self, xyz, regions):
        self.tags = sorted(xyz)
        index = {tag: i for i, tag in enumerate(self.tags)}
        self.x = np.array([xyz[tag] for tag in self.tags])
        self.elements = np.array([[index[n] for n in e] for elements, _ in regions for e in elements])
        density = np.concatenate([np.full(len(elements), density) for elements, density in regions])
        self.shape, derivatives, weight = rule()
        nodes = self.x[self.elements]
        determinant = np.linalg.det(np.einsum("qnd,enc->eqcd", derivatives, nodes))
        if determinant.min() <= 0:
            raise ValueError("an element is inverted")
        self.dm = density[:, None] * weight * determinant  # mass at every point
        self.at = np.einsum("qn,end->eqd", self.shape, nodes)
        self.mass = self.dm.sum()
        self.centre = np.einsum("eq,eqd->d", self.dm, self.at) / self.mass
        d = self.at - self.centre
        self.inertia = (self.dm * (d * d).sum(axis=2)).sum() * np.eye(3) - np.einsum("eq,eqi,eqj->ij", self.dm, d, d)

    def acceleration(self, loads):
        """Return a and α under nodal forces, an array like the coordinates."""
        moment = np.cross(self.x - self.centre, loads).sum(axis=0)
        return loads.sum(axis=0) / self.mass, np.linalg.solve(self.inertia, moment)

    def forces(self, linear, angular):
        """Return the nodal forces of inertia."""
        field = linear + np.cross(angular, self.at - self.centre)
        nodal = -np.einsum("eq,qn,eqd->end", self.dm, self.shape, field)
        out = np.zeros_like(self.x)
        np.add.at(out, self.elements, nodal)
        return out

    def without_mean_motion(self, values):
        """Subtract the mean displacement ∫ ρ u dV / m and the mean rotation J⁻¹ ∫ ρ (x - c) × u dV."""
        u = np.einsum("qn,end->eqd", self.shape, values[self.elements])
        shift = np.einsum("eq,eqd->d", self.dm, u) / self.mass
        moment = np.einsum("eq,eqd->d", self.dm, np.cross(self.at - self.centre, u))
        return values - shift - np.cross(np.linalg.solve(self.inertia, moment), self.x - self.centre)


def balance(body, loads):
    """Return the nodal forces of inertia for {(node, direction from 1): force}, and a and α."""
    index = {tag: i for i, tag in enumerate(body.tags)}
    given = np.zeros_like(body.x)
    for (node, direction), force in loads.items():
        given[index[node], direction - 1] += force
    linear, angular = body.acceleration(given)
    forces = body.forces(linear, angular)
    rest = given + forces
    scale = np.abs(given).sum()
    moment = np.cross(body.x - body.centre, rest).sum(axis=0)
    if max(np.abs(rest.sum(axis=0)).max(), np.abs(moment).max() / np.ptp(body.x)) > 1e-12 * scale:
        raise ValueError("the forces of inertia do not balance the loads")
    return dict(zip(body.tags, forces.tolist(), strict=True)), linear, angular

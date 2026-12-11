"""Moving circular obstacles and the half-space (CFS) approximation (textbook Ch. 5)."""
import numpy as np
from .dynamics import DT


class Obstacle:
    """Disc that moves at constant velocity and bounces off the arena walls."""

    def __init__(self, center, radius, velocity=(0.0, 0.0), arena=3.0):
        self.c = np.array(center, float)
        self.r = float(radius)
        self.v = np.array(velocity, float)
        self.arena = arena

    def step(self, dt=DT):
        self.c = self.c + dt * self.v
        for d in range(2):
            if abs(self.c[d]) > self.arena - self.r:
                self.v[d] *= -1

    def predict(self, N, dt=DT):
        """Constant-velocity forecast of the centre for steps 1..N (no bounces)."""
        return self.c + dt * np.outer(np.arange(1, N + 1), self.v)

    def clearance(self, p):
        return np.linalg.norm(np.asarray(p) - self.c) - self.r


def halfspaces(p_nom, centers):
    """Unit normals a = (p_nom - o)/||p_nom - o|| (one per horizon step).

    Constraint used in the MPC:  a^T (p - o) >= r + Delta.
    By Cauchy-Schwarz any p satisfying it has ||p - o|| >= r + Delta.
    """
    d = p_nom - centers
    nrm = np.linalg.norm(d, axis=1, keepdims=True)
    return d / np.maximum(nrm, 1e-6)


def min_clearance(p, obstacles):
    return min(o.clearance(p) for o in obstacles)

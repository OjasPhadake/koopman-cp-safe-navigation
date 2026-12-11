"""Reference generators (textbook Ch. 7).

The paper only says the RG uses a single-integrator model and accounts for the
tightened constraints; it does not give the algorithm. This is the sampling-based
variant from the textbook: sample waypoints within the MPC's reach, drop those
whose straight-line path (with obstacles moving at constant velocity) comes within
r + Delta + buffer of an obstacle, and keep the one closest to the goal.
"""
import numpy as np
from .dynamics import DT, V_MAX


class SamplingRG:
    def __init__(self, N=10, n_samples=72, buffer=0.0, turn_weight=0.05):
        self.reach = V_MAX * N * DT
        self.N = N
        self.angles = np.linspace(-np.pi, np.pi, n_samples, endpoint=False)
        self.buffer = buffer
        self.turn_weight = turn_weight
        self.prev_dir = None

    def _path_clear(self, p0, p1, obstacles, margin):
        for frac in np.linspace(0.1, 1.0, 10):
            q = p0 + frac * (p1 - p0)
            t = frac * self.N * DT                    # time to reach q at full speed
            for o in obstacles:
                if np.linalg.norm(q - (o.c + t * o.v)) < o.r + margin + self.buffer:
                    return False
        return True

    def __call__(self, x, goal, obstacles, margin):
        p, goal = np.asarray(x[:2]), np.asarray(goal, float)
        dist = np.linalg.norm(goal - p)
        cands = [goal] if dist <= self.reach else []
        r = min(self.reach, dist)
        cands += [p + r * np.array([np.cos(a), np.sin(a)]) for a in self.angles]
        best, best_cost = p.copy(), np.inf               # fallback: hold position
        for c in cands:
            if not self._path_clear(p, c, obstacles, margin):
                continue
            d = c - p
            cost = np.linalg.norm(goal - c)
            if self.prev_dir is not None and np.linalg.norm(d) > 1e-6:
                cost += self.turn_weight * (1 - d @ self.prev_dir / np.linalg.norm(d))
            if cost < best_cost:
                best, best_cost = c, cost
        d = best - p
        if np.linalg.norm(d) > 1e-6:
            self.prev_dir = d / np.linalg.norm(d)
        return best

    def reset(self):
        self.prev_dir = None


class GoalRG:
    """Baseline with no reference generator: the MPC tracks the goal directly."""

    def __call__(self, x, goal, obstacles, margin):
        return np.asarray(goal, float)

    def reset(self):
        pass

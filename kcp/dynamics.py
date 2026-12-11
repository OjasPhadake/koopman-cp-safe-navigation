"""Unicycle dynamics (paper eq. 10) and data collection.

State x = (px, py, theta), input u = (v, omega), dt = 0.1 s.
"""
import numpy as np

DT = 0.1
V_MAX = 1.0      # m/s
W_MAX = 2.0      # rad/s


def wrap(a):
    """Wrap an angle to (-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def step(x, u, dt=DT):
    """One step of the true (unknown to the controller) dynamics."""
    px, py, th = x
    v, w = u
    return np.array([px + dt * v * np.cos(th),
                     py + dt * v * np.sin(th),
                     th + dt * w])


def random_inputs(rng, T):
    """Smoothly varying random inputs (persistently exciting, but robot-like)."""
    u = np.zeros((T, 2))
    cur = np.array([rng.uniform(-V_MAX, V_MAX), rng.uniform(-W_MAX, W_MAX)])
    for t in range(T):
        if rng.random() < 0.2:          # resample with prob 0.2 each step
            cur = np.array([rng.uniform(-V_MAX, V_MAX), rng.uniform(-W_MAX, W_MAX)])
        u[t] = cur
    return u


def collect_dataset(n_traj=200, T=50, seed=0, box=2.5):
    """Return transitions (X, U, Xp), each row one sample.

    Trajectories start uniformly in [-box, box]^2 with uniform heading.
    """
    rng = np.random.default_rng(seed)
    X, U, Xp = [], [], []
    for _ in range(n_traj):
        x = np.array([rng.uniform(-box, box), rng.uniform(-box, box),
                      rng.uniform(-np.pi, np.pi)])
        us = random_inputs(rng, T)
        for u in us:
            xn = step(x, u)
            X.append(x); U.append(u); Xp.append(xn)
            x = xn
    return np.array(X), np.array(U), np.array(Xp)

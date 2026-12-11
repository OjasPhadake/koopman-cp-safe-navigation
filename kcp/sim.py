"""Closed-loop simulation and conformal calibration (paper Alg. 1)."""
import copy
import numpy as np
from .dynamics import step, DT
from .obstacles import Obstacle, min_clearance


class Plant:
    """The 'real' robot: true unicycle plus actuator noise (unknown to the model)."""

    def __init__(self, sigma_v=0.3, sigma_w=0.5, seed=0):
        self.sv, self.sw = sigma_v, sigma_w
        self.rng = np.random.default_rng(seed)

    def __call__(self, x, u):
        noise = np.array([self.rng.normal(0, self.sv), self.rng.normal(0, self.sw)])
        return step(x, u + noise)


def run_episode(mpc, rg, plant, x0, targets, obstacles, margins, delta=0.1,
                max_steps=400, record_plans=False):
    """Run Alg. 1 online phase. Returns a dict of logs."""
    obstacles = copy.deepcopy(obstacles)
    mpc.reset(); rg.reset()
    x = np.array(x0, float)
    j = 0
    log = dict(x=[x.copy()], u=[], clear=[min_clearance(x[:2], obstacles)] if obstacles else [],
               obs=[[o.c.copy() for o in obstacles]], ref=[], slack=[], fail=0,
               solve_time=[], plans=[], reached=[])
    for k in range(max_steps):
        if np.linalg.norm(x[:2] - targets[j]) <= delta:
            log["reached"].append(k)
            j += 1
            if j == len(targets):
                break
        p_ref = rg(x, targets[j], obstacles, margins[0])
        u, info = mpc.solve(x, p_ref, obstacles, margins)
        log["fail"] += not info["ok"]
        log["slack"].append(info["slack"])
        log["solve_time"].append(info.get("solve_time", np.nan))
        if record_plans:
            log["plans"].append(info["plan"])
        x = plant(x, u)
        for o in obstacles:
            o.step()
        log["x"].append(x.copy()); log["u"].append(u); log["ref"].append(p_ref)
        log["obs"].append([o.c.copy() for o in obstacles])
        if obstacles:
            log["clear"].append(min_clearance(x[:2], obstacles))
    log["done"] = j == len(targets)
    log["steps"] = len(log["u"])
    for key in ("x", "u", "clear", "ref", "slack", "solve_time"):
        log[key] = np.array(log[key])
    return log


def random_obstacles(rng, n=3, speed=0.3, radius=(0.25, 0.4), avoid=()):
    obs = []
    while len(obs) < n:
        c = rng.uniform(-2.2, 2.2, 2)
        if any(np.linalg.norm(c - a) < 0.9 for a in avoid):
            continue
        ang = rng.uniform(-np.pi, np.pi)
        obs.append(Obstacle(c, rng.uniform(*radius), speed * np.array([np.cos(ang), np.sin(ang)])))
    return obs


def calibration_scores(mpc, rg, plant, n_episodes=300, T=60, N=10, seed=1,
                       n_obs=3):
    """Deployment-like calibration (Alg. 1 line 3).

    Each episode: random start, goal and moving obstacles, the same MPC + RG
    loop as online (margins 0). From every episode we take ONE random time t and
    record the i-step position errors of the model, i = 1..N, using the inputs
    that were actually applied. One sample per episode keeps scores exchangeable.
    Returns an (n_episodes, N) array; column 0 holds the paper's one-step scores.
    """
    rng = np.random.default_rng(seed)
    zero = np.zeros(N)
    S = []
    while len(S) < n_episodes:
        x0 = np.array([*rng.uniform(-2, 2, 2), rng.uniform(-np.pi, np.pi)])
        goal = rng.uniform(-2, 2, 2)
        obs = random_obstacles(rng, n_obs, avoid=(x0[:2], goal))
        log = run_episode(mpc, rg, plant, x0, [goal], obs, zero, max_steps=T)
        if log["steps"] < N + 1:
            continue
        t = rng.integers(0, log["steps"] - N + 1)
        pred = mpc.m.predict(log["x"][t], log["u"][t:t + N])[:, :2]
        true = log["x"][t + 1:t + N + 1, :2]
        S.append(np.linalg.norm(pred - true, axis=1))
    return np.array(S)

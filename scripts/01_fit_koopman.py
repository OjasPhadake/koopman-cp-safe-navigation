"""Step 1: fit linear and bilinear EDMD models and measure prediction error.

Run from the project root:  python scripts/01_fit_koopman.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from kcp.dynamics import collect_dataset, step, random_inputs
from kcp.koopman import KoopmanModel

X, U, Xp = collect_dataset(n_traj=200, T=50, seed=0)
print(f"training transitions: {len(X)}")

rng = np.random.default_rng(123)
tests = []
for _ in range(300):
    x0 = np.array([rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-np.pi, np.pi)])
    us = random_inputs(rng, 10)
    xs = [x0]
    for u in us:
        xs.append(step(xs[-1], u))
    tests.append((x0, us, np.array(xs[1:])))

for kind in ("linear", "bilinear"):
    m = KoopmanModel(kind).fit(X, U, Xp)
    errs = np.array([np.linalg.norm((m.predict(x0, us) - xs)[:, :2], axis=1)
                     for x0, us, xs in tests])          # position error, 300 x 10
    print(f"\n{kind:8s} model, lifted dim p = {m.g.dim}")
    for i in (0, 4, 9):
        print(f"  {i+1:2d}-step position error: median {np.median(errs[:, i]):.4f} m, "
              f"98th pct {np.quantile(errs[:, i], 0.98):.4f} m")

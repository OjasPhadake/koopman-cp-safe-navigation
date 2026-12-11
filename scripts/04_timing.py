"""Paper Sec. IV timing: linear (half-space) vs nonlinear (distance) obstacle constraints.

Both controllers use IPOPT on the same problem; only the obstacle constraints differ.
The scenario is the Fig. 2 run (sequential targets, 4 moving obstacles, 98% margin).
"""
import sys, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from kcp.dynamics import collect_dataset, DT
from kcp.koopman import KoopmanModel
from kcp.nlmpc import CasadiMPC
from kcp.mpc import KoopmanMPC
from kcp.reference import SamplingRG
from kcp.obstacles import Obstacle
from kcp.sim import Plant, run_episode

X, U, Xp = collect_dataset()
m = KoopmanModel("bilinear").fit(X, U, Xp)
targets = [np.array(t) for t in [(-1.0, 0.8), (0.8, -1.2), (1.6, 1.4), (2.0, 0.0)]]
scene = [Obstacle((-1.6, -0.6), 0.35, (0.25, 0.10)), Obstacle((0.0, -0.2), 0.40, (0.00, 0.30)),
         Obstacle((1.0, 0.6), 0.35, (-0.25, 0.0)), Obstacle((1.9, -1.0), 0.30, (0.0, 0.25))]
margins = np.full(10, 0.0738)
out = {}
ctrls = [("IPOPT, half-space (linear) constraints", CasadiMPC(m, 4, constraint="halfspace")),
         ("IPOPT, distance (nonlinear) constraints", CasadiMPC(m, 4, constraint="distance")),
         ("OSQP QP, half-space constraints", KoopmanMPC(m, 4))]
for name, ctrl in ctrls:
    ts = []
    for seed in range(5):                              # 5 noise realisations
        lg = run_episode(ctrl, SamplingRG(10), Plant(seed=seed), (-2, -2, 0), targets, scene,
                         margins, max_steps=300)
        ts.append(lg["solve_time"][1:])                # drop first (cold) solve
        print(f"  {name}, seed {seed}: done={lg['done']} steps={lg['steps']} fails={lg['fail']} "
              f"collisions={(lg['clear'] < 0).sum()}")
    ts = np.concatenate(ts) * 1e3
    out[name] = dict(mean_ms=float(np.nanmean(ts)), median_ms=float(np.nanmedian(ts)),
                     p95_ms=float(np.nanpercentile(ts, 95)))
    print(f"{name}: mean {out[name]['mean_ms']:.1f} ms, median {out[name]['median_ms']:.1f} ms, "
          f"p95 {out[name]['p95_ms']:.1f} ms")
lin, nl = (out[n]["mean_ms"] for n, _ in ctrls[:2])
out["speedup_linear_vs_nonlinear_pct"] = 100 * (nl - lin) / nl
print(f"linear constraints are {out['speedup_linear_vs_nonlinear_pct']:.0f}% faster (paper: 26%)")
(ROOT / "results/timing.json").write_text(json.dumps(out, indent=2))

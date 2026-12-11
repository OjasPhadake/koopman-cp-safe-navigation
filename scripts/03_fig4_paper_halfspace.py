"""Fig. 4 with the paper's half-space construction (from the agent's current position)."""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from kcp.dynamics import collect_dataset, DT
from kcp.koopman import KoopmanModel
from kcp.mpc import KoopmanMPC
from kcp.reference import SamplingRG, GoalRG
from kcp.obstacles import Obstacle
from kcp.sim import Plant, run_episode

X, U, Xp = collect_dataset()
m = KoopmanModel("bilinear").fit(X, U, Xp)
margins = np.full(10, 0.0738)                     # 98% one-step Q from 02_experiments
obs = [Obstacle((-0.25, 0.04), 0.3)]
tg = [np.array([0.5, 0.0])]
res = {}
for mode in ("current", "plan"):
    for name, rg in (("with RG", SamplingRG(10)), ("soft only", GoalRG())):
        lg = run_episode(KoopmanMPC(m, 1, hs_mode=mode), rg, Plant(seed=5), (-1, 0, 0),
                         tg, obs, margins, max_steps=300)
        res[(mode, name)] = lg
        print(f"half-spaces from {mode:7s} | {name:9s}: done={lg['done']} t={lg['steps']*DT:.1f}s "
              f"slack steps={(lg['slack']>1e-4).sum()} min clear={lg['clear'].min()*100:.1f}cm "
              f"collisions={(lg['clear']<0).sum()}")

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].add_patch(Circle(obs[0].c, obs[0].r, color="tab:blue", alpha=0.4))
for name in ("with RG", "soft only"):
    lg = res[("current", name)]
    axs[0].plot(lg["x"][:, 0], lg["x"][:, 1], lw=2, label=f"{name} ({lg['steps']*DT:.1f} s)")
    axs[1].plot(np.arange(len(lg["clear"])) * DT, lg["clear"], lw=2, label=name)
axs[0].set_aspect("equal"); axs[0].legend(); axs[0].set_title("Paper-style half-spaces (cf. Fig. 4a)")
axs[1].set_xlabel("time [s]"); axs[1].set_ylabel("distance to obstacle [m]"); axs[1].legend()
axs[1].set_title("Clearance (cf. Fig. 4b)")
fig.savefig(ROOT / "results/fig4_paper_halfspace.png", dpi=150, bbox_inches="tight")

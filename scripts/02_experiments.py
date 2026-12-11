"""Reproduce paper Figs. 2-4, plus a Monte Carlo safety study and a coverage audit.

Run from the project root:  python scripts/02_experiments.py
Outputs go to results/.
"""
import sys, pathlib, time, json
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from kcp.dynamics import collect_dataset, DT
from kcp.koopman import KoopmanModel
from kcp.conformal import conformal_quantile, one_step_margins, horizon_margins
from kcp.mpc import KoopmanMPC
from kcp.reference import SamplingRG, GoalRG
from kcp.obstacles import Obstacle
from kcp.sim import Plant, run_episode, calibration_scores, random_obstacles

OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
N = 10
LEVELS = [0.98, 0.5, 0.1, 0.0]          # confidence 1 - alpha, as in paper Fig. 3
summary = {}

# ------------------------------------------------------------------ offline
X, U, Xp = collect_dataset(n_traj=200, T=50, seed=0)
model = KoopmanModel("bilinear").fit(X, U, Xp)

def make_mpc(n_obs, m=model):
    return KoopmanMPC(m, n_obs=n_obs, N=N)

t0 = time.time()
S_cal = calibration_scores(make_mpc(3), SamplingRG(N), Plant(seed=11), n_episodes=400, N=N)
print(f"calibration: {len(S_cal)} episodes in {time.time()-t0:.0f}s")
Q = {c: conformal_quantile(S_cal[:, 0], 1 - c) for c in LEVELS}
for c in LEVELS:
    print(f"  confidence {c:4.2f}: Q = {Q[c]*100:.2f} cm")
summary["Q_one_step_cm"] = {str(c): Q[c] * 100 for c in LEVELS}

# ---------------------------------------------------- Fig. 2: sequential targets
targets = [np.array(t) for t in [(-1.0, 0.8), (0.8, -1.2), (1.6, 1.4), (2.0, 0.0)]]
scene = [Obstacle((-1.6, -0.6), 0.35, (0.25, 0.10)),
         Obstacle((0.0, -0.2), 0.40, (0.00, 0.30)),
         Obstacle((1.0, 0.6), 0.35, (-0.25, 0.0)),
         Obstacle((1.9, -1.0), 0.30, (0.0, 0.25))]
x0 = (-2.0, -2.0, 0.0)

def run_level(conf, rg=None, seed=5, obstacles=scene, start=x0, tg=targets):
    margins = one_step_margins(S_cal[:, 0], 1 - conf, N)
    return run_episode(make_mpc(len(obstacles)), rg or SamplingRG(N), Plant(seed=seed),
                       start, tg, obstacles, margins, record_plans=False)

runs = {c: run_level(c) for c in LEVELS}
log = runs[0.98]
fig, ax = plt.subplots(figsize=(6, 6))
obs_hist = np.array(log["obs"])                       # T x n_obs x 2
for j, o in enumerate(scene):
    for t in range(0, len(obs_hist), 6):
        ax.add_patch(Circle(obs_hist[t, j], o.r, color="tab:blue",
                            alpha=0.04 + 0.5 * t / len(obs_hist), lw=0))
ax.plot(log["x"][:, 0], log["x"][:, 1], color="tab:orange", lw=2, label="agent (98%)")
ax.scatter(*np.array(targets).T, c="green", s=60, zorder=5, label="targets")
ax.scatter(*x0[:2], c="k", marker="s", zorder=5, label="start")
ax.set_aspect("equal"); ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.legend(loc="upper left")
ax.set_title("Navigation among moving obstacles (cf. paper Fig. 2)")
fig.savefig(OUT / "fig2_navigation.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------- Fig. 3: confidence levels
fig, ax = plt.subplots(figsize=(8, 3.8))
summary["fig3"] = {}
for c in LEVELS:
    lg = runs[c]
    tt = np.arange(len(lg["clear"])) * DT
    ax.plot(tt, lg["clear"], label=f"{int(c*100)}%  (Q={Q[c]*100:.1f} cm)")
    summary["fig3"][str(c)] = dict(min_clear_cm=float(lg["clear"].min() * 100),
                                   collision_steps=int((lg["clear"] < 0).sum()),
                                   done=bool(lg["done"]), steps=int(lg["steps"]))
ax.axhspan(-0.1, 0, color="grey", alpha=0.3)
ax.set_ylim(-0.05, 0.4); ax.set_xlabel("time [s]"); ax.set_ylabel("min distance to obstacle [m]")
ax.legend(ncol=2, fontsize=8); ax.set_title("Clearance vs confidence level (cf. paper Fig. 3)")
fig.savefig(OUT / "fig3_confidence.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ------------------------------------------- Fig. 4: RG vs soft-constraint-only
one = [Obstacle((-0.25, 0.04), 0.3)]
tg4 = [np.array([0.5, 0.0])]
lg_rg = run_level(0.98, SamplingRG(N), obstacles=one, start=(-1, 0, 0), tg=tg4)
lg_bl = run_level(0.98, GoalRG(), obstacles=one, start=(-1, 0, 0), tg=tg4)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].add_patch(Circle(one[0].c, one[0].r, color="tab:blue", alpha=0.4))
for lg, name in ((lg_rg, "with RG"), (lg_bl, "soft constraints only")):
    axs[0].plot(lg["x"][:, 0], lg["x"][:, 1], lw=2, label=f"{name} ({lg['steps']*DT:.1f} s)")
    axs[1].plot(np.arange(len(lg["clear"])) * DT, lg["clear"], lw=2, label=name)
    act = lg["slack"] > 1e-4
    axs[1].fill_between(np.arange(1, len(act) + 1) * DT, 0, 1, where=act, alpha=0.15,
                        transform=axs[1].get_xaxis_transform())
axs[0].set_aspect("equal"); axs[0].legend(); axs[0].set_title("Trajectories (cf. paper Fig. 4a)")
axs[1].set_xlabel("time [s]"); axs[1].set_ylabel("distance to obstacle [m]"); axs[1].legend()
axs[1].set_title("Clearance; shading = slack active (cf. Fig. 4b)")
fig.savefig(OUT / "fig4_reference_generator.png", dpi=150, bbox_inches="tight"); plt.close(fig)
summary["fig4"] = {name: dict(time_s=lg["steps"] * DT, slack_steps=int((lg["slack"] > 1e-4).sum()),
                              done=bool(lg["done"]))
                   for lg, name in ((lg_rg, "RG"), (lg_bl, "soft_only"))}

QUICK = "--quick" in sys.argv
if QUICK:
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2)); sys.exit()

# ----------------------------------------------------- Monte Carlo safety study
rng = np.random.default_rng(2024)
episodes = []
while len(episodes) < 100:
    s = np.array([*rng.uniform(-2.2, 2.2, 2), rng.uniform(-np.pi, np.pi)])
    g = rng.uniform(-2.2, 2.2, 2)
    if np.linalg.norm(g - s[:2]) < 2.5:
        continue
    episodes.append((s, g, random_obstacles(rng, 4, avoid=(s[:2], g))))

mc = {}
H = {}                                    # per-step margins for horizon-wise CP
modes = [(f"one-step {int(c*100)}%", one_step_margins(S_cal[:, 0], 1 - c, N), SamplingRG) for c in LEVELS]
modes.append(("horizon 98%", horizon_margins(S_cal, 0.02), SamplingRG))
modes.append(("no-RG one-step 98%", one_step_margins(S_cal[:, 0], 0.02, N), GoalRG))
for name, margins, RG in modes:
    coll_ep = coll_steps = steps = done = fails = 0
    times = []
    for e, (s, g, obs) in enumerate(episodes):
        lg = run_episode(make_mpc(4), RG(N) if RG is SamplingRG else RG(), Plant(seed=1000 + e), s, [g], obs,
                         margins, max_steps=300)
        coll_ep += (lg["clear"] < 0).any(); coll_steps += (lg["clear"] < 0).sum()
        steps += len(lg["clear"]); done += lg["done"]; fails += lg["fail"]
        times.append(lg["steps"] * DT)
    mc[name] = dict(collision_episodes_pct=100 * coll_ep / len(episodes),
                    collision_steps_pct=100 * coll_steps / steps,
                    success_pct=100 * done / len(episodes), solver_failures=int(fails),
                    mean_time_s=float(np.mean(times)),
                    margin_step1_cm=float(margins[0] * 100), margin_step10_cm=float(margins[-1] * 100))
    print(f"{name:16s}", {k: round(v, 2) for k, v in mc[name].items()})
summary["monte_carlo"] = mc

# ------------------------------------------------ coverage audit (fresh data)
S_test = calibration_scores(make_mpc(3), SamplingRG(N), Plant(seed=99), n_episodes=400, N=N, seed=77)
Q98 = conformal_quantile(S_cal[:, 0], 0.02)
Hm = horizon_margins(S_cal, 0.02)
cov = dict(one_step_bound_at_step1=float(np.mean(S_test[:, 0] <= Q98)),
           one_step_bound_at_step10=float(np.mean(S_test[:, -1] <= Q98)),
           one_step_bound_all_steps_jointly=float(np.mean((S_test <= Q98).all(1))),
           horizon_bound_all_steps_jointly=float(np.mean((S_test <= Hm).all(1))))
summary["coverage_98"] = cov
print("coverage at nominal 98%:", {k: round(v, 3) for k, v in cov.items()})

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(range(1, N + 1), np.quantile(S_cal, 0.98, axis=0) * 100, "o-", label="98th pct of i-step error")
ax.plot(range(1, N + 1), np.full(N, Q98 * 100), "--", label="paper: one-step Q at every step")
ax.plot(range(1, N + 1), Hm * 100, "s-", label="horizon-wise CP margin")
ax.set_xlabel("prediction step i"); ax.set_ylabel("cm"); ax.legend(fontsize=8)
ax.set_title("Error growth over the MPC horizon")
fig.savefig(OUT / "coverage_horizon.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# --------------------------------------------- linear (paper-form) model check
lin = KoopmanModel("linear").fit(X, U, Xp)
lg_lin = run_episode(KoopmanMPC(lin, n_obs=1, N=N), SamplingRG(N), Plant(seed=5), (-1, 0, 0),
                     tg4, one, np.full(N, 0.02), max_steps=300)
summary["linear_model_fig4_task"] = dict(done=bool(lg_lin["done"]), steps=int(lg_lin["steps"]),
                                         final_dist=float(np.linalg.norm(lg_lin["x"][-1, :2] - tg4[0])))
summary["median_solve_ms"] = float(np.nanmedian(runs[0.98]["solve_time"]) * 1e3)
print("linear model on Fig. 4 task:", summary["linear_model_fig4_task"])
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print("saved to", OUT)

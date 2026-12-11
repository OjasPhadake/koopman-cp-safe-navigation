"""Deep Koopman (paper's model class): train, measure accuracy, then run it in the
same conformal MPC pipeline (calibration, Fig. 2/3 scenario, Monte Carlo at 98%).
"""
import sys, pathlib, json, time, pickle
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from kcp.dynamics import collect_dataset, step, random_inputs, DT
from kcp.koopman import KoopmanModel
from kcp.deepkoopman import DeepKoopman
from kcp.conformal import conformal_quantile, one_step_margins
from kcp.mpc import KoopmanMPC
from kcp.reference import SamplingRG
from kcp.obstacles import Obstacle
from kcp.sim import Plant, run_episode, calibration_scores, random_obstacles

OUT = ROOT / "results"
TRAJ = 50
X, U, Xp = collect_dataset(n_traj=400, T=TRAJ, seed=0)
t0 = time.time()
deep = DeepKoopman(p=11, T=10).fit(X, U, TRAJ, steps=8000)
print(f"trained in {time.time()-t0:.0f}s")
edmd_lin = KoopmanModel("linear").fit(X, U, Xp)
edmd_bil = KoopmanModel("bilinear").fit(X, U, Xp)

# ---- open-loop accuracy (same protocol as 01_fit_koopman.py)
rng = np.random.default_rng(123)
tests = []
for _ in range(300):
    x0 = np.array([rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-np.pi, np.pi)])
    us = random_inputs(rng, 10)
    xs = [x0]
    for u in us:
        xs.append(step(xs[-1], u))
    tests.append((x0, us, np.array(xs[1:])))
acc = {}
for name, m in (("EDMD linear (Az+Bu)", edmd_lin), ("deep Koopman (Az+Bu, NN enc/dec)", deep),
                ("EDMD bilinear", edmd_bil)):
    E = np.array([np.linalg.norm((m.predict(x0, us) - xs)[:, :2], axis=1) for x0, us, xs in tests])
    acc[name] = {f"{i+1}-step": dict(median_cm=float(np.median(E[:, i]) * 100),
                                     p98_cm=float(np.quantile(E[:, i], 0.98) * 100)) for i in (0, 4, 9)}
    print(name, {k: (round(v["median_cm"], 2), round(v["p98_cm"], 2)) for k, v in acc[name].items()})

# ---- closed loop with conformal tightening
N = 10
t0 = time.time()
S_cal = calibration_scores(KoopmanMPC(deep, 3, N=N), SamplingRG(N), Plant(seed=11),
                           n_episodes=200, N=N)
LEVELS = [0.98, 0.5, 0.1, 0.0]
Q = {c: conformal_quantile(S_cal[:, 0], 1 - c) for c in LEVELS}
print(f"calibration {time.time()-t0:.0f}s;", {c: round(Q[c] * 100, 2) for c in LEVELS}, "cm")

targets = [np.array(t) for t in [(-1.0, 0.8), (0.8, -1.2), (1.6, 1.4), (2.0, 0.0)]]
scene = [Obstacle((-1.6, -0.6), 0.35, (0.25, 0.10)), Obstacle((0.0, -0.2), 0.40, (0.00, 0.30)),
         Obstacle((1.0, 0.6), 0.35, (-0.25, 0.0)), Obstacle((1.9, -1.0), 0.30, (0.0, 0.25))]
fig, ax = plt.subplots(figsize=(8, 3.8))
fig3 = {}
for c in LEVELS:
    lg = run_episode(KoopmanMPC(deep, 4, N=N), SamplingRG(N), Plant(seed=5), (-2, -2, 0), targets,
                     scene, one_step_margins(S_cal[:, 0], 1 - c, N), max_steps=400)
    ax.plot(np.arange(len(lg["clear"])) * DT, lg["clear"], label=f"{int(c*100)}% (Q={Q[c]*100:.1f} cm)")
    fig3[str(c)] = dict(done=bool(lg["done"]), steps=int(lg["steps"]),
                        min_clear_cm=float(lg["clear"].min() * 100), collision_steps=int((lg["clear"] < 0).sum()))
    print(f"  Fig.3 scenario {c}: {fig3[str(c)]}")
ax.axhspan(-0.2, 0, color="grey", alpha=0.3); ax.set_ylim(-0.1, 0.4)
ax.set_xlabel("time [s]"); ax.set_ylabel("min distance to obstacle [m]"); ax.legend(ncol=2, fontsize=8)
ax.set_title("Deep Koopman: clearance vs confidence (cf. paper Fig. 3)")
fig.savefig(OUT / "fig3_deep_koopman.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---- Monte Carlo (same 100 episodes as 02_experiments.py) at 98% and 0%
rng = np.random.default_rng(2024)
episodes = []
while len(episodes) < 100:
    s = np.array([*rng.uniform(-2.2, 2.2, 2), rng.uniform(-np.pi, np.pi)])
    g = rng.uniform(-2.2, 2.2, 2)
    if np.linalg.norm(g - s[:2]) < 2.5:
        continue
    episodes.append((s, g, random_obstacles(rng, 4, avoid=(s[:2], g))))
mc = {}
for c in (0.98, 0.0):
    margins = one_step_margins(S_cal[:, 0], 1 - c, N)
    ce = cs = st = dn = fl = 0; times = []
    for e, (s, g, obs) in enumerate(episodes):
        lg = run_episode(KoopmanMPC(deep, 4, N=N), SamplingRG(N), Plant(seed=1000 + e), s, [g], obs,
                         margins, max_steps=300)
        ce += (lg["clear"] < 0).any(); cs += (lg["clear"] < 0).sum(); st += len(lg["clear"])
        dn += lg["done"]; fl += lg["fail"]; times.append(lg["steps"] * DT)
    mc[f"{int(c*100)}%"] = dict(collision_episodes_pct=int(ce), collision_steps_pct=100 * cs / st,
                                success_pct=int(dn), solver_failures=int(fl), mean_time_s=float(np.mean(times)),
                                margin_cm=float(margins[0] * 100))
    print(f"  MC deep {c}: {mc[f'{int(c*100)}%']}")

(OUT / "deep_koopman.json").write_text(json.dumps(dict(accuracy=acc, Q_cm={str(c): Q[c] * 100 for c in LEVELS},
                                                       fig3=fig3, monte_carlo=mc), indent=2))
with open(OUT / "deep_koopman_params.pkl", "wb") as f:
    pickle.dump(deep.params, f)
print("done")

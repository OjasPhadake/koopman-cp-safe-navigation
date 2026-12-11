import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from kcp.dynamics import collect_dataset
from kcp.koopman import KoopmanModel
from kcp.mpc import KoopmanMPC
from kcp.reference import SamplingRG
from kcp.obstacles import Obstacle
from kcp.sim import Plant, run_episode

X, U, Xp = collect_dataset()
m = KoopmanModel("bilinear").fit(X, U, Xp)
obs = [Obstacle((-0.25, 0.0), 0.3)]
mpc = KoopmanMPC(m, n_obs=1)
t = time.time()
log = run_episode(mpc, SamplingRG(), Plant(seed=0), (-1, 0, 0), [np.array([0.5, 0])],
                  obs, np.full(10, 0.05))
print(f"done={log['done']} steps={log['steps']} fails={log['fail']} "
      f"min clearance={log['clear'].min():.3f} wall={time.time()-t:.2f}s "
      f"median solve={np.median(log['solve_time'])*1e3:.1f} ms")

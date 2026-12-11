"""Same Koopman MPC in CasADi/IPOPT, for the paper's timing comparison (Sec. IV).

constraint='halfspace' : a^T(p_i - o) >= r + Delta - slack   (convex, as in the QP)
constraint='distance'  : ||p_i - o||^2 >= (r + Delta - slack)^2  (exact, nonconvex)
Both use identical dynamics, cost and slacks, and the same solver, so the timing
difference isolates the effect of the obstacle constraints.
"""
import time
import numpy as np
import casadi as ca
from .dynamics import V_MAX, W_MAX
from .obstacles import halfspaces


class CasadiMPC:
    def __init__(self, model, n_obs, N=10, constraint="halfspace", qp=10.0, q_term=50.0,
                 R=(0.1, 0.05), S=1e4, rho=1e3, eps_max=0.5):
        self.m, self.N, self.n_obs, self.constraint = model, N, n_obs, constraint
        p = model.g.dim
        Cpos = model.C[:2]
        o = ca.Opti()
        Z, U = o.variable(p, N + 1), o.variable(2, N)
        eps, eps_s = o.variable(N), o.variable()
        self.z0, self.pref = o.parameter(p), o.parameter(2)
        self.Ai = [o.parameter(p, p) for _ in range(N)]
        self.Bi = [o.parameter(p, 2) for _ in range(N)]
        self.ci = [o.parameter(p) for _ in range(N)]
        self.oc = [o.parameter(n_obs, 2) for _ in range(N)]     # predicted centres
        self.an = [o.parameter(n_obs, 2) for _ in range(N)]     # half-space normals
        self.rr = o.parameter(n_obs)                            # radii
        self.dm = o.parameter(N)                                # margins
        o.subject_to(Z[:, 0] == self.z0)
        o.subject_to(o.bounded(-V_MAX, U[0, :], V_MAX))
        o.subject_to(o.bounded(-W_MAX, U[1, :], W_MAX))
        o.subject_to(eps >= 0); o.subject_to(eps_s >= 0)
        o.subject_to(eps_s + eps <= eps_max)
        cost = 0
        for i in range(N):
            o.subject_to(Z[:, i + 1] == self.Ai[i] @ Z[:, i] + self.Bi[i] @ U[:, i] + self.ci[i])
            pn = Cpos @ Z[:, i + 1]
            for l in range(n_obs):
                rhs = self.rr[l] + self.dm[i] - eps_s - eps[i]
                d = pn - self.oc[i][l, :].T
                if constraint == "halfspace":
                    o.subject_to(self.an[i][l, :] @ d >= rhs)
                else:
                    o.subject_to(ca.sumsqr(d) >= rhs ** 2)
            w = q_term if i == N - 1 else qp
            cost += w * ca.sumsqr(pn - self.pref) + R[0] * U[0, i] ** 2 + R[1] * U[1, i] ** 2
        cost += S * (ca.sumsqr(eps) + eps_s ** 2) + rho * (ca.sum1(eps) + eps_s)
        o.minimize(cost)
        o.solver("ipopt", {"print_time": False},
                 {"print_level": 0, "sb": "yes", "max_iter": 500, "tol": 1e-6})
        self.o, self.Z, self.U, self.eps, self.eps_s = o, Z, U, eps, eps_s
        self.u_nom = None; self.sol = None

    def reset(self):
        self.u_nom = None; self.sol = None

    def solve(self, x, p_ref, obstacles, margins):
        m, o, N = self.m, self.o, self.N
        z0 = m.lift(x)
        if self.u_nom is None:
            self.u_nom = np.zeros((N, 2))
        z_nom = [z0]
        for i in range(N):
            zb, ub = z_nom[-1], self.u_nom[i]
            Mu = sum(ub[j] * m.Bs[j] for j in range(2))
            o.set_value(self.Ai[i], m.A + Mu)
            o.set_value(self.Bi[i], m.input_matrix(zb))
            o.set_value(self.ci[i], -Mu @ zb)
            z_nom.append(m.step_z(zb, ub))
        p_nom = (m.C[:2] @ np.array(z_nom[1:]).T).T
        preds = [ob.predict(N) for ob in obstacles]
        for i in range(N):
            centers = np.array([pr[i] for pr in preds])
            o.set_value(self.oc[i], centers)
            o.set_value(self.an[i], halfspaces(np.repeat(p_nom[i][None], len(obstacles), 0), centers))
        o.set_value(self.rr, np.array([ob.r for ob in obstacles]))
        o.set_value(self.dm, np.asarray(margins))
        o.set_value(self.z0, z0); o.set_value(self.pref, np.asarray(p_ref, float))
        if self.sol is not None:                       # warm start from last solution
            o.set_initial(self.sol.value_variables())
        else:
            o.set_initial(self.Z, np.array(z_nom).T)
        t0 = time.perf_counter()
        try:
            self.sol = o.solve()
            stats, ok = self.sol.stats(), True
        except RuntimeError:
            stats, ok = o.stats(), False
            self.sol = None
        t = time.perf_counter() - t0          # wall time of the full IPOPT solve
        if not ok:
            self.u_nom = None
            return np.zeros(2), dict(ok=False, plan=None, slack=np.nan, solve_time=t)
        u_plan = np.array(self.sol.value(self.U)).T
        self.u_nom = np.vstack([u_plan[1:], u_plan[-1:]])
        slack = float(self.sol.value(self.eps_s) + np.max(self.sol.value(self.eps)))
        return u_plan[0], dict(ok=True, plan=None, slack=slack, solve_time=t,
                               iters=stats.get("iter_count", np.nan))

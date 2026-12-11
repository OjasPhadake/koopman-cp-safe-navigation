"""Koopman MPC with conformal tightening and soft constraints (textbook Ch. 6).

Each step solves the QP

  min  sum_i ||p_i - p_ref||^2_Qp + ||u_i||^2_R
       + S (eps_s^2 + sum eps_i^2) + rho (eps_s + sum eps_i)        (paper 6a, 9)
  s.t. z_0 = g(x_k)
       z_{i+1} = A_i z_i + B_i u_i + c_i                            (paper 6b)
       a_{l,i}^T (p_i - o_l(k+i)) >= r_l + Delta_i - eps_s - eps_i  (paper 6c, 7)
       0 <= eps_s, eps_i,  eps_s + eps_i <= eps_max                 (paper 8)
       |v| <= V_MAX, |w| <= W_MAX
with p_i = [I_2 0] C z_i. For the linear model A_i = A, B_i = B, c_i = 0. For the
bilinear model (A_i, B_i, c_i) linearise z+ = A z + sum_j u_j B_j z along the
previous plan, so the problem is a QP every step.
"""
import numpy as np
import cvxpy as cp
from .dynamics import V_MAX, W_MAX
from .obstacles import halfspaces


class KoopmanMPC:
    def __init__(self, model, n_obs, N=10, qp=10.0, q_term=50.0, R=(0.1, 0.05),
                 S=1e4, rho=1e3, eps_max=0.5, sqp_iters_first=3, hs_mode="plan"):
        """hs_mode: 'plan' re-linearises half-spaces along the previous plan;
        'current' builds them from the agent's current position (paper Sec. IV)."""
        assert hs_mode in ("plan", "current")
        self.hs_mode = hs_mode
        self.m, self.N, self.n_obs = model, N, n_obs
        self.sqp_iters_first = sqp_iters_first
        p = model.dim if model.kind == "deep" else model.g.dim
        self.p = p

        self.z0 = cp.Parameter(p)
        self.pref = cp.Parameter(2)
        self.Ai = [cp.Parameter((p, p)) for _ in range(N)]
        self.Bi = [cp.Parameter((p, 2)) for _ in range(N)]
        self.ci = [cp.Parameter(p) for _ in range(N)]
        self.Aob = [cp.Parameter((n_obs, 2)) for _ in range(N)]
        self.bob = [cp.Parameter(n_obs) for _ in range(N)]
        # position read-out p_i = Pm_i z_i + po_i: [I 0] for EDMD, decoder Jacobian for deep
        self.Pm = [cp.Parameter((2, p)) for _ in range(N)]
        self.po = [cp.Parameter(2) for _ in range(N)]

        Z = cp.Variable((p, N + 1))
        U = cp.Variable((2, N))
        eps = cp.Variable(N, nonneg=True)
        eps_s = cp.Variable(nonneg=True)
        Ppos = cp.Variable((2, N))          # decoded positions p_1..p_N

        cons = [Z[:, 0] == self.z0,
                cp.abs(U[0]) <= V_MAX, cp.abs(U[1]) <= W_MAX,
                eps_s + eps <= eps_max]
        cost = 0
        for i in range(N):
            cons.append(Z[:, i + 1] == self.Ai[i] @ Z[:, i] + self.Bi[i] @ U[:, i] + self.ci[i])
            cons.append(Ppos[:, i] == self.Pm[i] @ Z[:, i + 1] + self.po[i])
            p_next = Ppos[:, i]
            cons.append(self.Aob[i] @ p_next >= self.bob[i] - eps_s - eps[i])
            w = q_term if i == N - 1 else qp
            cost += w * cp.sum_squares(p_next - self.pref)
            cost += R[0] * cp.square(U[0, i]) + R[1] * cp.square(U[1, i])
        cost += S * (cp.sum_squares(eps) + cp.square(eps_s)) + rho * (cp.sum(eps) + eps_s)

        self.prob = cp.Problem(cp.Minimize(cost), cons)
        assert self.prob.is_dpp()
        self.Z, self.U, self.eps, self.eps_s = Z, U, eps, eps_s
        self.u_nom = None

    # ------------------------------------------------------------------
    def _set_dynamics(self, z0, u_nom):
        """Fill (A_i, B_i, c_i); return the nominal lifted trajectory z_0..z_N."""
        m = self.m
        z_nom = [z0]
        for i in range(self.N):
            zb, ub = z_nom[-1], u_nom[i]
            if m.kind in ("linear", "deep"):
                self.Ai[i].value, self.Bi[i].value = m.A, m.B
                self.ci[i].value = np.zeros(len(z0))
            else:
                Mu = sum(ub[j] * m.Bs[j] for j in range(2))
                self.Ai[i].value = m.A + Mu
                self.Bi[i].value = m.input_matrix(zb)
                self.ci[i].value = -Mu @ zb
            z_nom.append(m.step_z(zb, ub))
        z_nom = np.array(z_nom)
        p_nom = []
        for i in range(self.N):
            if m.kind == "deep":
                pos, J = m.pos_and_jac(z_nom[i + 1])
                self.Pm[i].value, self.po[i].value = J, pos - J @ z_nom[i + 1]
            else:
                pos = m.C[:2] @ z_nom[i + 1]
                self.Pm[i].value, self.po[i].value = m.C[:2], np.zeros(2)
            p_nom.append(pos)
        return z_nom, np.array(p_nom)

    def _set_obstacles(self, p_nom, obstacles, margins):
        """Half-spaces linearised at the nominal positions p_nom (N x 2)."""
        preds = [o.predict(self.N) for o in obstacles]          # each N x 2
        for i in range(self.N):
            centers = np.array([pr[i] for pr in preds])
            radii = np.array([o.r for o in obstacles])
            a = halfspaces(np.repeat(p_nom[i][None], len(obstacles), 0), centers)
            self.Aob[i].value = a
            self.bob[i].value = np.sum(a * centers, axis=1) + radii + margins[i]

    def solve(self, x, p_ref, obstacles, margins):
        """Return (u0, info). margins: array of Delta_i, i = 1..N."""
        z0 = self.m.lift(x)
        self.z0.value, self.pref.value = z0, np.asarray(p_ref, float)
        first = self.u_nom is None
        if first:
            self.u_nom = np.zeros((self.N, 2))
        iters = self.sqp_iters_first if (first and self.m.kind != "linear") else 1
        for _ in range(iters):
            z_nom, p_nom = self._set_dynamics(z0, self.u_nom)
            if self.hs_mode == "current":
                p_nom = np.repeat(np.asarray(x[:2], float)[None], self.N, 0)
            self._set_obstacles(p_nom, obstacles, margins)
            try:
                self.prob.solve(solver=cp.OSQP, warm_start=True, eps_abs=1e-5,
                                eps_rel=1e-5, max_iter=20000)
            except cp.error.SolverError:
                pass
            ok = self.prob.status in ("optimal", "optimal_inaccurate")
            if not ok:
                break
            self.u_nom = self.U.value.T.copy()
        if not ok:
            self.u_nom = None
            return np.zeros(2), dict(ok=False, plan=None, slack=np.nan)
        u_plan = self.u_nom.copy()
        # shift the plan to warm-start the next step's linearisation
        self.u_nom = np.vstack([u_plan[1:], u_plan[-1:]])
        plan = self.m.predict(x, u_plan)[:, :2]
        slack = float(self.eps_s.value + np.max(self.eps.value))
        return u_plan[0], dict(ok=True, plan=plan, u_plan=u_plan, slack=slack,
                               solve_time=self.prob.solver_stats.solve_time)

    def reset(self):
        self.u_nom = None

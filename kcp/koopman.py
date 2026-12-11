"""EDMD Koopman models with a linear decoder (textbook Ch. 3).

The lifted state always starts with the original state, z = (x, phi(x)), so the
decoder is exactly C = [I_n 0]: decoded predictions are linear in z and the MPC
stays a QP (textbook Ch. 3, 'the decoder and the QP').

Two model classes:
  * 'linear'   : z+ = A z + B u                 (paper eq. 3)
  * 'bilinear' : z+ = A z + sum_j u_j B_j z     (control-affine Koopman lift)
For MPC, the bilinear model is linearised along a nominal lifted trajectory,
which gives a time-varying z+ = A z + B_i u per horizon step, still a QP.
"""
import numpy as np

N_STATE = 3
N_INPUT = 2


class Dictionary:
    """g(x) = [px, py, theta, 1, cos th, sin th, cos 2th, sin 2th, RBF(p)...]."""

    def __init__(self, n_rbf=3, rbf_width=1.5, seed=0):
        rng = np.random.default_rng(seed)
        self.centers = rng.uniform(-2.5, 2.5, size=(n_rbf, 2))
        self.width = rbf_width

    @property
    def dim(self):
        return 8 + len(self.centers)

    def __call__(self, X):
        X = np.atleast_2d(X)
        px, py, th = X[:, 0], X[:, 1], X[:, 2]
        feats = [px, py, th, np.ones_like(px), np.cos(th), np.sin(th),
                 np.cos(2 * th), np.sin(2 * th)]
        P = X[:, :2]
        for c in self.centers:
            r2 = np.sum((P - c) ** 2, axis=1)
            feats.append(np.exp(-r2 / (2 * self.width ** 2)))
        return np.stack(feats, axis=1)


class KoopmanModel:
    def __init__(self, kind="bilinear", dictionary=None, ridge=1e-6):
        assert kind in ("linear", "bilinear")
        self.kind = kind
        self.g = dictionary or Dictionary()
        self.ridge = ridge
        p = self.g.dim
        self.C = np.hstack([np.eye(N_STATE), np.zeros((N_STATE, p - N_STATE))])

    # ---------------------------------------------------------------- fit
    def _regressors(self, Z, U):
        if self.kind == "linear":
            return np.hstack([Z, U])
        return np.hstack([Z] + [U[:, [j]] * Z for j in range(U.shape[1])])

    def fit(self, X, U, Xp):
        """Ridge EDMD: Theta = Z+ Omega^T (Omega Omega^T + lambda I)^-1."""
        Z, Zp = self.g(X), self.g(Xp)
        Om = self._regressors(Z, U)                 # samples x features
        G = Om.T @ Om + self.ridge * np.eye(Om.shape[1])
        Theta = np.linalg.solve(G, Om.T @ Zp).T     # p x features
        p = self.g.dim
        self.A = Theta[:, :p]
        if self.kind == "linear":
            self.B = Theta[:, p:]
        else:
            self.Bs = [Theta[:, p * (j + 1): p * (j + 2)] for j in range(U.shape[1])]
        return self

    # ------------------------------------------------------------ predict
    def lift(self, x):
        return self.g(x)[0]

    def decode(self, z):
        return self.C @ z

    def step_z(self, z, u):
        if self.kind == "linear":
            return self.A @ z + self.B @ u
        return self.A @ z + sum(u[j] * (self.Bs[j] @ z) for j in range(len(u)))

    def input_matrix(self, z):
        """B(z) such that z+ = A z + B(z) u (exact for both model kinds)."""
        if self.kind == "linear":
            return self.B
        return np.stack([Bj @ z for Bj in self.Bs], axis=1)

    def predict(self, x0, us):
        """Roll out from x0 in lifted space; return decoded states (len(us), n)."""
        z = self.lift(x0)
        out = []
        for u in us:
            z = self.step_z(z, u)
            out.append(self.decode(z))
        return np.array(out)

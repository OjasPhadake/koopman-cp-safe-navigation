"""Deep Koopman model (paper Sec. III-A; Lusch, Kutz & Brunton 2018), in JAX.

encoder  phi : (px, py, cos th, sin th) -> z in R^p        (p = 11, as in the paper)
dynamics z+ = A z + B u                                     (paper eq. 3)
decoder  psi : z -> (px, py, cos th, sin th)                (nonlinear)
Loss = recon + linear-dynamics + T-step prediction + small infinity-norm term.

For the MPC the decoder is linearised around the nominal lifted trajectory, so each
step is still a QP: p_i ~ psi_pos(zb_i) + J_i (z_i - zb_i).
"""
import numpy as np
import jax
import jax.numpy as jnp
import optax

jax.config.update("jax_enable_x64", False)


def _feat(X):
    X = jnp.atleast_2d(X)
    return jnp.stack([X[:, 0], X[:, 1], jnp.cos(X[:, 2]), jnp.sin(X[:, 2])], axis=1)


def _mlp_init(key, sizes):
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        key, k = jax.random.split(key)
        params.append((jax.random.normal(k, (a, b)) * np.sqrt(2.0 / a), jnp.zeros(b)))
    return params


def _mlp(params, h):
    for W, b in params[:-1]:
        h = jnp.tanh(h @ W + b)
    W, b = params[-1]
    return h @ W + b


def _decode(params, z):
    return _mlp(params["dec"], z)


def _encode(params, F):
    return _mlp(params["enc"], F)


def _loss(params, Fwin, Uwin, w):
    """Fwin: (B, T+1, 4) features; Uwin: (B, T, 2)."""
    A, Bm = params["A"], params["B"]
    Z = _encode(params, Fwin.reshape(-1, 4)).reshape(Fwin.shape[0], Fwin.shape[1], -1)
    recon = jnp.mean((_decode(params, Z) - Fwin) ** 2)
    lin = jnp.mean((Z[:, 1:] - (Z[:, :-1] @ A.T + Uwin @ Bm.T)) ** 2)

    def roll(z, u):
        zn = z @ A.T + u @ Bm.T
        return zn, zn
    _, Zhat = jax.lax.scan(roll, Z[:, 0], jnp.swapaxes(Uwin, 0, 1))
    Zhat = jnp.swapaxes(Zhat, 0, 1)                      # (B, T, p)
    err = _decode(params, Zhat) - Fwin[:, 1:]
    pred = jnp.mean(err ** 2)
    linf = jnp.mean(jnp.max(jnp.abs(err[:, 0]), axis=1)) + \
        jnp.mean(jnp.max(jnp.abs(_decode(params, Z[:, 0]) - Fwin[:, 0]), axis=1))
    return w[0] * recon + w[1] * lin + w[2] * pred + w[3] * linf


class DeepKoopman:
    kind = "deep"

    def __init__(self, p=11, hidden=(64, 64), T=10, seed=0):
        self.p, self.T = p, T
        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
        self.params = dict(enc=_mlp_init(k1, (4, *hidden, p)),
                           dec=_mlp_init(k2, (p, *hidden, 4)),
                           A=jnp.eye(p), B=0.01 * jax.random.normal(k3, (p, 2)))

    @property
    def dim(self):
        return self.p

    # ---------------------------------------------------------------- train
    def fit(self, X, U, traj_len, steps=6000, batch=256, lr=1e-3,
            weights=(1.0, 1.0, 1.0, 0.01), seed=0, verbose=True):
        """X, U are trajectory-ordered transitions: blocks of traj_len samples."""
        T = self.T
        nT = len(X) // traj_len
        Xs = X.reshape(nT, traj_len, 3)
        Us = U.reshape(nT, traj_len, 2)
        # windows of T+1 states inside each trajectory
        idx = [(i, t) for i in range(nT) for t in range(traj_len - T)]
        Fw = np.stack([_feat(Xs[i, t:t + T + 1]) for i, t in idx])
        Uw = np.stack([Us[i, t:t + T] for i, t in idx])
        sched = optax.cosine_decay_schedule(lr, steps)
        opt = optax.adam(sched)
        state = opt.init(self.params)
        w = jnp.array(weights)

        @jax.jit
        def update(params, state, Fb, Ub):
            l, g = jax.value_and_grad(_loss)(params, Fb, Ub, w)
            upd, state = opt.update(g, state, params)
            return optax.apply_updates(params, upd), state, l

        rng = np.random.default_rng(seed)
        params = self.params
        for s in range(steps):
            b = rng.integers(0, len(Fw), batch)
            params, state, l = update(params, state, Fw[b], Uw[b])
            if verbose and s % 1000 == 0:
                print(f"    step {s:5d}  loss {float(l):.5f}")
        self.params = params
        self._compile()
        return self

    def _compile(self):
        P = self.params
        self.A, self.B = np.asarray(P["A"], float), np.asarray(P["B"], float)
        self._enc = jax.jit(lambda x: _encode(P, _feat(x))[0])
        dec_pos = lambda z: _decode(P, z)[:2]
        self._dec_pos = jax.jit(dec_pos)
        self._dec_jac = jax.jit(jax.jacobian(dec_pos))
        self._dec = jax.jit(lambda z: _decode(P, z))

    # -------------------------------------------------------------- interface
    def lift(self, x):
        return np.asarray(self._enc(jnp.asarray(x, jnp.float32)), float)

    def step_z(self, z, u):
        return self.A @ z + self.B @ u

    def input_matrix(self, z):
        return self.B

    def decode(self, z):
        f = np.asarray(self._dec(jnp.asarray(z, jnp.float32)), float)
        return np.array([f[0], f[1], np.arctan2(f[3], f[2])])

    def pos_and_jac(self, z):
        zj = jnp.asarray(z, jnp.float32)
        return np.asarray(self._dec_pos(zj), float), np.asarray(self._dec_jac(zj), float)

    def predict(self, x0, us):
        z = self.lift(x0)
        out = []
        for u in us:
            z = self.step_z(z, u)
            out.append(self.decode(z))
        return np.array(out)

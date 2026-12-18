"""Lemma 20.2, Theorem 20.3 and the grid derivative formula behind Lemma 20.4 on a toy with one site: part A
exactly for discrete laws; parts B and C by Gauss-Hermite quadrature (two orders compared); part D, a zero increment
leaves p unchanged (exact).
Does not check: the model with many sites; parts B and C are numerical tests. About five minutes.

Usage: python3 -I -B power_derivatives.py   (run without -O: the checks are assertions)
"""
import sys
import itertools
import numpy as np
from numpy.polynomial.hermite_e import hermegauss

rng = np.random.default_rng(20261218)


def lse(a, axis):
    mx = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(mx, axis=axis) + np.log(np.sum(np.exp(a - mx), axis=axis))


def psd_sqrt(A):
    w, V = np.linalg.eigh(A)
    w = np.clip(w, 0, None)
    return (V * np.sqrt(w)) @ V.T


class Model:
    def __init__(self, df, sig, gvals, gprob, s, t, theta, q):
        self.df = df            # field dimension: 1 (score only) or 2 (strategy, score)
        self.sig = sig          # array (S, 4): x_sigma, d_sigma, e_sigma, log mu_sigma
        self.gvals = np.asarray(gvals, float)
        self.gprob = np.asarray(gprob, float)
        self.s, self.t, self.theta = s, t, theta
        x, w = hermegauss(q)
        w = w / np.sqrt(2 * np.pi)
        if df == 1:
            self.nodes = x[:, None]
            self.wts = w
        else:
            self.nodes = np.array([[a, b] for a in x for b in x])
            self.wts = np.array([wa * wb for wa in w for wb in w])
        self.n = len(self.wts)

    def run(self, Y, beta, psi=None, full=False):
        """Y: list of L cumulative matrices (df x df), Y[0] is Y_1. beta: length L."""
        L = len(Y)
        n, df = self.n, self.df
        G = len(self.gvals)
        Bs = []
        prev = np.zeros((df, df))
        for l in range(L):
            Bs.append(psd_sqrt(2 * (Y[l] - prev)))
            prev = Y[l]
        # leaf fields: shape (n,)*L + (df,)
        xi = np.zeros((n,) * L + (df,))
        for l in range(L):
            inc = self.nodes @ Bs[l].T          # (n, df)
            shape = [1] * L + [df]
            shape[l] = n
            xi = xi + inc.reshape(shape)
        xs, ds, es, lmu = self.sig.T
        s2 = self.s ** 2
        # H for each g, leaf, sigma : shape (G,)+(n,)*L+(S,)
        gv = self.gvals.reshape((G,) + (1,) * L + (1,))
        xiw = xi[..., -1][None, ..., None]
        resid = ds - self.t * gv * es - xiw
        H = -resid ** 2 / (2 * s2) + lmu
        if df == 2:
            H = H + xi[..., 0][None, ..., None] * xs
        FL = lse(H, axis=-1)                    # (G,)+(n,)*L
        F = [None] * (L + 1)
        F[L] = FL
        tilts = [None] * (L + 1)
        for l in range(L, 0, -1):
            b = beta[l - 1]
            ax = l              # axis index of level l in arrays of shape (G, n_1..n_l)
            wshape = [1] * (l + 1)
            wshape[ax] = n
            lw = np.log(self.wts).reshape(wshape)
            Fl = F[l]
            Fm = lse(b * Fl + lw, axis=ax) / b
            F[l - 1] = Fm
            tilts[l] = np.exp(b * Fl + lw - b * np.expand_dims(Fm, ax))
        F0 = F[0]
        theta = self.theta
        p = lse(theta * F0 + np.log(self.gprob), axis=0) / theta
        if not full:
            return p
        out = dict(p=p, F=F, tilts=tilts, Bs=Bs, H=H, xi=xi, L=L)
        # root tilt
        rt = np.exp(theta * F0 + np.log(self.gprob) - theta * p)
        out['rt'] = rt
        # path weights on full shape (G,)+(n,)*L
        W = rt.reshape((G,) + (1,) * L)
        for l in range(1, L + 1):
            tl = tilts[l]
            W = W * tl.reshape(tl.shape + (1,) * (L - l))
        out['W'] = W
        gam = np.exp(H - FL[..., None])          # Gibbs of sigma given path
        out['gam'] = gam
        # gradient of H : (G,)+(n,)*L+(S,df)
        gradw = resid / s2
        if df == 2:
            gx = np.broadcast_to(xs, gradw.shape)
            gradH = np.stack([gx, gradw], axis=-1)
        else:
            gradH = gradw[..., None]
        out['gradH'] = gradH
        return out


def expand(a, L):
    """broadcast array of shape (G, n_1..n_l) to (G, n_1..n_L)."""
    return a.reshape(a.shape + (1,) * (L + 1 - a.ndim))


def analyse(model, Y, beta, psi):
    o = model.run(Y, beta, full=True)
    L = o['L']
    F, W, tilts = o['F'], o['W'], o['tilts']
    v = np.array([psi[l] / beta[l] for l in range(L)])
    S = sum(v[l - 1] * (expand(F[l], L) - expand(F[l - 1], L)) for l in range(1, L + 1))
    ES = np.sum(W * S)
    # N_l
    N = [None] * (L + 1)
    N[L] = S
    for l in range(L, 0, -1):
        N[l - 1] = np.sum(tilts[l] * N[l], axis=l)
    rt = o['rt']
    VarN0 = np.sum(rt * N[0] ** 2) - np.sum(rt * N[0]) ** 2
    Ed2 = [np.sum(W * (expand(N[l], L) - expand(N[l - 1], L)) ** 2) for l in range(1, L + 1)]
    EdF = [np.sum(W * (expand(F[l], L) - expand(F[l - 1], L))) for l in range(1, L + 1)]
    th = model.theta
    D = 1.0
    formula2 = (th * VarN0 + sum(beta[l - 1] * Ed2[l - 1] for l in range(1, L + 1))
                - 2 * sum(v[l - 1] ** 2 * EdF[l - 1] for l in range(1, L + 1))) / D
    VarS = np.sum(W * S ** 2) - ES ** 2
    # finite differences in power direction
    def pe(e):
        return model.run(Y, [beta[l] + e * psi[l] for l in range(L)])
    h = 1e-3
    p0 = pe(0.0)
    d1 = (-pe(2 * h) + 8 * pe(h) - 8 * pe(-h) + pe(-2 * h)) / (12 * h)
    d2 = (-pe(2 * h) + 16 * pe(h) - 30 * p0 + 16 * pe(-h) - pe(-2 * h)) / (12 * h * h)
    res = dict(d1=d1, ES=ES / D, d2=d2, formula2=formula2, VarS=VarS / D)
    # ---- Theorem 20.3 quantities
    gam, gradH = o['gam'], o['gradH']
    mL = np.sum(gam[..., None] * gradH, axis=-2)            # (G,)+(n,)*L+(df,)
    m = [None] * (L + 1)
    m[L] = mL
    for l in range(L, 0, -1):
        m[l - 1] = np.sum(tilts[l][..., None] * m[l], axis=l)
    Q = [None] * (L + 1)
    for l in range(L + 1):
        ml = m[l]
        Wl = W
        mm = expand_vec(ml, L)
        A = (np.sqrt(W)[..., None] * mm).reshape(-1, mm.shape[-1])
        Q[l] = A.T @ A
    Bst = [0.0] + [float(np.sum(Y[l - 1] * Q[l])) for l in range(1, L + 1)]
    Bterm = 4 * sum(v[l - 1] ** 2 * (Bst[l] - Bst[l - 1]) for l in range(1, L + 1))
    # E[S | g, sigma]
    Wj = W[..., None] * gam                                  # (G,)+(n,)*L+(S,)
    axes = tuple(range(1, L + 1))
    Pgs = np.sum(Wj, axis=axes)                              # (G,S)
    ESgs = np.sum(Wj * S[..., None], axis=axes) / Pgs
    T = np.sum(Pgs * (ESgs - ES) ** 2) / D
    EVarc = VarS - T
    # gradient norm
    Bs = o['Bs']
    grad2 = np.zeros_like(S)
    for k in range(1, L + 1):
        vec = v[k - 1] * expand_vec(m[k], L)
        for l in range(k + 1, L + 1):
            vec = vec + v[l - 1] * (expand_vec(m[l], L) - expand_vec(m[l - 1], L))
        gk = vec @ Bs[k - 1]          # B_k^T vec  (B symmetric)
        grad2 = grad2 + np.sum(gk ** 2, axis=-1)
    Egrad2 = np.sum(W * grad2)
    res.update(T=T, Bterm=Bterm, EVarc=EVarc, Egrad2=Egrad2,
               ident2D=2 * D * sum(v[l - 1] ** 2 * (Bst[l] - Bst[l - 1]) for l in range(1, L + 1)),
               Q=Q, Ystar_corr=None)
    # ---- Part C: grid derivative formula
    s2 = model.s ** 2
    A = (np.sqrt(W[..., None] * gam)[..., None] * gradH).reshape(-1, model.df)
    Epp = A.T @ A
    E22 = np.zeros((model.df, model.df)); E22[-1, -1] = 1.0
    Qstar = Epp - E22 / s2
    res['Qstar'] = Qstar
    return res


def expand_vec(a, L):
    # a: (G, n_1..n_l, df) -> (G, n_1..n_L, df)
    sh = a.shape[:-1]
    return a.reshape(sh + (1,) * (L + 1 - len(sh)) + (a.shape[-1],))


def random_instance(df, L, theta, s, scale):
    # increasing beta with beta_1=theta, beta_{L-1}=beta_L=1
    inner = np.sort(rng.uniform(theta, 1, size=L - 3))
    beta = [theta] + list(inner) + [1.0, 1.0]
    psi = [0.0] + list(rng.uniform(-1, 1, size=L - 3)) + [0.0, 0.0]
    # cumulative Y with Y_{L-1} <= s^2/4 I (prefix), terminal Y_L larger
    Y = []
    cur = np.zeros((df, df))
    incs = []
    for l in range(L - 1):
        A = rng.normal(size=(df, df))
        incs.append(A @ A.T + 0.05 * np.eye(df))
    tot = sum(incs)
    lam = np.max(np.linalg.eigvalsh(tot))
    fac = scale * (s ** 2 / 4) / lam
    for l in range(L - 1):
        cur = cur + fac * incs[l]
        Y.append(cur.copy())
    A = rng.normal(size=(df, df))
    Y.append(cur + 0.3 * (A @ A.T) + 0.2 * np.eye(df))
    return Y, beta, psi


def main():
    ok = True
    lines = []
    theta, s = 0.5, 0.7
    t = np.sqrt(1 - s ** 2)
    for case, (df, L, q) in enumerate([(1, 5, 12), (1, 5, 16), (2, 4, 5), (2, 4, 6), (1, 6, 9)]):
        for rep in range(3):
            S = 3
            sig = np.column_stack([rng.uniform(-1, 1, S), rng.uniform(-1, 1, S),
                                   rng.uniform(-1, 1, S), np.log(rng.uniform(0.2, 1, S))])
            model = Model(df, sig, [-0.8, 0.8], [0.5, 0.5], s, t, theta, q)
            Y, beta, psi = random_instance(df, L, theta, s, scale=1.0)
            r = analyse(model, Y, beta, psi)
            e1 = abs(r['d1'] - r['ES'])
            e2 = abs(r['d2'] - r['formula2'])
            lemma_bound = r['d2'] <= r['VarS'] + 1e-8
            thm = r['d2'] <= r['T'] + r['Bterm'] + 1e-7
            bl = r['EVarc'] <= 2 * r['Egrad2'] + 1e-7
            ident = abs(r['Egrad2'] - r['ident2D'])
            line = (f"df={df} L={L} q={q} rep={rep}: |d1-ES|={e1:.2e} |d2-formula|={e2:.2e} "
                    f"d2={r['d2']:.6f} VarS={r['VarS']:.6f} T={r['T']:.6f} 4sum={r['Bterm']:.6f} "
                    f"slack20.3={(r['T']+r['Bterm']-r['d2']):.6f} EVar(S|g,s)={r['EVarc']:.6f} "
                    f"2E|grad|^2={2*r['Egrad2']:.6f} |E|grad|^2-2D sum v^2 dB*|={ident:.2e}")
            lines.append(line)
            if e1 > 1e-6 or e2 > 1e-4 * max(1, abs(r['d2'])) or not lemma_bound or not thm or not bl or ident > 1e-9:
                ok = False
                lines.append("   ^ FAIL")
    # Part C: grid derivative formula (Gaussian quadrature test), df=1 and df=2
    for df, L, q in [(1, 5, 20), (2, 3, 10), (2, 3, 12)]:
        S = 3
        sig = np.column_stack([rng.uniform(-1, 1, S), rng.uniform(-1, 1, S),
                               rng.uniform(-1, 1, S), np.log(rng.uniform(0.2, 1, S))])
        model = Model(df, sig, [-0.8, 0.8], [0.5, 0.5], s, t, theta, q)
        Y, beta, psi = random_instance(df, L, theta, s, scale=1.0)
        if df == 2:
            # smaller terminal increment so that Gauss-Hermite quadrature of the
            # exponential strategy term is accurate (quadrature, not the formula, limits accuracy)
            Y[-1] = Y[-2] + 0.15 * (Y[-1] - Y[-2])
        r = analyse(model, Y, beta, psi)
        Q = r['Q']
        for l in range(1, L + 1):
            Eh = np.zeros((df, df)); Eh[0, 0] = 1.0
            if df == 2:
                Eh = np.array([[0.3, 0.2], [0.2, 0.5]])
            h = 1e-4
            def pY(e):
                Y2 = [y.copy() for y in Y]
                Y2[l - 1] = Y2[l - 1] + e * Eh
                return model.run(Y2, beta)
            fd = (pY(h) - pY(-h)) / (2 * h)
            if l < L:
                pred = -(beta[l] - beta[l - 1]) * float(np.sum(Q[l] * Eh))
            else:
                pred = float(np.sum(r['Qstar'] * Eh))
            err = abs(fd - pred)
            lines.append(f"grid derivative df={df} q={q} level {l}: FD={fd:.8f} formula={pred:.8f} err={err:.2e}")
            if err > 2e-5:
                ok = False
                lines.append("   ^ FAIL")
    # Part D: inserting a zero increment
    df, L, q = 1, 5, 10
    S = 3
    sig = np.column_stack([rng.uniform(-1, 1, S), rng.uniform(-1, 1, S),
                           rng.uniform(-1, 1, S), np.log(rng.uniform(0.2, 1, S))])
    model = Model(df, sig, [-0.8, 0.8], [0.5, 0.5], s, t, theta, q)
    Y, beta, psi = random_instance(df, L, theta, s, scale=1.0)
    p1 = model.run(Y, beta)
    Y2 = Y[:2] + [Y[1].copy()] + Y[2:]
    b2 = beta[:2] + [0.5 * (beta[1] + beta[2])] + beta[2:]
    p2 = model.run(Y2, b2)
    lines.append(f"zero-increment insertion: p={p1:.12f} p_inserted={p2:.12f} diff={abs(p1-p2):.1e}")
    if abs(p1 - p2) > 1e-10:
        ok = False
    print("\n".join(lines))
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == '__main__':
    main()

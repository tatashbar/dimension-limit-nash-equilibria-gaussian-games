"""The exact covariance rule behind Lemma 6.3 (the weights of cumulative derivatives), on the lattice toy of
cascade_toy.py.

Checks: (A) the covariance rule (19) by finite differences, for two observables, with standard and with
irregular increasing powers, L = 8, 16, 32; (B) a zero power gap at a level gives no dependence on that level;
(C) the first and second derivatives of later moments in cumulative coordinates scale like omega and omega^2,
uniformly in the depth.
Does not check: the multi-site block or the induction of Lemma 6.3 itself; a numerical test, not a proof.

Usage: python3 -I -B weights.py   (run without -O: the checks are assertions)
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cascade_toy as tb  # noqa: E402

THETA = tb.THETA
H, N, C0, DELTA = tb.H, tb.N, tb.C0, tb.DELTA
XI, PI, CQ = tb.XI, tb.PI, tb.CQ


def term_weights():
    a = np.outer(H, XI) + np.log(PI)
    a -= a.max(axis=1, keepdims=True)
    w = np.exp(a)
    return w / w.sum(axis=1, keepdims=True)


WT = term_weights()                       # Gibbs weights of sigma given X_L = h
P = XI[None, :] - CQ * H[:, None]         # p(sigma, h)


def backward(y, b):
    L = len(y)
    d = tb.increments(y)
    Fs = [None] * (L + 1)
    F = tb.FL
    Fs[L] = F
    for l in range(L, 0, -1):
        F = tb.step(F, 2 * d[l - 1], b[l])
        Fs[l - 1] = F
    return Fs


def forward(y, b, Fs):
    L = len(y)
    d = tb.increments(y)
    rho = np.zeros(N)
    rho[C0] = 1.0
    out = [rho]
    for l in range(1, L + 1):
        k = tb.kernel(2 * d[l - 1])
        src = np.where(rho > 0, rho * np.exp(-b[l] * np.where(rho > 0, Fs[l - 1], 0.0)), 0.0)
        tmp = np.convolve(src, k, mode="same")
        rho = tmp * np.exp(b[l] * Fs[l])
        rho[~np.isfinite(rho)] = 0.0
        out.append(rho)
    return out


class Cascade:
    def __init__(self, y, b):
        self.y, self.b, self.L = y, b, len(y)
        self.d = tb.increments(y)
        self.Fs = backward(y, b)
        self.rhos = forward(y, b, self.Fs)
        self.ks = [None] + [tb.kernel(2 * self.d[l - 1]) for l in range(1, self.L + 1)]
        self.m = [np.nan_to_num(tb.deriv(F, 1)) for F in self.Fs]
        self.K = [np.nan_to_num(tb.deriv(F, 2)) for F in self.Fs]

    def up(self, A, l):
        """x -> E[A(X_l) | X_{l-1} = x] (tilted transition)."""
        b, Fl, Fp = self.b[l], self.Fs[l], self.Fs[l - 1]
        M = Fl.max()
        c = np.convolve(np.exp(b * (Fl - M)) * A, self.ks[l], mode="same")
        out = c * np.exp(b * (M - Fp))
        return np.nan_to_num(out)

    def cond(self, A, frm, to):
        """x -> E[A(X_to) | X_frm = x], frm <= to."""
        for l in range(to, frm, -1):
            A = self.up(A, l)
        return A

    def E(self, A, l):
        return float(np.sum(self.rhos[l] * A))


def M_k(y, b, k):
    c = Cascade(y, b)
    return c.E(c.m[k] ** 2, k)


def master_rhs(c, j, Phi_cond, PhiP_cond_j, DPhi_cond_j, Phi_m_l_cond_j):
    """omega_j*(E[Phi Lambda_j] - 2E[m_j D Phi]).  Phi_cond(l): x->E[Phi|X_l]; PhiP_cond_j: E[Phi p|X_j];
    DPhi_cond_j: E[D_{>j}Phi | X_j]; Phi_m_l_cond_j(l): E[Phi m_l(X_l) | X_j] for j<l<L."""
    b, L = c.b, c.L
    om = lambda l: b[l + 1] - b[l]
    mu = c.m[j] ** 2
    Emu = c.E(mu, j)
    tot = b[1] * Emu * c.E(Phi_cond(0), 0)        # root term c_1 nu_0 (X_0 deterministic here)
    for l in range(1, j):
        nu_l = c.cond(mu, l, j)
        tot += om(l) * c.E(nu_l * Phi_cond(l), l)
    tot += (2 * b[j + 1] - b[j]) * c.E(mu * Phi_cond(j), j)
    tot -= 2 * c.E(c.m[j] * PhiP_cond_j, j)
    for l in range(j + 1, L):
        tot += 2 * om(l) * c.E(c.m[j] * Phi_m_l_cond_j(l), j)
    tot -= 2 * c.E(c.m[j] * DPhi_cond_j, j)
    return om(j) * tot


def test_A(L, b, lines, tag):
    y = tb.base_path(L)
    c = Cascade(y, b)
    j = L // 2
    ok = True
    # Phi = p^2
    Psi_L = np.sum(WT * P ** 2, axis=1)
    PsiP_L = np.sum(WT * P ** 3, axis=1)
    Phi_cond = lambda l: c.cond(Psi_L, l, L)
    rhs = master_rhs(c, j, Phi_cond, c.cond(PsiP_L, j, L), c.cond(-2 * CQ * np.sum(WT * P, axis=1), j, L),
                     lambda l: c.cond(c.m[l] * c.cond(Psi_L, l, L), j, l))
    eta = 1e-4 * min(c.d)

    def Ep2(t):
        z = y.copy()
        z[j - 1] += t
        cc = Cascade(z, b)
        return cc.E(Psi_L, L)
    lhs = (Ep2(eta) - Ep2(-eta)) / (2 * eta)
    rel = abs(lhs - rhs) / max(abs(lhs), 1e-300)
    lines.append("(A) %s L=%2d Phi=p^2      j=%2d  d/dy_j E[Phi]=% .6e  formula=% .6e  rel.err=%.1e  ratio/omega=% .4f"
                 % (tag, L, j, lhs, rhs, rel, lhs / (b[j + 1] - b[j])))
    ok &= rel < 1e-4
    # Phi = m_k(X_k)^2, k > j
    k = (3 * L) // 4
    mk2 = c.m[k] ** 2
    Phi_cond2 = lambda l: c.cond(mk2, l, k) if l <= k else None
    def Phi_m_l(l):
        if l < k:
            return c.cond(c.m[l] * c.cond(mk2, l, k), j, l)
        return c.cond(c.m[k] ** 3, j, k)
    rhs2 = master_rhs(c, j, Phi_cond2, c.cond(c.m[k] ** 3, j, k), c.cond(2 * c.m[k] * c.K[k], j, k), Phi_m_l)

    def Emk(t):
        z = y.copy()
        z[j - 1] += t
        cc = Cascade(z, b)
        return cc.E(cc.m[k] ** 2, k)
    lhs2 = (Emk(eta) - Emk(-eta)) / (2 * eta)
    rel2 = abs(lhs2 - rhs2) / max(abs(lhs2), 1e-300)
    lines.append("(A) %s L=%2d Phi=m_k^2 k=%2d j=%2d  d/dy_j E[Phi]=% .6e  formula=% .6e  rel.err=%.1e  ratio/omega=% .4f"
                 % (tag, L, k, j, lhs2, rhs2, rel2, lhs2 / (b[j + 1] - b[j])))
    ok &= rel2 < 1e-4
    return ok


def irregular_powers(L, rng):
    g = rng.uniform(0.3, 1.7, size=L)
    g = g / g.sum() * (1 - THETA)
    return np.concatenate([[THETA], THETA + np.cumsum(g)])


def main():
    lines = ["lattice toy (theta=%.2f, lattice %g); every number below is a test, not a proof" % (THETA, DELTA)]
    ok = True
    rng = np.random.default_rng(11)
    for L in (8, 16, 32):
        ok &= test_A(L, tb.powers(L), lines, "standard ")
    for L in (8, 16):
        bb = irregular_powers(L, rng)
        bb[-1] = 1.0
        ok &= test_A(L, bb, lines, "irregular")

    # (B) exact merging
    L = 16
    y = tb.base_path(L)
    b = tb.powers(L).copy()
    j = 6
    b[j + 1] = b[j]                       # zero power gap at level j
    b[j + 2:] = np.linspace(b[j], 1.0, L - j)[1:]
    eta = 0.2 * min(tb.increments(y))
    def shifted(t):
        z = y.copy(); z[j - 1] += t; return z
    df = abs(backward(shifted(eta), b)[0][C0] - backward(shifted(-eta), b)[0][C0])
    dM = max(abs(M_k(shifted(eta), b, k) - M_k(shifted(-eta), b, k)) for k in (3, 10, 14))
    lines.append("(B) zero gap at j=%d: |f(y_j+eta)-f(y_j-eta)|=%.1e, max_k |M_k change|=%.1e (eta=%.3f)" % (j, df, dM, eta))
    ok &= df < 1e-9 and dM < 1e-7

    # (C) scaling of dM_k/dy_j and d^2 M_k/dy_i dy_j
    r1, r2 = [], []
    for L in (8, 16, 32):
        y = tb.base_path(L)
        b = tb.powers(L)
        om = (1 - THETA) / L
        i, j, k = L // 4, L // 2, (3 * L) // 4
        eta = 0.05 * min(tb.increments(y))
        def Mk(si, sj):
            z = y.copy(); z[i - 1] += si; z[j - 1] += sj; return M_k(z, b, k)
        d1 = (Mk(0, eta) - Mk(0, -eta)) / (2 * eta)
        d2 = (Mk(eta, eta) - Mk(eta, -eta) - Mk(-eta, eta) + Mk(-eta, -eta)) / (4 * eta * eta)
        r1.append(d1 / om)
        r2.append(d2 / om ** 2)
    lines.append("(C) (dM_k/dy_j)/omega for L=8,16,32: " + " ".join("% .4f" % v for v in r1))
    lines.append("(C) (d2M_k/dy_i dy_j)/omega^2 for L=8,16,32: " + " ".join("% .4f" % v for v in r2))
    ok &= max(abs(v) for v in r1) < 3 * abs(r1[0]) + 1 and max(abs(v) for v in r2) < 3 * abs(r2[0]) + 1
    lines.append("RESULT: " + ("PASS" if ok else "FAIL"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

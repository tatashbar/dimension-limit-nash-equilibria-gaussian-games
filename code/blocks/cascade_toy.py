"""A one-site, one-dimensional toy of the tilted Gaussian cascade of Section 4, computed exactly on a fine
lattice. Also imported by weights.py and step_profiles.py.

Checks: (a) the first derivative in cumulative coordinates behind (3); (b) the immediate Hessian of
Lemma 7.2 and its bounded off-diagonal kernel; (c) the depth-uniform third-derivative bound (21) on
a one-level spike and on rough random directions, L = 8 to 64; (d) the mixed estimate in the proof of Lemma 7.2;
(e) the power-variation term of the first variation in Section 8.
Does not check: the multi-site block; a test of plausibility on a toy, not a proof.

Usage: python3 -I -B cascade_toy.py   (run without -O: the checks are assertions)
"""
import sys
import numpy as np

THETA = 0.4
XI = np.array([-1.0, 0.3, 2.0])
PI = np.array([0.3, 0.5, 0.2])
CQ = 0.3
W, DELTA = 12.0, 0.005
H = np.arange(-W, W + DELTA / 2, DELTA)
N = H.size
C0 = N // 2


def terminal():
    a = np.outer(H, XI) + np.log(PI)
    mx = a.max(axis=1, keepdims=True)
    return (mx[:, 0] + np.log(np.exp(a - mx).sum(axis=1))) - CQ * H ** 2 / 2


FL = terminal()


def kernel(var):
    s = np.sqrt(var)
    half = int(np.ceil(9 * s / DELTA)) + 2
    x = np.arange(-half, half + 1) * DELTA
    k = np.exp(-x ** 2 / (2 * var))
    return k / k.sum()


def step(F, var, b):
    k = kernel(var)
    mx = F.max()
    e = np.exp(b * (F - mx))
    c = np.convolve(e, k, mode="same")
    with np.errstate(divide="ignore"):
        return mx + np.log(c) / b


def powers(L):
    return np.array([THETA + (1 - THETA) * l / L for l in range(L + 1)])  # b_0 unused


def increments(y):
    d = np.diff(np.concatenate([[0.0], y]))
    if np.any(d <= 0):
        raise ValueError("nonpositive increment")
    return d


def backward(y, b=None):
    L = len(y)
    if b is None:
        b = powers(L)
    d = increments(y)
    Fs = [None] * (L + 1)
    Fs[L] = FL
    F = FL
    for l in range(L, 0, -1):
        F = step(F, 2 * d[l - 1], b[l])
        Fs[l - 1] = F
    return Fs


def f_of(y):
    return backward(y)[0][C0]


def deriv(F, order):
    g = np.full_like(F, np.nan)
    if order == 1:
        g[2:-2] = (-F[4:] + 8 * F[3:-1] - 8 * F[1:-3] + F[:-4]) / (12 * DELTA)
    else:
        g[2:-2] = (-F[4:] + 16 * F[3:-1] - 30 * F[2:-2] + 16 * F[1:-3] - F[:-4]) / (12 * DELTA ** 2)
    return g


def forward(y, Fs):
    """laws of the field after l increments under the tilted path (rho_0 = point mass at 0)."""
    L = len(y)
    b = powers(L)
    d = increments(y)
    rho = np.zeros(N)
    rho[C0] = 1.0
    out = [rho]
    for l in range(1, L + 1):
        k = kernel(2 * d[l - 1])
        # rho_l(h') = sum_h rho(h) k(h'-h) exp(b(F_l(h') - F_{l-1}(h)))
        src = rho * np.exp(-b[l] * np.where(rho > 0, Fs[l - 1], 0.0))
        src[rho == 0] = 0.0
        tmp = np.convolve(src, k, mode="same")
        rho = tmp * np.exp(b[l] * Fs[l])
        rho[~np.isfinite(rho)] = 0.0
        out.append(rho)
    return out


def base_path(L):
    v = np.arange(1, L) / L
    pre = 0.3 + 0.5 * v
    return np.concatenate([pre, [0.3 + 0.5 + 0.3]])


def base_path_steep(L):
    v = np.arange(1, L) / L
    pre = 0.3 + 2.0 * v
    return np.concatenate([pre, [0.3 + 2.0 + 0.3]])


def main():
    ok = True
    lines = []
    lines.append("theta=%.2f lattice spacing=%g half-width=%g" % (THETA, DELTA, W))

    # (a) and (b)
    for L in (8, 16, 32, 64):
        y = base_path(L)
        Fs = backward(y)
        rhos = forward(y, Fs)
        omega = (1 - THETA) / L
        mass_err = max(abs(r.sum() - 1) for r in rhos)
        l = L // 2
        m = deriv(Fs[l], 1)
        K = deriv(Fs[l], 2)
        msk = np.isfinite(m) & np.isfinite(K)
        Em2 = np.sum(rhos[l][msk] * m[msk] ** 2)
        EK2 = np.sum(rhos[l][msk] * K[msk] ** 2)
        eta = 1e-4 * y[0] / L
        def fy(i, t):
            z = y.copy(); z[i] += t; return f_of(z)
        g_num = (fy(l - 1, eta) - fy(l - 1, -eta)) / (2 * eta)  # y index l-1 is level l
        g_pred = -omega * Em2
        mL = deriv(Fs[L], 1); KL = deriv(Fs[L], 2)
        mk = np.isfinite(mL) & np.isfinite(KL)
        gL_pred = np.sum(rhos[L][mk] * (KL[mk] + mL[mk] ** 2))
        gL_num = (fy(L - 1, eta) - fy(L - 1, -eta)) / (2 * eta)
        relA = abs(g_num - g_pred) / abs(g_pred)
        relAL = abs(gL_num - gL_pred) / abs(gL_pred)
        # (b) immediate Hessian
        eta2 = 0.05 / L
        f0 = f_of(y)
        h2 = (fy(l - 1, eta2) - 2 * f0 + fy(l - 1, -eta2)) / eta2 ** 2
        ratio_b = h2 / (-2 * omega * EK2)
        # off-diagonal between v=1/4 and v=3/4
        i, j = L // 4 - 1, 3 * L // 4 - 1
        def fij(si, sj):
            z = y.copy(); z[i] += si; z[j] += sj; return f_of(z)
        off = (fij(eta2, eta2) - fij(eta2, -eta2) - fij(-eta2, eta2) + fij(-eta2, -eta2)) / (4 * eta2 ** 2)
        lines.append("L=%3d mass_err=%.1e (a) rel.err prefix=%.2e terminal=%.2e | (b) d2f/dy_l^2 / (-2 omega E K^2)=%.4f"
                     "  L^2*offdiag=%.4f" % (L, mass_err, relA, relAL, ratio_b, L * L * off))
        if relA > 1e-4 or relAL > 1e-4 or mass_err > 1e-9:
            ok = False
        if L == 64 and abs(ratio_b - 1) > 0.1:
            ok = False
        if L == 64:
            lines.append("      (b) |ratio-1| at L=64: %.4f" % abs(ratio_b - 1))
        if abs(L * L * off) > 5.0:
            ok = False

    # (c) third derivatives
    rng = np.random.default_rng(7)
    spike, rnd, mixed = [], [], []
    for L in (8, 16, 32, 64):
        y = base_path(L)
        omega = (1 - THETA) / L
        d = increments(y)
        l = L // 2
        # spike at cumulative level l
        eta = 0.1 * min(d[l - 1], d[l])
        def fs(t):
            z = y.copy(); z[l - 1] += t; return f_of(z)
        d3 = (fs(2 * eta) - 2 * fs(eta) + 2 * fs(-eta) - fs(-2 * eta)) / (2 * eta ** 3)
        spike.append(abs(d3) / omega)
        # rough random directions
        worst = 0.0
        for rep in range(3):
            h = rng.uniform(-1, 1, size=L)
            dh = np.diff(np.concatenate([[0.0], h]))
            tmax = 0.45 * np.min(d / np.maximum(np.abs(dh), 1e-12))
            et = min(0.2 * tmax, 2e-3)
            def ft(t):
                return f_of(y + t * h)
            d3r = (ft(2 * et) - 2 * ft(et) + 2 * ft(-et) - ft(-2 * et)) / (2 * et ** 3)
            rhs = abs(h[-1]) ** 3 + omega * np.sum(np.abs(h[:-1]) ** 3)
            worst = max(worst, abs(d3r) / rhs)
        rnd.append(worst)
        # mixed D^3 f(h,k,k): steeper base path (larger increments) for finite-difference room
        y2 = base_path_steep(L)
        d2 = increments(y2)
        vgrid = np.arange(1, L + 1) / L
        worst_m = 0.0
        for kind in ("h smooth,k rough", "h rough,k smooth", "h rough,k rough"):
            for rep in range(3):
                hs = np.cos(2 * np.pi * vgrid + rep)
                ks = np.sin(2 * np.pi * vgrid + 0.5 * rep)
                hr = rng.uniform(-1, 1, size=L)
                kr = rng.uniform(-1, 1, size=L)
                hh = hs if kind.startswith("h smooth") else hr
                kk = kr if kind.endswith("k rough") else ks
                dk = np.diff(np.concatenate([[0.0], kk]))
                dhh = np.diff(np.concatenate([[0.0], hh]))
                ek = 0.2 * np.min(d2 / np.maximum(np.abs(dk), 1e-12))
                eh = 0.2 * np.min(d2 / np.maximum(np.abs(dhh), 1e-12))
                ek, eh = min(ek, 2e-2), min(eh, 2e-2)
                def S(s):
                    base = y2 + s * hh
                    return (f_of(base + ek * kk) - 2 * f_of(base) + f_of(base - ek * kk)) / ek ** 2
                D3 = (S(eh) - S(-eh)) / (2 * eh)
                k2 = kk[-1] ** 2 + np.sum(kk[:-1] ** 2) / L
                worst_m = max(worst_m, abs(D3) / (np.max(np.abs(hh)) * k2))
        mixed.append(worst_m)
    # (e) power variation term of the time-change formula (Section 8): df/db_l ~ Delta_l E[m^2]
    pw = []
    for L in (16, 32, 64, 128):
        y = base_path(L)
        Fs = backward(y)
        rhos = forward(y, Fs)
        d = increments(y)
        l = L // 2
        b = powers(L)
        eb = 1e-4
        bp = b.copy(); bp[l] += eb
        bm = b.copy(); bm[l] -= eb
        dfdb = (backward(y, bp)[0][C0] - backward(y, bm)[0][C0]) / (2 * eb)
        m = deriv(Fs[l - 1], 1)
        msk = np.isfinite(m)
        pred = d[l - 1] * np.sum(rhos[l - 1][msk] * m[msk] ** 2)
        pw.append(dfdb / pred)
    lines.append("(e) (df/db_l)/(Delta_l E[m_{l-1}^2]) for L=16,32,64,128: " + " ".join("%.5f" % s for s in pw))
    if not (abs(pw[-1] - 1) < 0.02 and abs(pw[-1] - 1) < abs(pw[0] - 1)):
        ok = False
    lines.append("(c) spike |d3f/dy_l^3|/omega for L=8,16,32,64: " + " ".join("%.4f" % s for s in spike))
    lines.append("(c) rough |d3f|/(|h_L|^3+sum omega|h_i|^3), worst of 3: " + " ".join("%.4f" % s for s in rnd))
    lines.append("(d) mixed |D3f(h,k,k)|/(|h|_inf |k|_2^2), worst of 9 (smooth/rough mixes): "
                 + " ".join("%.4f" % s for s in mixed))
    # boundedness in L: the ratio may not grow like L (a depth cost would multiply it by 8 over L=8..64)
    if max(spike) / min(spike) > 3 or max(rnd[1:]) > 3 * max(rnd[0], 1e-3) + 1 or max(mixed) > 3 * mixed[0] + 1:
        ok = False
    lines.append("RESULT: " + ("PASS" if ok else "FAIL"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

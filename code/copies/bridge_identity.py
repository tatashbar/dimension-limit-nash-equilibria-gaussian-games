"""The identity (94) and the curvature bound of Theorem 19.2 in a model with one matrix coordinate
(the identity does not depend on the dimension), by quadrature.
Does not check: the identity exactly; a quadrature test. About six minutes.

Usage: python3 -I -B bridge_identity.py   (run without -O: the checks are assertions)
"""
import numpy as np
from scipy.optimize import minimize_scalar
from numpy.polynomial.hermite_e import hermegauss

s = 0.6
words = [(0.9, 0.8, 0.3), (-0.5, -0.7, 0.45), (0.1, 0.5, 0.25)]  # (b, B, weight); c = max B^2
bb = np.array([q[0] for q in words]); BB = np.array([q[1] for q in words]); pp = np.array([q[2] for q in words])
c = (BB ** 2).max()


def f_tau(w, tau):
    w = np.asarray(w)[..., None]
    A = s * s + tau * BB ** 2
    e = np.log(pp) + 0.5 * np.log(s * s / A) - (bb - BB * w) ** 2 / (2 * A)
    M = e.max(-1, keepdims=True)
    ex = np.exp(e - M)
    val = M[..., 0] + np.log(ex.sum(-1))
    g = (ex * (BB * (bb - BB * w) / A)).sum(-1) / ex.sum(-1)
    # second derivative: E[-B^2/A] + Var(grad of summand)
    gi = BB * (bb - BB * w) / A
    wts = ex / ex.sum(-1, keepdims=True)
    h2 = (wts * (-BB ** 2 / A)).sum(-1) + (wts * gi ** 2).sum(-1) - g ** 2
    return val, g, h2


def E_cost(lam, u, grid=None):
    tau = 1 - lam
    wmin = minimize_scalar(lambda w: 0.5 * w * w + tau * f_tau(w, tau)[0], bounds=(-20, 20), method='bounded', options={'xatol': 1e-12}).x
    half = 14 * np.sqrt(lam * (s * s + c) / (s * s))
    grid = np.linspace(wmin - half, wmin + half, 2001)
    fv, g, h2 = f_tau(grid, tau)
    U = (0.5 * grid ** 2 + tau * fv) / lam
    U -= U.min()
    p = np.exp(-U); dw = grid[1] - grid[0]; p /= p.sum() * dw
    Eg2 = (p * g ** 2).sum() * dw
    sig = np.sqrt(lam * (1 - u))
    ylo = np.sqrt(u) * grid.min() - 10 * sig; yhi = np.sqrt(u) * grid.max() + 10 * sig
    ys = np.linspace(ylo, yhi, 2001); dy = ys[1] - ys[0]
    K = np.exp(-(ys[:, None] - np.sqrt(u) * grid[None, :]) ** 2 / (2 * sig * sig)) / np.sqrt(2 * np.pi * sig * sig)
    den = K @ (p * dw)
    num = K @ (p * g * dw)
    Econd2 = (num ** 2 / np.maximum(den, 1e-300)).sum() * dy
    return (Eg2 - Econd2) / (2 * lam), (1 + tau * h2).min() / lam


def main():
    ok = True
    xs, ws = hermegauss(160); ws = ws / ws.sum()
    # L(0) = E log Z(G)
    L0 = (ws * f_tau(xs, 0.0)[0]).sum()
    res = minimize_scalar(lambda w: f_tau(w, 1.0)[0] + 0.5 * w * w, bounds=(-20, 20), method='bounded', options={'xatol': 1e-12})
    p0 = res.fun
    grid = np.linspace(-14, 14, 2801)
    gl, gw = np.polynomial.legendre.leggauss(40)
    lams = 0.5 * (gl + 1); lw = 0.5 * gw
    tot = 0.0; curv_ok = True
    for lam, a in zip(lams, lw):
        inner = 0.0
        for u, b in zip(lams, lw):
            e, curv = E_cost(lam, u, grid)
            inner += b * e
            if curv < s * s / (lam * (s * s + c)) - 1e-9:
                curv_ok = False
        tot += a * inner
    print(f"L(0) = E log Z(G)                = {L0:.10f}")
    print(f"p(0) = min (f_1 + w^2/2)          = {p0:.10f}")
    print(f"int int E(lambda,u)               = {tot:.10f}")
    print(f"p(0) - int int E - L(0)           = {p0 - tot - L0:.3e}")
    print(f"curvature >= s^2/(lambda(s^2+c)) on the grid: {curv_ok}")
    if abs(p0 - tot - L0) > 1e-5 or not curv_ok:
        ok = False
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == '__main__':
    main()

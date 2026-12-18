"""Lemma 18.2, the exact two-copy cost (87), for a smooth f of the kind used there (log of a finite
Gaussian mixture of exponentials of nonpositive quadratics): Phi'(u) against (1-beta)/(4kD) E_u|p1-p2|^2, the
integrated form and the starting value, for three parameter sets (Gauss-Hermite quadrature; endpoint tolerance 1e-5,
above the quadrature error).
Does not check: the identity exactly; a quadrature test. About five minutes.

Usage: python3 -I -B cost_identity.py   (run without -O: the checks are assertions)
"""
import numpy as np
from numpy.polynomial.hermite_e import hermegauss

xs, ws = hermegauss(36); ws = ws / ws.sum()          # standard normal quadrature

s = 0.7
words = [(0.4, 1.1, 0.25), (-0.9, 0.6, 0.35), (0.2, -1.3, 0.4)]  # (b, slope, prior weight)


def f(w):
    w = np.asarray(w)[..., None]
    b = np.array([q[0] for q in words]); sl = np.array([q[1] for q in words]); p = np.array([q[2] for q in words])
    e = -(b - sl * w) ** 2 / (2 * s * s) + np.log(p)
    M = e.max(-1, keepdims=True)
    return (M + np.log(np.exp(e - M).sum(-1, keepdims=True)))[..., 0]


def fv_and_grad(w, v, beta):
    # f_v(w) and its derivative; derivative via d/dw of the log mean of exp(beta f)
    pts = np.asarray(w)[..., None] + np.sqrt(v) * xs
    fb = beta * f(pts)
    M = fb.max(-1, keepdims=True)
    e = np.exp(fb - M) * ws
    val = (M[..., 0] + np.log(e.sum(-1))) / beta
    eps = 1e-5
    fp = (f(pts + eps) - f(pts - eps)) / (2 * eps)
    grad = (e * fp).sum(-1) / e.sum(-1)
    return val, grad


def Phi_and_cost(u, D, theta, k, lam, h):
    beta = theta / k
    w = np.sqrt(lam - h) * xs                       # outer nodes
    # Y = sqrt(u) * L z, L Cholesky of [[1,-(1-beta)],[-(1-beta),1]]
    rho = -(1 - beta)
    Lc = np.array([[1.0, 0.0], [rho, np.sqrt(1 - rho * rho)]])
    Z1, Z2 = np.meshgrid(xs, xs, indexing='ij'); W2 = np.outer(ws, ws)
    Y1 = np.sqrt(u) * (Lc[0, 0] * Z1)
    Y2 = np.sqrt(u) * (Lc[1, 0] * Z1 + Lc[1, 1] * Z2)
    v = h - u
    a1 = w[:, None, None] + Y1[None]; a2 = w[:, None, None] + Y2[None]
    if v > 1e-14:
        f1, p1 = fv_and_grad(a1, v, beta); f2, p2 = fv_and_grad(a2, v, beta)
    else:
        f1 = f(a1); f2 = f(a2); e = 1e-5
        p1 = (f(a1 + e) - f(a1 - e)) / (2 * e); p2 = (f(a2 + e) - f(a2 - e)) / (2 * e)
    S = f1 + f2
    Ms = S.max(axis=(1, 2), keepdims=True)
    eS = np.exp(S - Ms) * W2[None]
    Lu = Ms[:, 0, 0] + np.log(eS.sum(axis=(1, 2)))
    inner = (eS * (p1 - p2) ** 2).sum(axis=(1, 2)) / eS.sum(axis=(1, 2))
    a = beta * Lu / 2
    Ma = a.max(); ea = np.exp(a - Ma) * ws
    Phi = (Ma + np.log(ea.sum())) / (D * theta)
    cost = (ea * inner).sum() / ea.sum()
    return Phi, cost


def main():
    ok = True
    for (D, theta, k, lam, h) in [(1.0, 0.6, 1, 0.8, 0.3), (3.0, 0.45, 2, 0.5, 0.2), (2.0, 0.9, 4, 1.0, 0.5)]:
        beta = theta / k
        coef = (1 - beta) / (4 * k * D)
        # derivative check at interior points
        for u in (0.3 * h, 0.7 * h):
            du = 1e-4
            d_num = (Phi_and_cost(u + du, D, theta, k, lam, h)[0] - Phi_and_cost(u - du, D, theta, k, lam, h)[0]) / (2 * du)
            d_txt = coef * Phi_and_cost(u, D, theta, k, lam, h)[1]
            rel = abs(d_num - d_txt) / max(1e-12, abs(d_txt))
            print(flush=True); print(f"D={D} theta={theta} k={k} lam={lam} h={h} u={u:.4f}: Phi'(u) numeric={d_num:.8e}  (1-b)/(4kD)E|p1-p2|^2={d_txt:.8e}  rel.diff={rel:.1e}")
            if rel > 1e-4:
                ok = False
        # integrated form and endpoint identification
        gl, gw = np.polynomial.legendre.leggauss(12)
        us = 0.5 * h * (gl + 1); uw = 0.5 * h * gw
        integ = sum(c * coef * Phi_and_cost(uu, D, theta, k, lam, h)[1] for uu, c in zip(us, uw))
        P0 = Phi_and_cost(0.0, D, theta, k, lam, h)[0]; Ph = Phi_and_cost(h, D, theta, k, lam, h)[0]
        # F_D(lambda, C) with C = [0] start: (D theta)^{-1} log E exp(beta f(sqrt(lambda) g))  (k copies of f folded in f here)
        a = beta * f(np.sqrt(lam) * xs); Ma = a.max()
        F_start = (Ma + np.log((np.exp(a - Ma) * ws).sum())) / (D * theta)
        print(f"   Phi(h)-Phi(0)={Ph-P0:.10e}  integral of cost={integ:.10e}  diff={Ph-P0-integ:.1e};  Phi(0)-F(lambda,C)={P0-F_start:.1e}; cost>=0: {integ>=0}")
        if abs(Ph - P0 - integ) > 1e-6 * max(1, abs(integ)) or abs(P0 - F_start) > 1e-5 or integ < 0:
            ok = False
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == '__main__':
    main()

"""Section 17: parts A-F, exact or symbolic and random-matrix checks of the identities of Lemma 17.2 and
Theorem 17.1; part G, the numerical Hessian of the conditional input density in a model with D = 2, L = 1, 2, a test
of Lemma 17.2 and Proposition 17.10. (The rate at equality is tested by rate.py.)
Does not check: the comparison of two sizes as a whole.

Usage: python3 -I -B angle_checks.py   (run without -O: the checks are assertions)
"""
import math, itertools
import numpy as np
import sympy as sp
from numpy.polynomial.hermite_e import hermegauss

ok = True
def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)

rng = np.random.default_rng(11)

def Rfun(w, n, th):
    h = 1 - th
    return (math.sqrt(th**2 * w**2 + 4 * h * n * (2 * w - n)) - th * w) / 2

def Phi(q, th):
    h = 1 - th
    return (math.sqrt(th**2 + 4 * h * (1 - q * q)) - th) / 2

# A. eigenvalue formula: top eigenvalue of h G'G'^T - F'F'^T equals R(|F'|^2, |F'|^2 - F'.G')
bad = 0
for trial in range(3000):
    k = int(rng.integers(2, 6)); th = rng.uniform(0.01, 0.99); h = 1 - th
    F = rng.standard_normal(k); G = rng.standard_normal(k)
    G = G / np.linalg.norm(G) * np.linalg.norm(F)          # equal norms, as for F', G'
    w = F @ F; n = w - F @ G
    top = np.linalg.eigvalsh(h * np.outer(G, G) - np.outer(F, F))[-1]
    if abs(top - max(Rfun(w, n, th), 0.0)) > 1e-9 * (1 + w): bad += 1
check("A: top eigenvalue of hG'G'^T - F'F'^T is R(w, n) (3000 random cases)", bad == 0)

# B. monotonicity of R and Phi facts
bad = 0
for trial in range(5000):
    th = rng.uniform(0.001, 0.999); w = rng.uniform(0, 10); n = rng.uniform(0, w)
    e = 1e-6
    if Rfun(w + e, n, th) < Rfun(w, n, th) - 1e-12: bad += 1
    if n + e <= w and Rfun(w, n + e, th) < Rfun(w, n, th) - 1e-12: bad += 1
    q = rng.uniform(0, 1); h = 1 - th
    c = rng.uniform(0, 2)
    if abs(Rfun(c, c * (1 - q), th) - c * Phi(q, th)) > 1e-9 * (1 + c): bad += 1
    if Phi(q, th) > h * 2 * (1 - q) / th + 1e-12: bad += 1          # Phi <= h rho^2/theta
    if Phi(q, th) > math.sqrt(1 - q * q) + 1e-12: bad += 1
    if abs(Phi(0, th) - h) > 1e-12: bad += 1
check("B: R increasing in w and n; R(c,c(1-q)) = c Phi; Phi(0)=h; Phi <= h rho^2/theta; Phi <= sqrt(1-q^2)", bad == 0)

# C. completion identities with random matrices
bad = 0
for trial in range(300):
    Np = int(rng.integers(1, 5)); L = int(rng.integers(1, 6)); th = rng.uniform(0.05, 0.95)
    h = 1 - th; Dl = h / L; beta = [None] + [th + k * Dl for k in range(1, L + 1)]
    s2 = rng.uniform(0.05, 1)
    C = [None] + [rng.standard_normal((Np, int(rng.integers(1, 4)))) for _ in range(L)]
    d = []
    for l in range(L + 1):
        M = s2 * np.eye(Np)
        for k in range(l + 1, L + 1): M = M + beta[k] * C[k] @ C[k].T
        d.append(M)
    f = rng.standard_normal(Np); hk = [None] + [rng.standard_normal(C[k].shape[1]) for k in range(1, L + 1)]
    u = [f]
    for k in range(1, L + 1): u.append(u[-1] + C[k] @ hk[k])
    v = [None] + [hk[k] + beta[k] * C[k].T @ np.linalg.solve(d[k - 1], u[k - 1]) for k in range(1, L + 1)]
    J = [None] + [np.eye(C[k].shape[1]) + beta[k] * C[k].T @ np.linalg.solve(d[k], C[k]) for k in range(1, L + 1)]
    for l in range(L + 1):
        rhs = np.linalg.solve(d[0], f) + sum((np.linalg.solve(d[k], C[k] @ v[k]) for k in range(1, l + 1)), np.zeros(Np))
        if np.max(np.abs(np.linalg.solve(d[l], u[l]) - rhs)) > 1e-8: bad += 1
    lhs = sum(hk[k] @ hk[k] for k in range(1, L + 1)) + u[L] @ u[L] / s2 - Dl * sum(u[l] @ np.linalg.solve(d[l], u[l]) for l in range(L))
    rhs = th * f @ np.linalg.solve(d[0], f) + sum(v[k] @ J[k] @ v[k] for k in range(1, L + 1))
    if abs(lhs - rhs) > 1e-8 * (1 + abs(lhs)): bad += 1
    for k in range(1, L + 1):
        A = rng.standard_normal(Np)
        dk = np.linalg.inv(d[k]); dkm = np.linalg.inv(d[k - 1])
        lossl = A @ dk @ C[k] @ np.linalg.solve(J[k], C[k].T @ dk @ A)
        lossr = (A @ (dk - dkm) @ A) / beta[k]
        if abs(lossl - lossr) > 1e-8 * (1 + abs(lossl)): bad += 1
check("C: telescoping identity, quadratic completion identity and the loss identity (300 random systems)", bad == 0)

# D. coefficient inequality sum (1-b_k) y_k/(d_{k-1} d_k) <= sum (1-b_k) y_k /(s^2 d_0)  (scalar)
bad = 0
for trial in range(5000):
    L = int(rng.integers(1, 30)); th = rng.uniform(0.01, 0.99); h = 1 - th; Dl = h / L
    beta = np.array([th + k * Dl for k in range(1, L + 1)])
    y = rng.exponential(1, L) * (rng.uniform(size=L) < 0.7); s2 = rng.uniform(0.01, 2)
    dd = [s2 + sum(beta[k - 1] * y[k - 1] for k in range(l + 1, L + 1)) for l in range(L + 1)]
    lhs = sum((1 - beta[k - 1]) * y[k - 1] / (dd[k - 1] * dd[k]) for k in range(1, L + 1))
    rhs = sum((1 - beta[k - 1]) * y[k - 1] for k in range(1, L + 1)) / (s2 * dd[0])
    if lhs > rhs * (1 + 1e-12) + 1e-15: bad += 1
check("D: coefficient bound by the weighted Chebyshev inequality (5000 random sequences)", bad == 0)

# E. minimum over the auxiliary scalar v
z1, z2, vv, s, y, h = sp.symbols('a b v s y h', real=True)    # a = F.z, b = G.z
form = vv**2 + ((z1 + sp.sqrt(y) * vv)**2 - h * (z2 + sp.sqrt(y) * vv)**2) / s**2
vstar = sp.solve(sp.diff(form, vv), vv)[0]
mn = sp.simplify(form.subs(vv, vstar))
claimed = (z1**2 - h * z2**2 - h * (y / s**2) * (z2 - z1)**2) / (s**2 + (1 - h) * y)
check("E: min over v equals ((F.z)^2 - h(G.z)^2 - h(y/s^2)((G-F).z)^2)/(s^2+theta y)", sp.simplify(mn - claimed) == 0)
expand_ok = sp.simplify((1 - h) * z1**2 - 2 * h * z1 * (z2 - z1) - h * (z2 - z1)**2 - (z1**2 - h * z2**2)) == 0
check("E: theta|f|^2 - 2h f.w - h|w|^2 = |f|^2 - h|f+w|^2", expand_ok)

# G. tiny model: Hessian of V_sigma = |inputs|^2/2 - H_sigma + Delta sum_{l<L} F_l
def build(D, r, t, words1, words2, targ1, targ2):
    # whitened input g in R^{2 D^2}: pair (a,b) -> (M1[a,b], M2[b,a]) = Sigma^{1/2} (g1,g2)/sqrt(D)
    Sig = np.array([[1, r], [r, 1]]); ev, U = np.linalg.eigh(Sig); Sh = U @ np.diag(np.sqrt(ev)) @ U.T
    nin = 2 * D * D
    M1 = np.zeros((D, D, nin)); M2 = np.zeros((D, D, nin))
    idx = 0
    for a_ in range(D):
        for b_ in range(D):
            for c_ in range(2):
                e = np.zeros(2); e[c_] = 1; m = Sh @ e / math.sqrt(D)
                M1[a_, b_, idx] = m[0]; M2[b_, a_, idx] = m[1]; idx += 1
    taus = list(itertools.product(range(len(words1)), range(len(words2))))
    B = []; tg = []
    for (i1, i2) in taus:
        # side 1 payoff t M1 x2, side 2 payoff t M2 x1
        B1 = t * np.einsum('abk,b->ak', M1, words2[i2]); B2 = t * np.einsum('abk,b->ak', M2, words1[i1])
        B.append(np.vstack([B1, B2])); tg.append(np.concatenate([targ1[i1], targ2[i2]]))
    return B, tg, taus

def lse_quad_hess(Kmats, evecs, dinv, logw):
    # F = log sum_tau w_tau exp(-(1/2) e_tau^T dinv e_tau), e_tau = evecs[tau] - K_tau x  (linear in x)
    vals = np.array([lw - 0.5 * e @ dinv @ e for lw, e in zip(logw, evecs)])
    mx = vals.max(); p = np.exp(vals - mx); p /= p.sum()
    grads = [K.T @ dinv @ e for K, e in zip(Kmats, evecs)]
    gbar = sum(pi * gr for pi, gr in zip(p, grads))
    H = sum(pi * (-K.T @ dinv @ K) for pi, K in zip(p, Kmats))
    H = H + sum(pi * np.outer(gr - gbar, gr - gbar) for pi, gr in zip(p, grads))
    return mx + math.log(np.exp(vals - mx).sum()), gbar, H

def hessV(g, sig, B, tg, s2, th, ys, L, gh):
    # ys[k] (k=1..L): per-level payoff variance per side (scalar on each side), C_k = diag(sqrt y)
    N = B[0].shape[0]; nin = B[0].shape[1]; D = N // 2
    Cs = [None] + [np.diag(np.concatenate([np.full(D, math.sqrt(ys[k][0])), np.full(D, math.sqrt(ys[k][1]))])) for k in range(1, L + 1)]
    h = 1 - th; Dl = h / L; beta = [None] + [th + k * Dl for k in range(1, L + 1)]
    nz = N * L; tot = nin + nz
    Hs = np.eye(tot)
    Kfull = np.hstack([B[sig]] + [Cs[k] for k in range(1, L + 1)])
    Hs += Kfull.T @ Kfull / s2
    nw = len(B); logw = [-math.log(nw)] * nw
    if L == 1:
        d0 = s2 * np.eye(N) + beta[1] * Cs[1] @ Cs[1].T
        e = [tg[tau] - B[tau] @ g for tau in range(nw)]
        _, _, H0 = lse_quad_hess(B, e, np.linalg.inv(d0), logw)
        Hs[:nin, :nin] += Dl * H0
        return Hs
    if L == 2:
        d1 = s2 * np.eye(N) + beta[2] * Cs[2] @ Cs[2].T; d1i = np.linalg.inv(d1)
        x, wq = gh
        # F_1(g, z1) and its Hessian in (g, z1); F_0(g) by quadrature over z1
        K1 = [np.hstack([B[tau], Cs[1]]) for tau in range(nw)]
        z0 = np.zeros(N)
        e = [tg[tau] - B[tau] @ g for tau in range(nw)]
        _, _, H1 = lse_quad_hess(K1, e, d1i, logw)          # Hessian at z1 = 0 (the point of V)
        Hs[:nin + N, :nin + N] += Dl * H1
        # quadrature for F_0
        Fv = []; gv = []; Hv = []
        for node, wt in zip(x, wq):
            e = [tg[tau] - B[tau] @ g - Cs[1] @ node for tau in range(nw)]
            F1, gr, Hh = lse_quad_hess(B, e, d1i, logw)
            Fv.append(F1); gv.append(gr); Hv.append(Hh)
        Fv = np.array(Fv); a = beta[1] * Fv + np.log(wq); a -= a.max(); pt = np.exp(a); pt /= pt.sum()
        gbar = sum(p * gr for p, gr in zip(pt, gv))
        H0 = sum(p * Hh for p, Hh in zip(pt, Hv)) + beta[1] * sum(p * np.outer(gr - gbar, gr - gbar) for p, gr in zip(pt, gv))
        Hs[:nin, :nin] += Dl * H0
        return Hs
    raise ValueError

def gh_nodes(N, m):
    xs, ws = hermegauss(m); ws = ws / ws.sum()
    pts = np.array(list(itertools.product(xs, repeat=N))); wts = np.prod(np.array(list(itertools.product(ws, repeat=N))), axis=1)
    return pts, wts

def two_perm_orbit(q):
    a0 = (math.sqrt(1 + q) + math.sqrt(1 - q)) / math.sqrt(2) * 1.0
    b0 = (math.sqrt(1 + q) - math.sqrt(1 - q)) / math.sqrt(2)
    # a0^2 + b0^2 = 2, a0 b0 = q
    return [np.array([a0, b0]), np.array([b0, a0])]

D = 2
gh = gh_nodes(2 * D, 7)
# G1: hypothesis satisfied => smallest Hessian eigenvalue positive (random and adversarial inputs)
worst_ratio = math.inf; npos = 0; ncases = 0
for trial in range(60):
    th = rng.uniform(0.1, 0.9); r = rng.uniform(-0.9, 0.9); s2 = rng.uniform(0.2, 0.9); t = math.sqrt(1 - s2)
    q = rng.uniform(0, 0.95); c = t * t * (1 + abs(r))
    L = 1 if trial % 2 == 0 else 2
    ytot = [rng.uniform(0, 0.6), rng.uniform(0, 0.6)]
    ys = [None] + [[ytot[0] / L, ytot[1] / L] for _ in range(L)]
    Rv = Rfun(c + max(ytot), c * (1 - q), th)
    if Rv >= s2 - 0.02: continue
    nu = s2 - Rv
    W1 = two_perm_orbit(q); W2 = two_perm_orbit(q)
    T1 = [rng.standard_normal(D) for _ in W1]; T2 = [rng.standard_normal(D) for _ in W2]
    B, tg, taus = build(D, r, t, W1, W2, T1, T2)
    for k in range(6):
        g = rng.standard_normal(2 * D * D) * (1 + 3 * k)
        sig = int(rng.integers(len(B)))
        Hs = hessV(g, sig, B, tg, s2, th, ys, L, gh)
        lam = np.linalg.eigvalsh((Hs + Hs.T) / 2)[0]
        ncases += 1; npos += lam > 0
        worst_ratio = min(worst_ratio, lam / nu)
check("G1: under the hypothesis of Lemma 17.2 the Hessian is positive (%d cases, L=1,2; min eig/nu = %.4f)" % (ncases, worst_ratio), npos == ncases and ncases > 50)

# G2: Proposition 17.10 example, L=1, zero field: along matrices killing v and growing on u, the
# Hessian at word (u,u) tends to 1 - c Phi/s^2 (smallest eigenvalue)
bad = 0; rows = []
for (th, r, s2, q) in [(0.3, 0.4, 0.5, 0.3), (0.5, -0.6, 0.35, 0.0), (0.2, 0.0, 0.6, 0.6), (0.7, 0.8, 0.25, 0.2)]:
    t = math.sqrt(1 - s2); c = t * t * (1 + abs(r))
    W = two_perm_orbit(q); u_ = W[0] / math.sqrt(2); v_ = W[1] / math.sqrt(2)
    B, tg, taus = build(D, r, t, W, W, [np.zeros(D)] * 2, [np.zeros(D)] * 2)
    # matrix pair: M1 = M2^T-matched direction killing v: M1 = M2 = e u_perp^T with u_perp orthogonal to v
    uperp = np.array([v_[1], -v_[0]]); e1 = np.array([1.0, 0.3])
    M1t = np.outer(e1, uperp); M2t = np.outer(e1, uperp)
    # whitened coordinates of (M1, M2): pair (a,b) holds (M1[a,b], M2[b,a])
    Sig = np.array([[1, r], [r, 1]]); ev, U = np.linalg.eigh(Sig); Sih = U @ np.diag(ev ** -0.5) @ U.T
    g0 = []
    for a_ in range(D):
        for b_ in range(D):
            g0.extend(list(Sih @ np.array([M1t[a_, b_], M2t[b_, a_]]) * math.sqrt(D)))
    g0 = np.array(g0)
    sig = taus.index((0, 0))
    target = 1 - c * Phi(q, th) / s2
    lam_last = None
    for k in [5, 20, 80]:
        Hs = hessV(k * g0, sig, B, tg, s2, th, [None, [0.0, 0.0]], 1, None)
        lam_last = np.linalg.eigvalsh((Hs + Hs.T) / 2)[0]
    rows.append((th, r, s2, q, target, lam_last))
    if abs(lam_last - target) > 1e-6: bad += 1
for row in rows:
    print("   theta=%.2f r=%.2f s^2=%.2f q=%.2f  1-c Phi/s^2=%.6f  smallest eigenvalue=%.6f" % row)
check("G2: Proposition 17.10 limit 1 - c Phi_theta(q)/s^2 reproduced (incl. negative cases)", bad == 0 and any(rw[4] < 0 for rw in rows))

print("RESULT: PASS" if ok else "RESULT: FAIL")

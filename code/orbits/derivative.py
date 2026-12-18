"""The two derivative formulas of Lemma 17.6 in the smallest model with a nontrivial Gibbs average (two sites per
side, zero field), by quadrature and finite differences.
Does not check: the general case; a test, not a proof.

Usage: python3 -I -B derivative.py   (run without -O: the checks are assertions)
"""
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
import itertools, math

D = 2
theta = 0.45
s2 = 0.55
t2 = 1 - s2
r = -0.6
a0 = math.sqrt(2 - 0.6**2); b0 = 0.6          # a0^2 + b0^2 = 2
X = [np.array([a0, b0]), np.array([b0, a0])]
T1 = [np.array([0.7, -1.1]), np.array([-1.1, 0.7])]   # targets on side 1, permuted with x
T2 = [np.array([0.3, 0.9]), np.array([0.9, 0.3])]

def integrals(n, lam, s2v, t2v):
    nodes, weights = hermegauss(n)
    weights = weights / math.sqrt(2 * math.pi)
    # 4 pairs (a,b), each two independent normals (g, g') -> M1 = g/sqrt(D), M2 = (r g + sqrt(1-r^2) g')/sqrt(D)
    grids = np.array(np.meshgrid(*([nodes] * 6), indexing='ij')).reshape(6, -1)
    wg = np.prod(np.array(np.meshgrid(*([weights] * 6), indexing='ij')).reshape(6, -1), axis=0)
    acc = dict(Z=0.0, term=0.0, pref=0.0, om=0.0)
    t = math.sqrt(t2v); s2loc = s2v
    for i0 in range(n):
        for i1 in range(n):
            g = np.vstack([np.full(grids.shape[1], nodes[i0]), np.full(grids.shape[1], nodes[i1]), grids])
            w = weights[i0] * weights[i1] * wg
            # pairs p = (a,b) in order (0,0),(0,1),(1,0),(1,1): g[2p], g[2p+1]
            M1 = np.empty((2, 2, g.shape[1])); M2 = np.empty((2, 2, g.shape[1]))
            for p, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
                u1 = g[2 * p]; u2 = g[2 * p + 1]
                M1[a, b] = u1 / math.sqrt(D)
                M2[b, a] = (r * u1 + math.sqrt(1 - r * r) * u2) / math.sqrt(D)
            Hs = []; stats = []
            for s1, s2w in itertools.product([0, 1], [0, 1]):
                x1, x2 = X[s1], X[s2w]
                z1 = t * math.sqrt(lam) * np.einsum('abk,b->ak', M1, x2)
                z2 = t * math.sqrt(lam) * np.einsum('bak,a->bk', M2, x1)
                om1 = (T1[s1][:, None] - z1) / s2loc
                om2 = (T2[s2w][:, None] - z2) / s2loc
                H = -s2loc / 2 * ((om1**2).sum(0) + (om2**2).sum(0))
                W1 = (om1**2).sum(0) / D; W2 = (om2**2).sum(0) / D
                U1 = (om1 * x1[:, None]).sum(0) / D; U2 = (om2 * x2[:, None]).sum(0) / D
                A1 = om1[:, None, :] * x2[None, :, None] / D        # (a on side 1, b on side 2)
                A2 = x1[:, None, None] * om2[None, :, :] / D
                Hs.append(H); stats.append((W1 + W2 + 2 * r * U1 * U2, A1, A2, (om1**2).sum(0) + (om2**2).sum(0)))
            Hs = np.array(Hs); Hmax = Hs.max(0)
            ew = np.exp(Hs - Hmax)                      # 4 x N
            Zs = ew.mean(0) * np.exp(Hmax)
            gibbs = ew / ew.sum(0)
            term = sum(gibbs[k] * stats[k][0] for k in range(4))
            A1m = sum(gibbs[k] * stats[k][1] for k in range(4))
            A2m = sum(gibbs[k] * stats[k][2] for k in range(4))
            pref = (A1m**2).sum((0, 1)) + (A2m**2).sum((0, 1)) + 2 * r * (A1m * A2m).sum((0, 1))
            om = sum(gibbs[k] * stats[k][3] for k in range(4))
            Zt = Zs**theta * w
            acc['Z'] += Zt.sum(); acc['term'] += (Zt * term).sum(); acc['pref'] += (Zt * pref).sum()
            acc['om'] += (Zt * om).sum()
    return acc

def Phi(n, lam, s2v, t2v, raw=True):
    acc = integrals(n, lam, s2v, t2v)
    v = math.log(acc['Z']) / (D * theta)
    return v + (lam * t2v / s2v if raw else 0.0), acc

ok = True
lam = 0.7
gaps = []
for n in [5, 6, 7, 8]:
    base, acc = Phi(n, lam, s2, t2)
    kappa = t2 / 2
    formula = kappa * (acc['term'] / acc['Z'] - (1 - theta) * acc['pref'] / acc['Z'])
    d = 1e-4
    fd = (Phi(n, lam + d, s2, t2)[0] - Phi(n, lam - d, s2, t2)[0]) / (2 * d)
    # claim 2: change s2 at fixed signal variance t^2 lam -> keep t2 fixed in z, vary s2 only
    fd2 = (Phi(n, lam, s2 + d, t2, raw=False)[0] - Phi(n, lam, s2 - d, t2, raw=False)[0]) / (2 * d)
    formula2 = acc['om'] / acc['Z'] / (2 * D)
    print(f"n={n}: dPhi/dlam formula {formula:.10f}  finite difference {fd:.10f}  gap {abs(formula-fd):.2e};"
          f"  d/ds2 formula {formula2:.10f}  fd {fd2:.10f}  gap {abs(formula2-fd2):.2e}", flush=True)
    gaps.append((abs(formula - fd), abs(formula2 - fd2)))
# lambda formula: gap must shrink geometrically with the rule (quadrature error); s2 formula: exact
# identity under any measure, so its gap is the finite-difference error only.
lg = [g[0] for g in gaps]
ok = all(lg[i+1] < 0.3*lg[i] for i in range(len(lg)-1)) and lg[-1] < 2e-5 and all(g[1] < 1e-7 for g in gaps)
print("lambda-formula gaps:", ["%.2e" % x for x in lg])
print("note: quadrature test only (simulation-type evidence), not a proof")
print("RESULT: PASS" if ok else "RESULT: FAIL")

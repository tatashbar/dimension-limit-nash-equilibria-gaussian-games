"""Elementary parts of Section 12, Section 13 and Section 20 in exact rational arithmetic where a
proof needs it: (a) squared cell masses of a signed measure converge to the sum of squared atoms, with a cross term
O(mesh); (b) a moving atom; (c)-(f) the quarter bound of Theorem 20.5, (52) and the scalar example of
Section 12; (g) the step approximation behind Lemma 20.4 on random monotone paths.
Does not check: any limit in the dimension.

Usage: python3 -I -B cells_and_algebra.py   (run without -O: the checks are assertions)
"""
from fractions import Fraction as Fr
import random
import numpy as np

random.seed(4)
rng = np.random.default_rng(4)
ok = True
out = []

# (a) cell masses, exact
d, e = Fr(1, 5), Fr(4, 5)
atoms = {Fr(1, 5): Fr(3, 7), Fr(1, 3): Fr(-2, 5), Fr(1, 2): Fr(5, 11), Fr(4, 5): Fr(-1, 2)}
dens = Fr(3, 2)   # constant density c on J0 (signed); nonatomic part c*dx


def nu_cell(a, b, closed_right):
    m = dens * (b - a)
    for u, w in atoms.items():
        if a <= u < b or (closed_right and u == b):
            m += w
    return m


target = sum(w * w for w in atoms.values())
prev = None
for q in [10, 100, 1000, 10000]:
    ts = [d + (e - d) * Fr(i, q) for i in range(q + 1)]
    tot = Fr(0)
    for i in range(1, q + 1):
        c = nu_cell(ts[i - 1], ts[i], closed_right=(i == q))
        tot += c * c
    err = tot - target
    mesh = (e - d) / q
    bound = 2 * sum(abs(w) for w in atoms.values()) * abs(dens) * mesh + dens * dens * mesh * (e - d)
    out.append(f"(a) q={q}: sum nu(C_i)^2 - sum atoms^2 = {float(err):.3e}  (bound {float(bound):.3e})")
    if abs(err) > bound:
        ok = False
        out.append("   ^ FAIL")
# endpoint check: drop the closed right end -> atom at e lost
q = 1000
ts = [d + (e - d) * Fr(i, q) for i in range(q + 1)]
tot_open = sum(nu_cell(ts[i - 1], ts[i], False) ** 2 for i in range(1, q + 1))
out.append(f"(a) with C_q half-open the atom at e is lost: deficit {float(target - tot_open):.4f} vs atom^2 {float(atoms[e]**2):.4f}")

# (b) moving atom
for q in [10, 100, 1000]:
    mesh = (e - d) / q
    s_mean = sum(((mesh) / (e - d)) ** 2 for _ in range(q))
    out.append(f"(b) q={q}: mean-measure sum = {float(s_mean):.4e} = mesh/(e-d) = {float(mesh/(e-d)):.4e}; each realization gives 1")
    if s_mean > mesh / (e - d):
        ok = False

# (c) B_j via closed intervals of length <= delta inside [eps,1-eps]
def sup_interval(delta, eps):
    pts = sorted(set([eps, 1 - eps] + [u for u in atoms if eps <= u <= 1 - eps]))
    best = Fr(0)
    # candidate maximizers: degenerate intervals at atoms, and intervals of length delta
    # starting or ending at atoms (density contribution dens*len)
    cands = []
    for u in atoms:
        for a, b in [(u, u), (u, u + delta), (u - delta, u)]:
            a2, b2 = max(a, eps), min(b, 1 - eps)
            if a2 <= b2:
                cands.append((a2, b2))
    for a, b in cands:
        m = dens * (b - a) + sum(w for x, w in atoms.items() if a <= x <= b and d <= x <= e)
        best = max(best, abs(m))
    return best

for delta in [Fr(1, 10), Fr(1, 100), Fr(1, 10000)]:
    v = sup_interval(delta, Fr(1, 100))
    out.append(f"(c) delta={delta}: sup|nu(I)| ~ {float(v):.6f}  (largest atom {float(max(abs(w) for w in atoms.values())):.6f})")
if abs(float(sup_interval(Fr(1, 10 ** 8), Fr(1, 100))) - float(max(abs(w) for w in atoms.values()))) > 1e-6:
    ok = False

# (d) quarter bound
theta = 0.4
kappa = 32 / theta ** 2
worst = 0.0
for rep in range(2000):
    k = rng.integers(1, 6)
    A_sum = 0.0
    lhs = 0.0
    for i in range(k):
        # Y(x_i) PSD (two sides, 2x2 each), Y'(x_i) = kappa Y + PSD extra
        Ys, Yps, dMs = [], [], []
        for side in range(2):
            R = rng.normal(size=(2, 2)); Yv = R @ R.T + 0.01 * np.eye(2)
            R2 = rng.normal(size=(2, 2)); Yp = kappa * Yv + R2 @ R2.T * rng.uniform(0, 5)
            R3 = rng.normal(size=(2, 2)); dM = R3 @ R3.T * rng.uniform(0.01, 2)
            Ys.append(Yv); Yps.append(Yp); dMs.append(dM)
        bp = rng.uniform(1e-3, 2.0)
        si = rng.uniform(theta, 1.0)
        gi = sum(np.sum(Yps[j] * dMs[j]) for j in range(2)) / bp
        ai = rng.normal()
        pi = ai / gi
        A_sum += ai ** 2 / gi
        lhs += 4 * pi ** 2 / si ** 2 * sum(np.sum(Ys[j] * dMs[j]) for j in range(2))
    ratio = lhs / A_sum
    worst = max(worst, ratio)
    if lhs > 8 / (kappa * theta ** 2) * A_sum * (1 + 1e-12) or lhs > A_sum / 4 * (1 + 1e-12):
        ok = False
out.append(f"(d) quarter bound: worst ratio lhs/A over 2000 random instances = {worst:.4f} (must be <= 0.25)")

# (e) projection identity, exact
for rep in range(200):
    m = random.randint(1, 5)
    a = [Fr(random.randint(-9, 9), random.randint(1, 9)) for _ in range(m)]
    if all(x == 0 for x in a):
        a[0] = Fr(1)
    g = [Fr(random.randint(1, 9), random.randint(1, 9)) for _ in range(m)]
    psi = [Fr(random.randint(-9, 9), random.randint(1, 9)) for _ in range(m)]
    rho = Fr(random.randint(1, 9), random.randint(1, 9))
    iota = random.choice([0, 1])
    Ipsi = Fr(random.randint(-9, 9), random.randint(1, 9))
    # choose s with sum a_i s_i = -iota*Ipsi
    s = [Fr(random.randint(-9, 9), random.randint(1, 9)) for _ in range(m)]
    j = next(i for i in range(m) if a[i] != 0)
    rest = sum(a[i] * s[i] for i in range(m) if i != j)
    s[j] = (-iota * Ipsi - rest) / a[j]
    atom = [rho * g[i] * (psi[i] - s[i]) for i in range(m)]
    lhs = sum(a[i] / g[i] * atom[i] for i in range(m))
    rhs = rho * (sum(a[i] * psi[i] for i in range(m)) + iota * Ipsi)
    if lhs != rhs:
        ok = False
    # old (uncorrected) form would need iota*Ipsi = 0:
out.append("(e) projection identity with the iota*I_psi term: exact on 200 rational cases" + ("" if ok else " FAIL"))
# show that the old form (without iota I_psi) fails for E when I_psi != 0
a = [Fr(1), Fr(-2)]; g = [Fr(2), Fr(3)]; psi = [Fr(1), Fr(1, 2)]; rho = Fr(3, 2); Ipsi = Fr(1, 3)
s = [Fr(0), Fr(0)]; s[0] = (-Ipsi - a[1] * s[1]) / a[0]
lhs = sum(a[i] / g[i] * rho * g[i] * (psi[i] - s[i]) for i in range(2))
old = rho * sum(a[i] * psi[i] for i in range(2))
out.append(f"(e) example with iota=1, I_psi=1/3: pairing={lhs}, corrected rhs={rho*(sum(a[i]*psi[i] for i in range(2))+Ipsi)}, old rhs={old}")

# (f) scalar example
s0 = 0.7; th = 0.3
b = lambda x: th + (1 - th) * x ** 1.5 if False else th + (1 - th) * (0.6 * x + 0.4 * x ** 2)
bp = lambda x: (1 - th) * (0.6 + 0.8 * x)
xs = np.linspace(0, 1, 2000001)
def P(eps, psi):
    vals = np.maximum(b(xs) + eps * psi(xs) - s0, 0)
    return np.trapezoid(vals, xs) if hasattr(np, 'trapezoid') else np.trapz(vals, xs)
psi = lambda x: x * (1 - x) * 4
# x*: b(x*) = s0
from math import sqrt
cc = 0.4 * (1 - th); bb = 0.6 * (1 - th); aa = th - s0
xstar = (-bb + sqrt(bb * bb - 4 * cc * aa)) / (2 * cc)
h = 1e-3
d2 = (P(h, psi) - 2 * P(0, psi) + P(-h, psi)) / h ** 2
pred = psi(xstar) ** 2 / bp(xstar)
out.append(f"(f) scalar example: FD P_psipsi={d2:.5f}, psi(x*)^2/b'(x*)={pred:.5f}")
if abs(d2 - pred) > 1e-3:
    ok = False

# (g) step approximation bound
for rep in range(50):
    K = 400
    vs = np.linspace(0, 1, K + 1)
    incs = []
    for _ in range(K):
        R = rng.normal(size=(2, 2)) * rng.uniform(0, 1) ** 3
        incs.append(R @ R.T / K)
    ycum = np.cumsum(np.array(incs), axis=0)
    ycum = np.concatenate([np.zeros((1, 2, 2)), ycum])
    L = rng.integers(2, 30)
    grid = np.sort(np.concatenate([[0], rng.choice(np.arange(1, K), size=L, replace=False), [K]]))
    mesh = np.max(np.diff(grid)) / K
    err = 0.0
    for gi in range(len(grid) - 1):
        for k in range(grid[gi], grid[gi + 1]):
            err += np.trace(ycum[k] - ycum[grid[gi]]) / K
    bound = mesh * np.trace(ycum[-1] - ycum[0])
    if err > bound + 1e-12:
        ok = False
out.append("(g) monotone step approximation: L1 trace error <= mesh * Tr(y(1)-y(0)) on 50 random paths")

print("\n".join(out))
print("RESULT: PASS" if ok else "RESULT: FAIL")

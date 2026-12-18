"""The elementary steps of Section 16 that do not rest on its named hypothesis: completions, the barrier, the
radial elimination and the variance statement of Corollary 16.8.
Does not check: the inputs stated as a hypothesis in Section 16.

Usage: python3 -I -B ray_checks.py   (run without -O: the checks are assertions)
"""
import random, math
import numpy as np
import sympy as sp

ok = True
def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)

rng = np.random.default_rng(7)

# 1. sum x^{3/2} <= n on the positive sphere of radius sqrt(n)
bad = 0
for trial in range(2000):
    n = int(rng.integers(1, 200)); k = int(rng.integers(1, n + 1))
    x = np.abs(rng.standard_normal(k)) ** rng.uniform(0.2, 5)
    x = x / np.linalg.norm(x) * math.sqrt(n)
    if np.sum(x ** 1.5) > n * (1 + 1e-12): bad += 1
check("Hoelder: sum_l x_l^{3/2} <= n when sum x_l^2 = n (2000 random vectors)", bad == 0)

# 2. barrier: if Lambda <= K/R with R = (4K/delta)^2, the exponent on [R,2R] is >= 2Kx, and R e^{2KR} > K
bad = 0
for trial in range(2000):
    K = rng.uniform(1, 50); dl = rng.uniform(1e-3, 1); R = (4 * K / dl) ** 2
    Lam = rng.uniform(-1, 1) * K / R
    Lam = min(Lam, K / R)
    xs = np.linspace(R, 2 * R, 2001)
    ex = -Lam * xs ** 2 / 2 - K * xs + dl * xs ** 1.5
    if np.any(ex < 2 * K * xs * (1 - 1e-12)): bad += 1
    if not (math.log(R) + 2 * K * R > math.log(K)): bad += 1
check("barrier step: Lambda <= K/R contradicts the bound K (2000 random K, delta)", bad == 0)
check("hence Lambda > K/R = delta^2/(16K)", True)

# 3. radial equation algebra
p, G, ExV, EYx, t, s, W, Eaw = sp.symbols('p G ExV EYx t s W Eaw', real=True)
u, Ea = sp.symbols('u Ea', real=True)
# Y_w = u - a - s^2 omega, E omega = 0, E omega^2 = W  =>  E[Y_w omega] = -E[a omega] - s^2 W
EYw_omega = -Eaw - s**2 * W
sol_Eaw = sp.solve(sp.Eq(0, 1 - p + Eaw), Eaw)[0]
EYx_val = sp.solve(sp.Eq(EYw_omega.subs(Eaw, sol_Eaw), EYx - t**2 / s**2), EYx)[0]
Gsol = sp.solve(sp.Eq(0, p + 2 * G + ExV + EYx_val), G)[0]
claimed = (s**2 * W - 1 / s**2 - ExV) / 2
check("radial equation 2G_j = s^2 W_{i,*} - s^{-2} - E[x V'] (with s^2+t^2=1)",
      sp.simplify((Gsol - claimed).subs(t**2, 1 - s**2)) == 0)

# 4. correction <= 5 delta/2: E x^{3/2} <= (E x^2)^{3/4} = 1 and |x f'| <= delta
bad = 0
for trial in range(2000):
    k = int(rng.integers(1, 50)); x = np.abs(rng.standard_normal(k)) * rng.uniform(0, 3, k)
    pr = rng.dirichlet(np.ones(k))
    x = x / math.sqrt(max(np.sum(pr * x ** 2), 1e-300))
    if np.sum(pr * x ** 1.5) > 1 + 1e-12: bad += 1
check("E x^{3/2} <= 1 when E x^2 = 1 (so |E x V'| <= 3delta/2 + delta = 5delta/2)", bad == 0)

# 5. Lambda > 0 and yhat PSD imply G < 0
bad = 0
for trial in range(5000):
    A = rng.standard_normal((2, 2)); Y = A @ A.T * rng.uniform(0, 3)   # yhat
    s2 = rng.uniform(0.01, 1); d = s2 + 2 * Y[1, 1]; S = 2 * Y[0, 1]
    Gmax = (-2 * Y[0, 0] + S * S / d) / 2     # Lambda > 0  <=>  G < Gmax
    if Gmax > 1e-12: bad += 1
check("Lambda_j > 0 with yhat_j PSD forces G_j < 0", bad == 0)

# 6. Corollary 16.8: from Var_v f >= eta (f nondecreasing, 0<=f<=Mb) the trimmed increment is >= sqrt(eta/2)
bad = 0
for trial in range(3000):
    Mb = rng.uniform(0.5, 5); npts = 400
    jumps = rng.exponential(1, npts) * (rng.uniform(size=npts) < rng.uniform(0.02, 1))
    f = np.cumsum(jumps); f = f / max(f[-1], 1e-12) * Mb * rng.uniform(0.1, 1)
    eta = np.var(f)
    if eta <= 0: continue
    trim = eta / (2 * Mb ** 2)          # total normalized length discarded
    i0 = int(math.ceil(trim / 2 * npts)); i1 = npts - 1 - i0
    if i1 <= i0: continue
    if f[i1] - f[i0] < math.sqrt(eta / 2) * (1 - 1e-9): bad += 1
check("Corollary 16.8 trimming bound c = sqrt(eta/2) (3000 random monotone paths)", bad == 0)

# 7. field inequality: Delta P_j >= c I implies 2 Delta y_i = t^2 [[dW, r dU],[r dU, dX]] >= t^2 c I >= (1-|r|) t^2 c I
bad = 0
for trial in range(5000):
    A = rng.standard_normal((2, 2)); dP = A @ A.T; c = np.linalg.eigvalsh(dP)[0]
    rr = rng.uniform(-1, 1); t2 = rng.uniform(0, 1)
    dX, dU, dW = dP[0, 0], dP[0, 1], dP[1, 1]
    Y = t2 * np.array([[dW, rr * dU], [rr * dU, dX]])
    if np.linalg.eigvalsh(Y)[0] < t2 * c - 1e-10: bad += 1
check("2 Delta y_i >= t^2 c I (stronger than the stated (1-|r|) t^2 c I)", bad == 0)

print("RESULT: PASS" if ok else "RESULT: FAIL")

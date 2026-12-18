"""Elementary inequalities used in Corollary 2.2, Section 3.1, Theorem 3.1, Corollary 3.2 and Lemma 4.1.

Checks: the covariance sandwich of Section 3.1 and the sampling-without-replacement variance, order
statistics and the inequalities of Lemma 4.1 in exact rational arithmetic; the conditional Jensen chain on a
toy (quadrature); the density-to-tail bound, the Gaussian tail and net reduction (simulation), the chi-square box
probability, the balancing and multiplier constants and the rotation entropy of the proof of Theorem 3.1; the mean
of the new inactivity test in Corollary 3.2; the small-n Taylor bound in the proof of Corollary 2.2.
Does not check: any limit; the floating, quadrature and simulation parts are tests on finite ranges, not proofs.

Usage: python3 -I -B elementary.py   (run without -O: the checks are assertions)
"""
import math, random, sys
from fractions import Fraction as Fr
import numpy as np
from scipy import stats, special, integrate

random.seed(20261218)
rng = np.random.default_rng(20261218)
ok_all = True
def report(name, ok, detail=""):
    global ok_all
    ok_all = ok_all and ok
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))

# 1. Section 3.1 covariance sandwich, exact rationals.
#    signal (tA,tB) with t^2 = 1-s^2, signal corr r = r0/t^2  ->  covariance t^2 C_r = C_{r0} - s^2 I
#    z^2 = s^2/(1-|r0|):  0 <= s^2 I <= z^2 C_{r0}  and (1-z^2) C_{r0} >= 0 when z<1.
def psd2(a, b, c):  # [[a,b],[b,c]]
    return a >= 0 and c >= 0 and a * c - b * b >= 0
bad = 0; cnt = 0
for num in range(-19, 20):
    if num == 0:
        continue
    r0 = Fr(num, 20)
    for sn in range(1, 40):
        s2 = Fr(sn, 400)
        t2 = 1 - s2
        if not t2 > abs(r0):
            continue
        z2 = s2 / (1 - abs(r0))
        if not z2 < 1:
            continue
        cnt += 1
        r = r0 / t2
        if not abs(r) < 1: bad += 1
        # t^2 C_r entries vs C_{r0} - s^2 I
        if t2 * 1 != 1 - s2 or t2 * r != r0: bad += 1
        # z^2 C_{r0} - s^2 I psd
        if not psd2(z2 - s2, z2 * r0, z2 - s2): bad += 1
        if not psd2(1 - z2, (1 - z2) * r0, 1 - z2): bad += 1
        # the three pieces sum to C_{r0}
        if (1 - z2) + (z2 - s2) + s2 != 1 or (1 - z2) * r0 + z2 * r0 + 0 != r0: bad += 1
report("3.1 covariance sandwich (exact, %d rational cases)" % cnt, bad == 0)

# 2. Conditional Jensen chain b_D <= B_D <= (D theta)^{-1} log E N_z^theta, toy:
#    N = f(X1+X2+X3), X_i independent Gaussians; check E N^th <= E (E[N|X1,X2])^th <= E (E[N|X1])^th.
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(60)
gh_w = gh_w / gh_w.sum()
def toyN(v):
    return np.exp(1.3 * np.sin(2 * v) + 0.4 * v)
ok = True
for v1, v2, v3 in [(0.5, 0.3, 0.2), (0.9, 0.05, 0.05), (0.2, 0.2, 0.6)]:
    for th in [0.1, 0.5, 0.9]:
        X1 = np.sqrt(v1) * gh_x[:, None, None]; X2 = np.sqrt(v2) * gh_x[None, :, None]; X3 = np.sqrt(v3) * gh_x[None, None, :]
        W = gh_w[:, None, None] * gh_w[None, :, None] * gh_w[None, None, :]
        N = toyN(X1 + X2 + X3)
        e1 = (W * N ** th).sum()
        Y = (N * gh_w[None, None, :]).sum(axis=2)          # E[N | X1, X2]
        e2 = ((gh_w[:, None] * gh_w[None, :]) * Y ** th).sum()
        Nz = (Y * gh_w[None, :]).sum(axis=1)               # E[N | X1]
        e3 = (gh_w * Nz ** th).sum()
        ok = ok and (e1 <= e2 * (1 + 1e-12)) and (e2 <= e3 * (1 + 1e-12))
report("3.1 conditional Jensen chain on a toy (quadrature)", ok)

# 3. Density-to-tail and derivative bounds behind Theorem 3.1:
#    log phi_s(u-z) - log Phi((u-z)/s) <= C(1+|z|);  |d/dz log Phi((u-z)/s)| <= C(1+|z|), |u|<=T.
ok = True; worst = 0.0
for s in [0.05, 0.3, 0.7, 0.95]:
    for T in [1.0, 6.0]:
        u = np.linspace(-T, T, 81)[:, None]
        z = np.linspace(-200, 200, 8001)[None, :]
        x = u - z
        lphi = -x ** 2 / (2 * s * s) - 0.5 * np.log(2 * np.pi * s * s)
        lPhi = special.log_ndtr(x / s)
        q = (lphi - lPhi) / (1 + np.abs(z))
        mills = np.exp(stats.norm.logpdf(x / s) - lPhi) / s
        q2 = mills / (1 + np.abs(z))
        # the constant may depend on s and T (as the text allows: "C(1+|z|)" at fixed s, T);
        # test: bounded, and no growth between |z|<=100 and 100<|z|<=200
        inner = np.abs(z[0]) <= 100
        g1 = max(q[:, inner].max(), q2[:, inner].max()); g2 = max(q[:, ~inner].max(), q2[:, ~inner].max())
        worst = max(worst, s * s * max(g1, g2) / (1 + T))
        ok = ok and np.isfinite(q).all() and np.isfinite(q2).all() and g2 <= g1 * 1.01
report("3.1 density-to-tail C(1+|z|) bound (grid, |z|<=200)", ok, "max of s^2*C/(1+T) = %.3g" % worst)

# 4. Net bound: P(N(0,1/D) > R/2) <= exp(-D R^2/8); 1/4-net reduction ||M|| <= 2 max_{net} u'Mv
#    (deterministic: (u0-u)'Mv0 + u'M(v0-v) <= ||M||/2). Check the tail inequality numerically.
ok = True
for D in [1, 5, 50, 500]:
    for R in [0.5, 1, 3, 10]:
        p = stats.norm.sf(R / 2 * math.sqrt(D))
        ok = ok and p <= math.exp(-D * R * R / 8) + 1e-300
report("3.1 Gaussian tail e^{-DR^2/8}", ok)
# simulation of the net reduction on random matrices (test only)
ok = True
for _ in range(200):
    d = 3
    M = rng.standard_normal((d, d))
    U, S, Vt = np.linalg.svd(M)
    u0, v0 = U[:, 0], Vt[0]
    # unit net points u, v within distance 1/4 of u0, v0 (rejection sampling):
    def near(c):
        while True:
            p = c + rng.standard_normal(d) * 0.15
            p = p / np.linalg.norm(p)
            if np.linalg.norm(p - c) <= 0.25:
                return p
    u = near(u0); v = near(v0)
    ok = ok and (u @ M @ v >= S[0] / 2 - 1e-12)
report("3.1 net reduction inequality (simulation)", ok)

# 5. chi-square box: P(chi2_k in [k,k+1]) >= c/sqrt(k), k=1..20000
ks = np.arange(1, 20001)
P = stats.chi2.cdf(ks + 1, ks) - stats.chi2.cdf(ks, ks)
c = (P * np.sqrt(ks)).min()
report("3.1 chi-square box probability >= c/sqrt(k)", c > 0.1, "c = %.4f (k<=20000)" % c)

# 6. balanced supports: -log( C(n,k)^m / C(mn,mk) ) <= C m log(2n); multiplier ratio O(m log 2n)
def lC(a, b):
    return special.gammaln(a + 1) - special.gammaln(b + 1) - special.gammaln(a - b + 1)
worst = 0.0; worst2 = 0.0
for n in list(range(1, 60)) + [100, 300, 1000, 5000]:
    for m in [1, 2, 3, 7, 20, 100, 1000]:
        for k in sorted(set([1, max(1, n // 4), max(1, n // 2), n, max(1, n - 1)])):
            v = -(m * lC(n, k) - lC(m * n, m * k)) / (m * math.log(2 * n))
            worst = max(worst, v)
            K = m * k
            lcK = math.log(K) + (K - 1) * math.log(math.pi / 2)
            lck = m * (math.log(k) + (k - 1) * math.log(math.pi / 2))
            worst2 = max(worst2, abs(lcK - lck) / (m * math.log(2 * n)))
report("3.1 balancing probability e^{-C m log 2n}", worst < 5, "max C = %.3f" % worst)
report("3.1 multiplier ratio c_{mk}/c_k^m = e^{O(m log 2n)}", worst2 < 5, "max C = %.3f" % worst2)

# 7. rotation entropy, normalized: [2 log C(D,h) + 2h log(1+2/eps) + 2h theta log 2]/(D theta), h=ceil(D/sqrt n)
ok = True; vals = []
for th in [0.05, 0.5]:
    for n in [10 ** 4, 10 ** 6, 10 ** 8, 10 ** 10]:
        for m in [1, 10, 1000]:
            D = m * n; h = math.ceil(D / math.sqrt(n)); eps = n ** -0.25
            loss = (2 * lC(D, h) + 2 * h * math.log(1 + 2 / eps) + 2 * h * th * math.log(2)) / (D * th)
            vals.append((th, n, m, loss * n ** 0.25))
for th in [0.05, 0.5]:
    seq = [v[3] for v in vals if v[0] == th and v[2] == 10]
    ok = ok and all(seq[i + 1] <= seq[i] for i in range(len(seq) - 1))
report("3.1 rotation entropy is O(n^{-1/4}) (ratio decreasing in n)", ok,
       "ratio*n^{1/4} at n=1e4, theta=0.05: %.2f" % [v[3] for v in vals if v[0] == 0.05 and v[1] == 10 ** 4 and v[2] == 10][0])

# 8. sampling without replacement: Var(sum of k draws) = k sigma^2 (N-k)/(N-1) <= k * E[y^2]; and
#    |x-c| <= |x^2-c^2|/c for x>=0, c>0
ok = True
for _ in range(300):
    N = random.randint(2, 9); k = random.randint(1, N)
    pop = [Fr(random.randint(0, 50), random.randint(1, 9)) for _ in range(N)]
    from itertools import combinations
    sums = [sum(c) for c in combinations(pop, k)]
    mu = sum(sums) / len(sums)
    var = sum((x - mu) ** 2 for x in sums) / len(sums)
    m2 = sum(p * p for p in pop) / N
    ok = ok and var <= k * m2
    x = Fr(random.randint(0, 100), 7); cc = Fr(random.randint(1, 100), 9)
    ok = ok and abs(x - cc) * cc <= abs(x * x - cc * cc)
report("3.1 sampling-without-replacement variance and |x-c|<=|x^2-c^2|/c (exact)", ok)

# 9. order statistics: j smallest of K squares summing to D have sum <= jD/K;
#    (h+1)-th largest entry <= sqrt(D/h); folding || |y| - c1 || <= || y - c1 || for c>0
ok = True
for _ in range(2000):
    K = random.randint(2, 40); D = Fr(random.randint(1, 100))
    raw = [Fr(random.randint(1, 1000)) for _ in range(K)]
    tot = sum(raw); sq = sorted(D * v / tot for v in raw)   # squares sum to D
    j = random.randint(1, K - 1)
    ok = ok and sum(sq[:j]) <= j * D / K
    h = random.randint(1, K - 1)
    big = sorted(sq, reverse=True)
    ok = ok and big[h] * h <= D            # (h+1)-th largest square <= D/h
    y = rng.standard_normal(K); c = abs(rng.standard_normal()) + 1e-3
    ok = ok and np.linalg.norm(np.abs(y) - c) <= np.linalg.norm(y - c) + 1e-12
report("3.1 order statistics and folding (exact/random)", ok)

# 10. Corollary 3.2: E Phi((u - z)/s) = Phi(u) when z ~ N(0,t^2), s^2+t^2=1
ok = True
for s in [0.1, 0.5, 0.9]:
    t = math.sqrt(1 - s * s)
    for u in [-4, -1, 0, 2.5]:
        val = integrate.quad(lambda z: stats.norm.cdf((u - z) / s) * stats.norm.pdf(z / t) / t, -40, 40, limit=400)[0]
        ok = ok and abs(val - stats.norm.cdf(u)) < 1e-9
report("3.2 new inactivity test has mean Phi(u) >= Phi(-T)", ok)

# 11. Corollary 2.2 small n: for X in [0, n log 4], (n tau)^{-1} log E e^{tau X} - EX/n <= tau n (log 4)^2/8
ok = True
for _ in range(3000):
    n = random.randint(1, 30); tau = 10 ** random.uniform(-4, 0)
    pts = np.array([random.uniform(0, n * math.log(4)) for _ in range(random.randint(1, 6))])
    w = np.array([random.random() for _ in pts]); w = w / w.sum()
    lhs = (np.log((w * np.exp(tau * pts)).sum()) / (n * tau)) - (w * pts).sum() / n
    ok = ok and lhs >= -1e-12 and lhs <= tau * n * math.log(4) ** 2 / 8 + 1e-12
report("2.2 small-n Taylor (Hoeffding) bound, tilted variance <= (n log4)^2/4", ok)

# 12. Lemma 4.1 algebra: |R|<=sqrt(AB), |r|<=1  =>  A + rR >= -r^2 B/4 and A+B+2rR >= 0 (exact)
ok = True
for _ in range(20000):
    A = Fr(random.randint(0, 400), random.randint(1, 20)); B = Fr(random.randint(0, 400), random.randint(1, 20))
    r = Fr(random.randint(-100, 100), 100)
    # R with R^2 <= AB
    lim = math.isqrt(int(A * B * 10000)) if A * B > 0 else 0
    R = Fr(random.randint(-lim, lim), 100)
    if R * R > A * B:
        continue
    ok = ok and (A + r * R >= -r * r * B / 4) and (A + B + 2 * r * R >= 0)
report("4.1 A+rR >= -r^2B/4 and A+B+2rR >= 0 (exact)", ok)

print("RESULT: PASS" if ok_all else "RESULT: FAIL")

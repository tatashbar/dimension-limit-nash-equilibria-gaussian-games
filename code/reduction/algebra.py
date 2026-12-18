"""Matrix algebra used in (4), (7), (8), (9) and Theorem 4.3.

Checks: self-adjointness of the map A of (2), positivity of the map L, the terminal trace identity behind
(4), the tensor identities behind (7) and the terminal correction of (9) in exact
rational arithmetic; the covariance inequality ||Cov(U,X)||_F^2 <= ||Cov U||_op tr Cov X and the eigenvalue step
behind (7) on random matrices (a test).
Does not check: the probabilistic limits of Section 4.

Usage: python3 -I -B algebra.py   (run without -O: the checks are assertions)
"""
import random
from fractions import Fraction as Fr
import numpy as np

random.seed(7); rng = np.random.default_rng(7)
ok_all = True
def report(name, ok, detail=""):
    global ok_all
    ok_all = ok_all and bool(ok)
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))

def L(R, r):  # calL(R) = [[R22, r R12],[r R12, R11]]
    return [[R[1][1], r * R[0][1]], [r * R[0][1], R[0][0]]]
def tr_prod(A, B):
    return sum(A[i][j] * B[j][i] for i in range(2) for j in range(2))
def rf():
    return Fr(random.randint(-60, 60), random.randint(1, 12))

# 1. tr(X L(Y)) = tr(Y L(X)) (symmetric X, Y): A is self-adjoint for the trace pairing
ok = True
for _ in range(3000):
    a, b, c, d, e, f, r = rf(), rf(), rf(), rf(), rf(), rf(), rf()
    X = [[a, b], [b, c]]; Y = [[d, e], [e, f]]
    ok = ok and tr_prod(X, L(Y, r)) == tr_prod(Y, L(X, r))
report("trace pairing symmetric under calL (self-adjointness of A)", ok)

# 2. calL preserves the psd order for |r| <= 1 (exact on psd rational matrices)
ok = True
for _ in range(3000):
    # psd: G G^T with rational G
    g = [[rf(), rf()], [rf(), rf()]]
    R = [[g[0][0] ** 2 + g[0][1] ** 2, g[0][0] * g[1][0] + g[0][1] * g[1][1]],
         [g[0][0] * g[1][0] + g[0][1] * g[1][1], g[1][0] ** 2 + g[1][1] ** 2]]
    r = Fr(random.randint(-100, 100), 100)
    M = L(R, r)
    ok = ok and M[0][0] >= 0 and M[1][1] >= 0 and M[0][0] * M[1][1] - M[0][1] ** 2 >= 0
report("calL maps psd to psd for |r|<=1 (exact)", ok)

# 3. terminal trace in (4): with Q_i = n^{-1} sum p p^T - s^{-2} E22 per configuration,
#    tr(Q1 L(Q2)) = n^{-2} sum_{a,b} [w1a^2 x2b^2 + x1a^2 w2b^2 + 2 r w1a x1a x2b w2b - (x2b^2 + x1a^2)/s^2]
ok = True
for _ in range(500):
    n = random.randint(1, 4); s2 = Fr(random.randint(1, 9), 10); r = rf()
    x1 = [rf() for _ in range(n)]; w1 = [rf() for _ in range(n)]
    x2 = [rf() for _ in range(n)]; w2 = [rf() for _ in range(n)]
    def Q(x, w):
        return [[sum(v * v for v in x) / n, sum(x[i] * w[i] for i in range(n)) / n],
                [sum(x[i] * w[i] for i in range(n)) / n, sum(v * v for v in w) / n - 1 / s2]]
    lhs = tr_prod(Q(x1, w1), L(Q(x2, w2), r))
    rhs = sum(w1[a] ** 2 * x2[b] ** 2 + x1[a] ** 2 * w2[b] ** 2 + 2 * r * w1[a] * x1[a] * x2[b] * w2[b]
              - (x2[b] ** 2 + x1[a] ** 2) / s2 for a in range(n) for b in range(n)) / n ** 2
    ok = ok and lhs == rhs
report("(4) terminal trace equals the Gaussian second-derivative sum (exact)", ok)

# 4. tensor of conditional means: ||m_w (x) m_x||_F^2 / n^2 = (|m_w|^2/n)(|m_x|^2/n), cross term = U1 U2
ok = True
for _ in range(500):
    n = random.randint(1, 5)
    mw1 = [rf() for _ in range(n)]; mx2 = [rf() for _ in range(n)]; mx1 = [rf() for _ in range(n)]; mw2 = [rf() for _ in range(n)]
    D1 = [[mw1[a] * mx2[b] / n for b in range(n)] for a in range(n)]
    D2 = [[mx1[a] * mw2[b] / n for b in range(n)] for a in range(n)]
    f1 = sum(D1[a][b] ** 2 for a in range(n) for b in range(n))
    cr = sum(D1[a][b] * D2[a][b] for a in range(n) for b in range(n))
    S1 = sum(v * v for v in mw1) / n; X2 = sum(v * v for v in mx2) / n
    U1 = sum(mw1[a] * mx1[a] for a in range(n)) / n; U2 = sum(mx2[b] * mw2[b] for b in range(n)) / n
    ok = ok and f1 == S1 * X2 and cr == U1 * U2
report("(7) conditional-mean tensors reproduce tr(Q_{1,l}L(Q_{2,l})) (exact)", ok)

# 5. ||Cov(U,X)||_F^2 <= ||Cov(U)||_op * tr Cov(X)  (random joint covariances)
ok = True
for _ in range(3000):
    p, q = random.randint(1, 5), random.randint(1, 5)
    G = rng.standard_normal((p + q, p + q + random.randint(0, 3)))
    S = G @ G.T
    Cuu = S[:p, :p]; Cux = S[:p, p:]; Cxx = S[p:, p:]
    ok = ok and np.sum(Cux ** 2) <= np.linalg.eigvalsh(Cuu).max() * np.trace(Cxx) * (1 + 1e-10)
report("(7) ||Cov(U,X)||_F^2 <= ||Cov U||_op tr Cov X (random)", ok)

# 6. Section 4.4 eigenvalue step: for symmetric H with (BB^T)^{-1} + b H > 0, b in (0,1],
#    lambda_max(H) <= 2 tr[H((BB^T)^{-1}+bH)^{-1}H] + C_k, C_k = ||(BB^T)^{-1}||_op
ok = True; worst = -np.inf
for _ in range(5000):
    d = random.randint(1, 4)
    Bm = rng.standard_normal((d, d)) + 2 * np.eye(d)
    Minv = np.linalg.inv(Bm @ Bm.T); Ck = np.linalg.eigvalsh(Minv).max()
    Hm = rng.standard_normal((d, d)) * 3; Hm = (Hm + Hm.T) / 2
    bb = random.uniform(0.05, 1)
    Mm = Minv + bb * Hm
    if np.linalg.eigvalsh(Mm).min() <= 1e-9:
        continue
    X = np.trace(Hm @ np.linalg.inv(Mm) @ Hm)
    hmax = np.linalg.eigvalsh(Hm).max()
    worst = max(worst, hmax - (2 * X + Ck))
    ok = ok and hmax <= 2 * X + Ck + 1e-9
report("Section 4.4: lambda_max(H) <= 2 tr[H M^{-1} H] + C_k (random)", ok, "max excess %.2e" % worst)

# 7. (9): terminal increment of A P^0 after adding t^2/(2 s^2) to the terminal xx coordinate is
#    (t^2/2) calL(E pp^T - lim E m m^T) >= 0. Exact check of the algebra: for psd C = Epp^T - Emm^T,
#    (t^2/2)[calL(Epp^T - s^{-2}E22) + s^{-2} E11 - calL(Emm^T)] = (t^2/2) calL(C).
ok = True
for _ in range(2000):
    s2 = Fr(random.randint(1, 9), 10); r = Fr(random.randint(-100, 100), 100); t2 = 1 - s2
    a, b, c = rf(), rf(), rf(); d, e, f = rf(), rf(), rf()
    Epp = [[a * a + 1, a * b], [a * b, b * b + c * c + 1]]
    Emm = [[d * d, d * e], [d * e, e * e]]
    lhs_ = L([[Epp[0][0], Epp[0][1]], [Epp[1][0], Epp[1][1] - 1 / s2]], r)
    lhs_[0][0] += 1 / s2
    Lm = L(Emm, r)
    diff = [[t2 / 2 * (lhs_[i][j] - Lm[i][j]) for j in range(2)] for i in range(2)]
    C = [[Epp[i][j] - Emm[i][j] for j in range(2)] for i in range(2)]
    tgt = [[t2 / 2 * v for v in row] for row in L(C, r)]
    ok = ok and diff == tgt
report("(9) terminal correction t^2/(2s^2) restores calL(Cov) (exact)", ok)

print("RESULT: PASS" if ok_all else "RESULT: FAIL")

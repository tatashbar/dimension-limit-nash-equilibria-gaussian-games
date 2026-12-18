"""The algebraic steps of Corollary 15.5, Proposition 15.7 and Theorem 15.1 (exact rational arithmetic and sympy).
Does not check: the analytic estimates.

Usage: python3 -I -B mixture_algebra.py   (run without -O: the checks are assertions)
"""
from fractions import Fraction as Fr
import random
import numpy as np
import sympy as sp

random.seed(18122026)
ok = True
out = []


def rnd(lo, hi, den=97):
    return Fr(random.randint(int(lo * den), int(hi * den)), den)


# ---------- A ----------
K = 4
h = sp.Rational(2, 5)                     # h = 1 - theta
a, t, r, Nj, m, z, Ti, Tj, ell1, ellx = sp.symbols('a t r N_j m z T_i T_j ell1 ellx', real=True)
X = sp.symbols('X0:%d' % K, real=True)    # X_j on the K cuts
Uj = sp.symbols('Uj0:%d' % K, real=True)
Ui = sp.symbols('Ui0:%d' % K, real=True)
Xi = sp.symbols('Xi0:%d' % K, real=True)
Ni = sp.symbols('N_i', real=True)
avg = lambda f: sum(f) / K
d = 1 / (a * t ** 2)
# general terminal identity divided by t^2 (h-test):
#   (d + N_j) Q_{h om,*} + r <h,x_i> T_j = <h,ell>/(a t^2) + h * avg( X_j Q_{h om}(v) + r Q_{hx}(v) U_j(v) )
# h = 1: Q_{1 om}(v) = z at every cut, Q_{1x}(v) = m, <1,x_i> = m
lhs12 = (d + Nj) * z + r * m * Tj - ell1 / (a * t ** 2) - h * avg([X[k] * z + r * m * Uj[k] for k in range(K)])
q = avg(X); u = avg(Uj)
k12 = d + Nj - h * q
form12 = m * (k12 * (z / m) + r * (Tj - h * u) - ell1 / (m * a * t ** 2))
A_ok = sp.simplify(lhs12 - form12) == 0
# h = x_i: Q_{x om,*} = T_i, <x_i,x_i> = N_i, Q_{x om}(v) = U_i(v), Q_{xx}(v) = X_i(v)
lhs14 = (d + Nj) * Ti + r * Ni * Tj - ellx / (a * t ** 2) - h * avg([X[k] * Ui[k] + r * Xi[k] * Uj[k] for k in range(K)])
form14 = (1 / (a * t ** 2) + Nj) * Ti + r * Ni * Tj - (ellx / (a * t ** 2) + h * avg([Ui[k] * X[k] + r * Xi[k] * Uj[k] for k in range(K)]))
A_ok &= sp.simplify(lhs14 - form14) == 0
out.append(f"A. (59),(60) from the terminal identity: {'PASS' if A_ok else 'FAIL'}")
ok &= A_ok

# ---------- B ----------
L1, L2, m1, m2, z1, z2, a1, a2 = sp.symbols('L1 L2 m1 m2 z1 z2 a1 a2', positive=True)
Wst = sp.symbols('Wst1 Wst2')
# upper profile values (+) and a 2-point lower law (atoms 0,1 with probabilities p, 1-p)
pp = sp.Rational(1, 3)
def sym(name):
    return sp.symbols(name + '_p ' + name + '_0 ' + name + '_1')
w1, w2, T1, T2, u1, u2 = (sym(s) for s in ('w1', 'w2', 'T1', 'T2', 'u1', 'u2'))
zz1, zz2 = sym('z1'), sym('z2')
E = lambda f: pp * f[1] + (1 - pp) * f[2]
def der(prof, i):   # the translation derivative of Lemma 15.6 for direction m_i, prof index 0 = upper, 1,2 = lower atoms
    if i == 1:
        RW = Wst[1] - h * w2[prof]; RU = T2[prof] - h * u2[prof]; return t ** 2 * (m1 * (RW - a2) + r * zz1[prof] * RU)
    RW = Wst[0] - h * w1[prof]; RU = T1[prof] - h * u1[prof]; return t ** 2 * (m2 * (RW - a1) + r * zz2[prof] * RU)
def joint(prof):
    return (L1 / m1) * der(prof, 1) + (L2 / m2) * der(prof, 2)
Djoint = joint(0) - E([None, joint(1), joint(2)])
eta1 = [zz1[k] / m1 for k in range(3)]; eta2 = [zz2[k] / m2 for k in range(3)]
RU1 = [T1[k] - h * u1[k] for k in range(3)]; RU2 = [T2[k] - h * u2[k] for k in range(3)]
Dw1 = w1[0] - E(w1); Dw2 = w2[0] - E(w2)
Dprod12 = eta1[0] * RU2[0] - E([None, eta1[1] * RU2[1], eta1[2] * RU2[2]])
Dprod21 = eta2[0] * RU1[0] - E([None, eta2[1] * RU1[1], eta2[2] * RU1[2]])
target = -t ** 2 * h * (L1 * (Dw2 - (r / h) * Dprod12) + L2 * (Dw1 - (r / h) * Dprod21))
B_ok = sp.simplify(sp.expand(Djoint - target)) == 0
out.append(f"B. joint translation derivative = -t^2 h sum_i L_i(Dw_j - (r/h)D(eta_i RU_j)): {'PASS' if B_ok else 'FAIL'}")
ok &= B_ok

# ---------- C ----------
C_ok = True
for trial in range(400):
    hh = rnd(0.1, 0.9)
    rr = rnd(-0.9, 0.9)
    if rr == 0:
        continue
    dd = rnd(0.2, 3); Nj_ = rnd(1, 9); cc = rnd(-2, 2); Tj = rnd(-3, 3)
    # lower atoms
    probs = [Fr(1, 6), Fr(1, 3), Fr(1, 2)]
    qs = [rnd(0.5, 1) * Nj_ for _ in range(3)]
    etas = [rnd(-1, 1) for _ in range(3)]
    e = sum(p * x for p, x in zip(probs, etas))            # D eta = 0: upper eta = E eta^-
    qplus = rnd(0.5, 1) * Nj_
    def u_from(qv, et):    # solve (59): k eta + r(T_j - h u_j) = c
        kv = dd + Nj_ - hh * qv
        return (Tj - (cc - kv * et) / rr) / hh, kv
    up, kp = u_from(qplus, e)
    lows = [u_from(qs[k], etas[k]) for k in range(3)]
    Eu = sum(p * l[0] for p, l in zip(probs, lows)); Ek = sum(p * l[1] for p, l in zip(probs, lows))
    Eq = sum(p * x for p, x in zip(probs, qs))
    A_j = qplus - Eq
    cov = lambda f, g: sum(p * f[k] * g[k] for k, p in enumerate(probs)) - sum(p * f[k] for k, p in enumerate(probs)) * sum(p * g[k] for k, p in enumerate(probs))
    ks = [l[1] for l in lows]
    lhs1 = rr * (up - Eu)
    rhs1 = -e * A_j - cov(ks, etas) / hh
    RUp = Tj - hh * up
    RUl = [Tj - hh * l[0] for l in lows]
    lhs2 = (rr / hh) * (e * RUp - sum(p * etas[k] * RUl[k] for k, p in enumerate(probs)))
    var_eta = cov(etas, etas)
    rhs2 = e * e * A_j + (Ek / hh) * var_eta + cov(ks, [x * x for x in etas]) / hh
    C_ok &= (lhs1 == rhs1) and (lhs2 == rhs2)
out.append(f"C. exact expansions of (59) between upper and lower law (400 exact cases): {'PASS' if C_ok else 'FAIL'}")
ok &= C_ok

# ---------- D ----------
D_ok = True
for trial in range(2000):
    Xv = rnd(0, 5); Wv = rnd(0, 5)
    lim = Xv * Wv
    Uv = rnd(-1, 1) * Fr(int(float(lim) ** 0.5 * 97), 97)
    if Uv * Uv > lim:
        continue
    ev = rnd(-3, 3)
    D_ok &= (Uv - ev * Xv) ** 2 <= Xv * (Wv - 2 * ev * Uv + ev * ev * Xv)
for rr in [Fr(k, 20) for k in range(-19, 20)]:
    Mx = np.array([[1.0, -float(rr)], [-float(rr), 1.0]])
    D_ok &= abs(np.linalg.norm(np.linalg.inv(Mx), 2) - 1 / (1 - abs(float(rr)))) < 1e-12
    # terminal system of (60): [[d_i+N_j, r N_i],[r N_j, d_j+N_i]] det >= (1-r^2) prod diag
    for _ in range(20):
        d1, d2, N1, N2 = (rnd(0, 4) for _ in range(4))
        N1 += 1; N2 += 1
        det = (d1 + N2) * (d2 + N1) - rr * rr * N1 * N2
        D_ok &= det >= (1 - rr * rr) * (d1 + N2) * (d2 + N1)
out.append(f"D. Gram residual inequality, 2x2 inverse norm, terminal determinant bound: {'PASS' if D_ok else 'FAIL'}")
ok &= D_ok

# ---------- E ----------
E_ok = True
for trial in range(300):
    nblk = random.randint(2, 5); mrep = random.randint(1, 4); Dd = nblk * mrep
    base = [rnd(0, 2) for _ in range(nblk)]
    shift = rnd(0, 3)
    xs = [shift + base[(k * 7 + j) % nblk] for j in range(mrep) for k in range(nblk)]
    perm = list(range(Dd)); random.shuffle(perm)
    xt_ = [xs[p] for p in perm]
    Nn = sum(v * v for v in xs) / Dd
    rho = sum(a_ * b_ for a_, b_ in zip(xs, xt_)) / Dd / Nn
    dist2 = sum((a_ - b_) ** 2 for a_, b_ in zip(xs, xt_))
    E_ok &= Nn * (1 - rho * rho) >= dist2 / (2 * Dd)
out.append(f"E. far-pair bound N(1-rho^2) >= |x^s-x^t|^2/(2D) (300 exact cases): {'PASS' if E_ok else 'FAIL'}")
ok &= E_ok

# ---------- F ----------
rs = np.random.default_rng(5)
F_ok = True
for trial in range(300):
    dim = rs.integers(2, 7)
    G = rs.standard_normal((dim, dim)); C0 = G @ G.T + 1e-3 * np.eye(dim)
    Av = np.diag(rs.uniform(0.05, 3, dim)); th = rs.uniform(0.05, 0.95)
    Cov = Av @ np.linalg.inv(np.linalg.inv(C0) + th * Av) @ Av
    F_ok &= np.linalg.eigvalsh(Av / th - Cov).min() > -1e-10
out.append(f"F. fixed-word score covariance <= A/theta (300 random cases): {'PASS' if F_ok else 'FAIL'}")
ok &= F_ok

# ---------- G ----------
beta, tau, hh, rho_ = sp.symbols('beta tau h rho', positive=True)
s1, s2 = 1, sp.Symbol('s2')         # s2 = sgn(r)
qv = sp.Symbol('q', positive=True)
def BUU(lam):   # lower row: U_pre = s_i lam, U_* = s_i tau lam; B = U1* U2* - h U1pre U2pre
    return (s1 * tau * lam) * (s2 * tau * lam) - hh * (s1 * lam) * (s2 * lam)
def BUX(lam, si):  # X_j constant q on prefix, N_j = 1
    return si * tau * lam * 1 - hh * qv * si * lam
DBUU = BUU(0) - (BUU(beta) + BUU(-beta)) / 2
DBUX = BUX(0, s2) - (BUX(beta, s2) + BUX(-beta, s2)) / 2
G_ok = sp.simplify(sp.expand(s2 * DBUU).subs(s2 ** 2, 1) - (hh - tau ** 2) * beta ** 2) == 0
G_ok &= sp.simplify(DBUX) == 0
rr_ = s2 * rho_
DBWX = -rr_ * DBUU
G_ok &= sp.simplify(sp.expand(DBWX - (-rho_ * (hh - tau ** 2) * beta ** 2)).subs(s2 ** 2, 1)) == 0
out.append(f"G. sign identities: {'PASS' if G_ok else 'FAIL'}")
ok &= G_ok

for l in out:
    print(l)
print("RESULT: PASS" if ok else "RESULT: FAIL")

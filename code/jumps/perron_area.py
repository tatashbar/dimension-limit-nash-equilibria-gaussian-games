"""Steps of the proof of Theorem 9.1: the operator calT is self-adjoint, maps psd to psd and is invertible for
r != 0; the left Perron vector and the derivative formula D rho(calT E) = (P:EP)/(P:Bbar P); -1 is an eigenvalue
whenever 1 is; the endpoint argument |D rho| <= C h; the trapezoid bound.
Does not check: the bound for the game's response; finite differences and random matrices, a test only.

Usage: python3 -I -B perron_area.py   (run without -O: the checks are assertions)
"""
import numpy as np
rng = np.random.default_rng(3)
ok = True
def check(name, cond):
    global ok
    print(('PASS ' if cond else 'FAIL ') + name); ok = ok and bool(cond)

# basis of E = pairs of symmetric 2x2 matrices, orthonormal for A:B = tr(A1 B1)+tr(A2 B2)
def basis():
    Bs = []
    for side in range(2):
        for (i, j) in [(0, 0), (1, 1), (0, 1)]:
            X = np.zeros((2, 2, 2))
            if i == j: X[side, i, i] = 1.0
            else: X[side, 0, 1] = X[side, 1, 0] = 1/np.sqrt(2)
            Bs.append(X)
    return Bs
BS = basis()
def vec(X): return np.array([np.sum(X*b) for b in BS])
def mat(v): return sum(c*b for c, b in zip(v, BS))
def Top(X, t2, r):
    Y = np.zeros_like(X)
    for i in range(2):
        o = X[1-i]
        Y[i] = t2/2*np.array([[o[1, 1], r*o[0, 1]], [r*o[0, 1], o[0, 0]]])
    return Y
def opmat(f):
    return np.array([vec(f(b)) for b in BS]).T
for (t2, r) in [(0.36, 0.3), (0.9, -0.7), (0.5, 0.999)]:
    Tm = opmat(lambda X: Top(X, t2, r))
    check('T self-adjoint (t^2=%.2f r=%.3f)' % (t2, r), np.allclose(Tm, Tm.T))
    check('T invertible (r!=0)', abs(np.linalg.det(Tm)) > 1e-12)
    good = True
    for _ in range(200):
        X = np.zeros((2, 2, 2))
        for s in range(2):
            G = rng.normal(size=(2, 2)); X[s] = G@G.T
        Y = Top(X, t2, r)
        good &= all(np.linalg.eigvalsh(Y[s]).min() >= -1e-12 for s in range(2))
    check('T maps psd pairs to psd pairs', good)
Tm0 = opmat(lambda X: Top(X, 0.36, 0.0))
check('T singular at r=0 (why 0<|r| is assumed)', abs(np.linalg.det(Tm0)) < 1e-12)

# (b) Perron derivative formula.  B is built like B(H) = 2E[K[H]K]: per side, a sum of maps
# H -> K H K with symmetric K, which is self-adjoint and cone preserving.  T = T_op B then maps
# each side to the other, so -rho is also an eigenvalue: only the POSITIVE branch is simple.
t2, r = 0.64, 0.4
Tm = opmat(lambda X: Top(X, t2, r))
def randB():
    Ks = [[(lambda G: (G + G.T)/2)(rng.normal(size=(2, 2))) for _ in range(4)] for s in range(2)]
    def Bf(X):
        Y = np.zeros_like(X)
        for s in range(2):
            for K in Ks[s]: Y[s] += 2*K@X[s]@K/4
        return Y
    return opmat(Bf)
maxerr = 0
negpair = True
for trial in range(50):
    Bb = randB()
    check_sa = np.allclose(Bb, Bb.T)
    ev = np.linalg.eigvals(Tm@Bb)
    lam = max(ev.real)
    Bb = Bb/lam                                                   # Perron root of T Bbar is 1
    ev, V = np.linalg.eig(Tm@Bb)
    i = np.argmin(abs(ev - 1)); P = V[:, i].real; P = P/np.sum(mat(P)[0].trace() + mat(P)[1].trace())
    negpair &= np.min(abs(ev + 1)) < 1e-8 and check_sa
    Pm = mat(P)
    if min(np.linalg.eigvalsh(Pm[0]).min(), np.linalg.eigvalsh(Pm[1]).min()) < -1e-10:
        negpair = False
    El = rng.normal(size=(6, 6)); E = (El + El.T)/2              # self-adjoint direction (like B'[P])
    ell = Bb@P
    resid = np.linalg.norm((Tm@Bb).T@ell - ev[i].real*ell)
    formula = (P@E@P)/(P@Bb@P)
    eps = 1e-6
    def rho(Mx):
        e = np.linalg.eigvals(Mx); return e[np.argmax(e.real)].real
    fd = (rho(Tm@Bb + eps*Tm@E) - rho(Tm@Bb - eps*Tm@E))/(2*eps)
    maxerr = max(maxerr, abs(fd - formula), resid)
check('B self-adjoint; P psd; -1 is also an eigenvalue of T Bbar (bipartite sides)', negpair)
check('left eigenvector Bbar P and D rho(T E) = P:EP/P:Bbar P (max err %.2e)' % maxerr, maxerr < 1e-5)

# (c) endpoint argument: Dmax over admissible E given the two endpoint bounds scales like h
Bb = randB(); Bb = Bb/max(np.linalg.eigvals(Tm@Bb).real)
ev, V = np.linalg.eig(Tm@Bb); i = np.argmin(abs(ev - 1)); P = V[:, i].real
El = rng.normal(size=(6, 6)); E1 = (El + El.T)/2
E1 = E1/((P@E1@P)/(P@Bb@P))          # normalized: D rho(T E1) = 1
Ycurv = -Bb                           # O(h^2) term with D rho(T Y) = -1
def rho(Mx):
    e = np.linalg.eigvals(Mx); return e[np.argmax(e.real)].real
ratios = []
for h in [0.1, 0.05, 0.025, 0.0125, 0.00625]:
    # largest alpha with rho(T(Bbar + t alpha E1 + t^2 Y)) <= 1 at both t = +h/2 and t = -h/2
    lo, hi = 0.0, 10.0
    for _ in range(80):
        a = (lo + hi)/2
        okk = all(rho(Tm@(Bb + t*a*E1 + t*t*Ycurv)) <= 1 + 1e-15 for t in (h/2, -h/2))
        if okk: lo = a
        else: hi = a
    ratios.append(lo/h)
print('  admissible size of the linear term / h:', ['%.3f' % v for v in ratios])
check('(c) the admissible first-order term is O(h)', max(ratios)/min(ratios) < 3)

# (d) area = trapezoid error; |a| <= h^3/12 sup|f''|, so f''=O(h) gives O(h^4)
for h in [0.2, 0.1, 0.05]:
    zs = np.linspace(0, h, 20001)
    f = lambda z: np.sin(3*z) + h*z**2     # f'' = -9 sin(3z) + 2h; take f''=O(h) by a shifted test below
    f2 = lambda z: 0.7*h*np.cos(z/h) + z  # f''(z) = -0.7 cos(z/h)/h ... not O(h); use explicit polynomial
    c3 = 1.3*h
    f3 = lambda z: z + 0.2*z**2*0 + c3*z**3/6     # f'' = c3 z = O(h^2) on [0,h]; generic quadratic part below
    f4 = lambda z: z + 0.5*h*z**2 + c3*z**3/6     # f'' = h + c3 z, sup|f''| <= h + c3 h
    integ = np.trapezoid(f4(zs), zs)
    from math import isclose
    exact = h**2/2 + 0.5*h*h**3/3 + c3*h**4/24
    a = exact - h*(f4(0) + f4(h))/2
    bound = h**3/12*(h + c3*h)
    check('h=%.3f: |trapezoid error| %.3e <= h^3/12 sup|f\'\'| %.3e, ratio to h^4 %.3f' % (h, abs(a), bound, abs(a)/h**4), abs(a) <= bound*(1+1e-12))
print('RESULT: PASS' if ok else 'RESULT: FAIL')

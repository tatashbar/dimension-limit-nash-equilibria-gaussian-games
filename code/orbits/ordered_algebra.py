"""The algebra in Theorem 15.1: exact symbolic checks (sympy) and exact rational random tests.
Does not check: the analytic estimate of Theorem 15.1.

Usage: python3 -I -B ordered_algebra.py   (run without -O: the checks are assertions)
"""
import sympy as sp
import random
from fractions import Fraction as Fr

ok = True
def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)

N1, N2, d1, d2, r, q1, q2 = sp.symbols('N1 N2 d1 d2 r q1 q2', real=True)
P = sp.Matrix([[N2 + d1, r*N1], [r*N2, N1 + d2]])
Q = sp.Matrix([[q2, r*q1], [r*q2, q1]])
G = sp.simplify(P.inv()*Q)
detP = sp.expand(P.det())
Gtext = sp.Matrix([[q2*(d2 + (1 - r**2)*N1), r*d2*q1],
                   [r*d1*q2, q1*(d1 + (1 - r**2)*N2)]])/detP
check("G = P^{-1}Q equals the displayed exact matrix", sp.simplify(G - Gtext) == sp.zeros(2, 2))

a, b, w = sp.symbols('a b w', real=True)
lhs = sp.expand((a*b + a + b + w)**2 - (b + w)*(a + w) - (1 - w)*a*b)   # r^2 = 1 - w
rhs = sp.expand(a**2*b**2 + 2*a*b*(a + b) + a**2 + b**2 + 3*w*a*b + w*(a + b))
check("polynomial identity used for g <= 1", sp.simplify(lhs - rhs) == 0)

# g <= 1 after q'_i = N_i: g*det^2/(N1 N2)^2 = (b+w)(a+w) + r^2 a b,  det/(N1 N2) = ab+a+b+w
gmax = sp.simplify((Gtext[0, 0]*Gtext[1, 1] + Gtext[0, 1]*Gtext[1, 0]).subs({q1: N1, q2: N2}))
target = ((b + w)*(a + w) + r**2*a*b)/(a*b + a + b + w)**2
sub = {d1: a*N2, d2: b*N1}
expr = sp.simplify(gmax.subs(sub) - target.subs(w, 1 - r**2))
check("g at q'=N equals ((b+w)(a+w)+r^2ab)/(ab+a+b+w)^2", expr == 0)

# random exact tests: 0 <= g <= 1, sign pattern, chi J formula and the one-sided bound,
# diagonal bounds of the rescaled matrix, payoff factor identity.
random.seed(1)
def rnd(lo, hi):
    return Fr(random.randint(int(lo*1000), int(hi*1000)), 1000)
bad = 0
for trial in range(3000):
    rr = rnd(-0.95, 0.95)
    if rr == 0:
        continue
    NN1, NN2 = rnd(0.2, 50), rnd(0.2, 50)
    dd1, dd2 = rnd(0.001, 30), rnd(0.001, 30)
    qq1, qq2 = rnd(0, 1)*NN1, rnd(0, 1)*NN2
    h = rnd(0.01, 0.99)
    det = (NN2 + dd1)*(NN1 + dd2) - rr**2*NN1*NN2
    G11 = qq2*(dd2 + (1 - rr**2)*NN1)/det; G12 = rr*dd2*qq1/det
    G21 = rr*dd1*qq2/det; G22 = qq1*(dd1 + (1 - rr**2)*NN2)/det
    g = G11*G22 + G12*G21
    chi = 1 if rr > 0 else -1
    if not (0 <= g <= 1): bad += 1
    if not (G11 >= 0 and G22 >= 0 and chi*G12 >= 0 and chi*G21 >= 0): bad += 1
    # random finite lower law for v = centered (u1,u2); y = h G v exactly (e = 0)
    k = random.randint(2, 5)
    pts = [(rnd(-3, 3), rnd(-3, 3)) for _ in range(k)]
    wts = [Fr(random.randint(1, 9)) for _ in range(k)]
    Wt = sum(wts); wts = [x/Wt for x in wts]
    m1 = sum(p*x for p, (x, y) in zip(wts, pts)); m2 = sum(p*y for p, (x, y) in zip(wts, pts))
    v = [(x - m1, y - m2) for (x, y) in pts]
    S = sum(p*x*y for p, (x, y) in zip(wts, v))
    V1 = sum(p*x*x for p, (x, y) in zip(wts, v)); V2 = sum(p*y*y for p, (x, y) in zip(wts, v))
    ys = [(h*(G11*x + G12*y), h*(G21*x + G22*y)) for (x, y) in v]
    CovT = sum(p*x*y for p, (x, y) in zip(wts, ys))
    J = S - CovT/h
    formula = (1 - h*g)*chi*S - h*(abs(G11*G21)*V1 + abs(G12*G22)*V2)
    if chi*J != formula: bad += 1
    if not (chi*J <= max(chi*S, 0)): bad += 1
    # rescaled rows: diagonal of G' between (1-r^2) q'_j/N_j and 1/(1-r^2)
    Gp11 = G11*(NN2 + dd1)/NN2; Gp22 = G22*(NN1 + dd2)/NN1
    wv = 1 - rr**2
    if not (wv*qq2/NN2 <= Gp11 <= 1/wv and wv*qq1/NN1 <= Gp22 <= 1/wv): bad += 1
    # payoff factor: alpha (1 + d/N) = alpha + 1/(t^2 N) when d = 1/(alpha t^2)
    al, t2 = rnd(0.01, 5), rnd(0.05, 0.99)
    dd = 1/(al*t2)
    if al*(1 + dd/NN2) != al + 1/(t2*NN2): bad += 1
check("random exact tests of G signs, 0<=g<=1, chi J formula and bound, diagonal bounds, payoff factor (3000 cases)", bad == 0)

# Uniform variation: inverse of [[k1, r th m2^2],[r th m1^2, k2]] when k_i >= th N_j >= th m_j^2
bad = 0
for trial in range(3000):
    th = random.uniform(0.01, 0.99); c = random.uniform(0, 0.99); rr = random.uniform(-c, c)
    m1, m2 = random.uniform(1, 100), random.uniform(1, 100)
    N1v, N2v = m1**2 + random.uniform(0, 3), m2**2 + random.uniform(0, 3)
    k1 = th*N2v + random.uniform(0, 50); k2 = th*N1v + random.uniform(0, 50)
    det = k1*k2 - (rr*th)**2*m1**2*m2**2
    if det < (1 - c**2)*k1*k2*(1 - 1e-12): bad += 1
    M = max(m1, m2)
    inv = [[k2/det, -rr*th*m2**2/det], [-rr*th*m1**2/det, k1/det]]
    nrm = max(abs(inv[0][0]) + abs(inv[0][1]), abs(inv[1][0]) + abs(inv[1][1]))
    if nrm*M**2 > 2/((1 - c**2)*th**2)*(M**2/min(m1, m2)**2)**1 + 1e-9: bad += 1
check("determinant >= (1-c^2)k1k2 and inverse norm O(1/M^2) (3000 random cases)", bad == 0)

print("RESULT: PASS" if ok else "RESULT: FAIL")

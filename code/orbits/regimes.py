"""The comparison of the condition of Theorem 17.1 with two other curvature conditions, (1-theta) c < s^2 and
c(h rho^2/s^2 + h^2 rho^2/(theta s^2) + h^2 rho^2 t^2/s^4) < 1: exact symbolic facts and exact rational sampling
(squared comparisons only, so no floating point decides an inequality).
Does not check: anything beyond these algebraic comparisons.

Usage: python3 -I -B regimes.py   (run without -O: the checks are assertions)
"""
import sympy as sp
from fractions import Fraction as F
import random

ok = True
th, q, w, n, c = sp.symbols('theta q w n c', positive=True)
h = 1 - th
Phi = (sp.sqrt(th**2 + 4*h*(1 - q**2)) - th) / 2
R = (sp.sqrt(th**2 * w**2 + 4*h*n*(2*w - n)) - th*w) / 2

# 1. Phi(0) = h
v = sp.simplify(Phi.subs(q, 0))
print("Phi_theta(0) =", v, "(theta<1)")
chk = sp.simplify(sp.expand(th**2 + 4*h) - (2 - th)**2)
print("theta^2+4h-(2-theta)^2 =", chk, "-> Phi(0) = (2-theta-theta)/2 = h")
ok &= chk == 0
# 2. R(c, c(1-q)) = c Phi(q)
expr = sp.simplify(R.subs({w: c, n: c*(1 - q)}) - c*Phi)
print("R(c,c(1-q)) - c Phi(q) simplifies to", expr)
ok &= expr == 0
# 3. dPhi/dq <= 0 on [0,1]
dP = sp.simplify(sp.diff(Phi, q))
print("dPhi/dq =", dP)
# 4. rationalised form
rat = sp.simplify(Phi - 2*h*(1 - q**2) / (sp.sqrt(th**2 + 4*h*(1 - q**2)) + th))
print("Phi - 2h(1-q^2)/(sqrt(.)+theta) =", rat)
ok &= rat == 0
# 5. first two terms of the second test
s2, rho2, t2 = sp.symbols('s2 rho2 t2', positive=True)
two = sp.simplify(h*rho2/s2 + h**2*rho2/(th*s2) - h*rho2/(th*s2))
print("h rho^2/s^2 + h^2 rho^2/(theta s^2) - h rho^2/(theta s^2) =", two)
ok &= two == 0

# exact rational sampling
random.seed(4)
def phi_lt(cc, thv, qv, s2v):
    """decide c*Phi_theta(q) < s2 exactly: sqrt(A) < B with B = 2 s2/c + theta."""
    hv = 1 - thv
    A = thv*thv + 4*hv*(1 - qv*qv)
    B = 2*s2v/cc + thv
    return B > 0 and A < B*B
def phi_le_bound(thv, qv):
    """Phi <= h rho^2/theta  <=>  sqrt(A) <= 2 h rho^2/theta + theta."""
    hv = 1 - thv; rho2v = 2*(1 - qv)
    A = thv*thv + 4*hv*(1 - qv*qv)
    B = 2*hv*rho2v/thv + thv
    return A <= B*B
cnt = dict(first=0, second=0, bound=0, mono=0, new=0)
N = 20000
for _ in range(N):
    thv = F(random.randint(1, 999), 1000)
    s2v = F(random.randint(1, 999), 1000)
    t2v = 1 - s2v
    rv = F(random.randint(0, 999), 1000)
    cc = t2v*(1 + rv)
    qv = F(random.randint(0, 1000), 1000)
    hv = 1 - thv
    rho2v = 2*(1 - qv)
    first = hv*cc < s2v
    second = cc*(hv*rho2v/s2v + hv*hv*rho2v/(thv*s2v) + hv*hv*rho2v*t2v/(s2v*s2v)) < 1
    test = phi_lt(cc, thv, qv, s2v)
    if first:
        cnt['first'] += 1
        if not test: ok = False; print("first test holds, 17.1 fails:", thv, s2v, rv, qv)
    if second:
        cnt['second'] += 1
        if not test: ok = False; print("second test holds, 17.1 fails:", thv, s2v, rv, qv)
    if not phi_le_bound(thv, qv):
        ok = False; print("Phi <= h rho^2/theta fails", thv, qv)
    else:
        cnt['bound'] += 1
    if test and not first and not second:
        cnt['new'] += 1
    # equality in the second test with rho>0 gives the strict 17.1 test
print("samples:", N, cnt)
# monotonicity in q (exact on a rational grid): A(q) decreasing in q
for thv in [F(1, 10), F(1, 2), F(9, 10)]:
    prev = None
    for k in range(0, 101):
        qv = F(k, 100); hv = 1 - thv
        A = thv*thv + 4*hv*(1 - qv*qv)
        if prev is not None and A > prev: ok = False
        prev = A
# an explicit example: 17.1 holds, both other tests fail
thv, s2v, rv, qv = F(1, 2), F(1, 5), F(1, 2), F(19, 20)
cc = (1 - s2v)*(1 + rv); hv = 1 - thv; rho2v = 2*(1 - qv); t2v = 1 - s2v
first = hv*cc < s2v
second = cc*(hv*rho2v/s2v + hv*hv*rho2v/(thv*s2v) + hv*hv*rho2v*t2v/(s2v*s2v)) < 1
test = phi_lt(cc, thv, qv, s2v)
print(f"example theta=1/2, s^2=1/5, r=1/2, q=19/20: first {first}, second {second}, 17.1 {test}")
ok &= (not first) and (not second) and test
# rho of order s: with rho^2 = kappa^2 s^2 and kappa^2 < theta/(c h), 17.1 holds for small s
thv = F(1, 2)
for s2v in [F(1, 100), F(1, 10000), F(1, 1000000)]:
    rv = F(9, 10); cc = (1 - s2v)*(1 + rv); hv = 1 - thv
    kap2 = thv/(cc*hv) / 2
    rho2v = kap2*s2v; qv = 1 - rho2v/2
    test = phi_lt(cc, thv, qv, s2v)
    t2v = 1 - s2v
    second = cc*(hv*rho2v/s2v + hv*hv*rho2v/(thv*s2v) + hv*hv*rho2v*t2v/(s2v*s2v)) < 1
    print(f"s^2={s2v}: rho^2 = {float(kap2):.3f} s^2 passes 17.1: {test}; second test: {second}")
    ok &= test
# uniform condition as theta -> 0: c sqrt(1-q^2) < s^2 implies the test for every theta
for _ in range(5000):
    thv = F(random.randint(1, 10**6), 10**6)
    qv = F(random.randint(0, 1000), 1000)
    s2v = F(random.randint(1, 999), 1000); rv = F(random.randint(0, 999), 1000)
    cc = (1 - s2v)*(1 + rv)
    if cc*cc*(1 - qv*qv) < s2v*s2v:  # c sqrt(1-q^2) < s^2
        if not phi_lt(cc, thv, qv, s2v):
            ok = False; print("uniform condition fails", thv, qv, s2v, rv)
print("RESULT: PASS" if ok else "RESULT: FAIL")

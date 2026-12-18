"""The rate at equality in Theorem 17.1. Part A (exact, sympy): minimisers of u + a u^{-k} D^{-1/2}; k = 1 is the
form of the bound proved in Section 17 and gives D^{-1/4}; k = 3/2, a weaker bound shown for comparison, would
give only D^{-1/5}. Part B (exact rationals): the window choice in Proposition 17.5. Part C: high-precision minimisation
of the full error for both forms.
Does not check: the bound itself.

Usage: python3 -I -B rate.py   (run without -O: the checks are assertions)
"""
import sympy as sp
from fractions import Fraction
import math
import mpmath as mp

ok = True

# ---------- Part A
u, a, D = sp.symbols('u a D', positive=True)
for k, expect in [(sp.Integer(1), sp.Rational(-1, 4)), (sp.Rational(3, 2), sp.Rational(-1, 5))]:
    f = u + a * u**(-k) * D**sp.Rational(-1, 2)
    crit = [x for x in sp.solve(sp.diff(f, u), u) if abs(sp.im(sp.N(x.subs({a: 1, D: 7})))) < 1e-30]
    assert len(crit) == 1, crit
    us = sp.simplify(crit[0])
    val = sp.simplify(f.subs(u, us))
    # exponent of D in the minimum value
    expo = sp.simplify(sp.diff(sp.log(val), D) * D)
    good = sp.simplify(expo - expect) == 0
    print(f"A k={k}: u*={us}, min={sp.simplify(val)}, D-exponent={expo}, expected {expect}: {'ok' if good else 'FAIL'}")
    ok &= bool(good)

# ---------- Part B
def total(p, L, D, e, gam):
    eps = (e * D) ** -0.5 + L ** -0.5
    return eps + p / L + (1 / gam) * (1 / D + (L / p) * eps * eps), eps

worst = 0.0
for D_ in [10**3, 10**5, 10**7, 10**9]:
    for L in [D_, 4 * D_]:
        for e in [1.0, 0.1, 0.01]:
            for gam in [1.0, 0.3, 0.05, 0.01, 0.001]:
                eps = (e * D_) ** -0.5 + L ** -0.5
                if gam ** -0.5 * eps >= 1:
                    continue
                p = math.ceil(L * gam ** -0.5 * eps)
                if not (1 <= p <= L):
                    print("B p out of range", D_, L, e, gam, p); ok = False; continue
                t, _ = total(p, L, D_, e, gam)
                ratio = t / (gam ** -0.5 * eps)
                worst = max(worst, ratio)
print(f"B: max over grid of total/(gam^-1/2 eps) = {worst:.4f} (must stay bounded; bound 4 expected)")
ok &= worst <= 4.0 + 1e-9
# dependence on gam at fixed D: slope of optimal total vs gam is -1/2
D_, L, e = 10**12, 10**12, 1.0
vals = []
for gam in [1e-1, 1e-2, 1e-3, 1e-4]:
    best = min(total(p, L, D_, e, gam)[0] for p in [max(1, int(L * x)) for x in [10**(-j / 8) for j in range(0, 120)]])
    vals.append((gam, best))
sl = [(math.log(vals[i + 1][1]) - math.log(vals[i][1])) / (math.log(vals[i + 1][0]) - math.log(vals[i][0])) for i in range(len(vals) - 1)]
print("B: slopes of optimal total in gam:", [round(s, 3) for s in sl])
ok &= abs(sl[-1] + 0.5) < 0.01 and all(abs(sl[i+1] + 0.5) <= abs(sl[i] + 0.5) for i in range(len(sl)-1))

# ---------- Part C
mp.mp.dps = 60
def err(uu, DD, power):
    e = uu / 4
    gam = uu / 2
    L = DD
    return uu + e + gam ** (-power) * ((e * DD) ** -0.5 + L ** -0.5)

for power, expect in [(mp.mpf('0.5'), -0.25), (mp.mpf(1), -0.2)]:
    pts = []
    for ex in [8, 12, 16, 20, 24]:
        DD = mp.mpf(10) ** ex
        f = lambda lu: err(mp.e ** lu, DD, power)
        # golden-section on log u in [-ex*log10, 0]
        lo, hi = -ex * mp.log(10), mp.mpf(0)
        g = (mp.sqrt(5) - 1) / 2
        for _ in range(300):
            m1 = hi - g * (hi - lo); m2 = lo + g * (hi - lo)
            if f(m1) < f(m2):
                hi = m2
            else:
                lo = m1
        pts.append((DD, f((lo + hi) / 2)))
    sl = [float((mp.log(pts[i + 1][1]) - mp.log(pts[i][1])) / (mp.log(pts[i + 1][0]) - mp.log(pts[i][0]))) for i in range(len(pts) - 1)]
    print(f"C power {float(power)}: slopes {[round(s, 5) for s in sl]}, expected {expect}")
    ok &= abs(sl[-1] - expect) < 5e-4 and all(abs(sl[i+1] - expect) < abs(sl[i] - expect) for i in range(len(sl)-1))  # finite-D corrections decay
    # the proof's choice u = D^{-1/4}
    for ex in [16, 24]:
        DD = mp.mpf(10) ** ex
        v = err(DD ** mp.mpf('-0.25'), DD, power)
        print(f"   u=D^-1/4, D=1e{ex}: error*D^(1/4) = {mp.nstr(v * DD ** 0.25, 8)}, error*D^(1/8) = {mp.nstr(v * DD ** 0.125, 8)}")

print("RESULT: PASS" if ok else "RESULT: FAIL")

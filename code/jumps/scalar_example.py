"""The scalar test of the endpoint conditions in Section 9: every claim of the example, exactly (sympy) in the
parameter kappa, and the branch construction in floating point.
Does not check: anything about the Gaussian game.

Usage: python3 -I -B scalar_example.py   (run without -O: the checks are assertions)
"""
import sympy as sp

k, q, w, x, y = sp.symbols('kappa q w x y', real=True)
y0 = sp.Rational(1, 2)
g = x*(x - sp.Rational(1, 3))*(x - 1)
M = q - y0 - k*g.subs(x, q - 1)
ok = True
def check(name, cond):
    global ok
    print(('PASS ' if cond else 'FAIL ') + name)
    ok = ok and bool(cond)

# both q=1 and q=2 solve q = y0 + M(q)
check('q=1 solves', sp.simplify(1 - (y0 + M.subs(q, 1))) == 0)
check('q=2 solves', sp.simplify(2 - (y0 + M.subs(q, 2))) == 0)
Mp = sp.diff(M, q)
check("M'(1) = 1-kappa/3", sp.simplify(Mp.subs(q, 1) - (1 - k/3)) == 0)
check("M'(2) = 1-2kappa/3", sp.simplify(Mp.subs(q, 2) - (1 - 2*k/3)) == 0)
# monotone on [1,2] for 0<kappa<=1: M' = 1 - kappa g'(x); g' max on [0,1]
gp = sp.diff(g, x)
crit = sp.solve(sp.diff(gp, x), x)
vals = [gp.subs(x, 0), gp.subs(x, 1)] + [gp.subs(x, c) for c in crit if 0 <= c <= 1]
gmax, gmin = max(vals), min(vals)
print('  g\' on [0,1]: max', gmax, ' min', gmin)
check('min of M\' on [1,2] is 1-2kappa/3 > 0 for kappa in (0,1]', gmax == sp.Rational(2, 3))
area = sp.integrate(M, (q, 1, 2)) - (M.subs(q, 1) + M.subs(q, 2))/2
check('area = kappa/36', sp.simplify(area - k/36) == 0)
A = sp.Rational(1, 2)*(q - y)**2 - sp.integrate(M.subs(q, w), (w, 1, q))
dA = sp.simplify(sp.diff(A, q) - ((q - y) - M))
check('d/dq A = (q-y) - M(q)', dA == 0)
diffA = sp.simplify(A.subs({q: 1, y: y0}) - A.subs({q: 2, y: y0}))
check('A(q-,y0) - A(q+,y0) = kappa/36', sp.simplify(diffA - k/36) == 0)
# stability: 1 - M' > 0 at both solutions (strict), i.e. kappa/3 and 2kappa/3
check('1-M\' at q=1 equals kappa/3', sp.simplify(1 - Mp.subs(q, 1) - k/3) == 0)

# Float check of the branch construction near y0 for several kappa
import math
def solve_branch(kv, yv, q0):
    qq = q0
    f = sp.lambdify(q, (q - yv) - M.subs(k, kv), 'math')
    fp = sp.lambdify(q, 1 - Mp.subs(k, kv), 'math')
    for _ in range(60):
        qq = qq - f(qq)/fp(qq)
    return qq
Af = sp.lambdify((q, y, k), A, 'math')
for kv in [0.05, 0.3, 1.0]:
    for dy in [-1e-3, 0.0, 1e-3]:
        yv = 0.5 + dy
        qm, qp = solve_branch(kv, yv, 1.0), solve_branch(kv, yv, 2.0)
        d = Af(qm, yv, kv) - Af(qp, yv, kv)
        cond = d > 0 and qm < qp
        check('kappa=%.2f y=%.4f: q-=%.6f q+=%.6f, dValue/dc=%.3e>0' % (kv, yv, qm, qp, d), cond)
print('RESULT: PASS' if ok else 'RESULT: FAIL')

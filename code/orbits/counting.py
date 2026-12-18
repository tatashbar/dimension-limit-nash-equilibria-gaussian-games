"""The counting steps in the proof of Theorem 14.2 (exact integer and rational arithmetic) and the Mills-ratio bound
|d/dz log Phi((u-z)/s)| <= (1 + |u-z|/s)/s on a grid (floating point).
Does not check: the probabilistic steps.

Usage: python3 -I -B counting.py   (run without -O: the checks are assertions)
"""
import random, math
from fractions import Fraction as Fr
from math import factorial, comb, log
import mpmath as mp

ok = True
def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)

def multinom(n, counts):
    v = factorial(n)
    for c in counts:
        v //= factorial(c)
    return v

random.seed(5)
bad_id = bad_pi = bad_round = bad_types = bad_coupling = 0
for trial in range(400):
    sides = []
    ell = random.randint(2, 7); bb = random.randint(1, 5); m = ell*bb
    prod_ratio = Fr(1)
    logpi_lower = 0.0
    for i in range(2):
        d = random.randint(2, 4)
        # letter probabilities p (rational, positive) and a frequency vector q with denominator ell
        praw = [random.randint(1, 9) for _ in range(d)]; ps = sum(praw)
        p = [Fr(x, ps) for x in praw]
        cuts = sorted(random.randint(0, ell) for _ in range(d - 1))
        cnt = [b - a for a, b in zip([0] + cuts, cuts + [ell])]    # ell*q
        pm = multinom(m, [bb*c for c in cnt])*math.prod(pa**(bb*c) for pa, c in zip(p, cnt))
        pl = multinom(ell, cnt)*math.prod(pa**c for pa, c in zip(p, cnt))
        pi_i = Fr(multinom(ell, cnt)**bb, multinom(m, [bb*c for c in cnt]))
        # identity p_m(q) * pi = p_ell(q)^b  (per side)
        if pm*pi_i != pl**bb: bad_id += 1
        # pi_i >= exp(-b d log(ell+1))
        if math.log(pi_i.numerator) - math.log(pi_i.denominator) < -bb*d*log(ell + 1) - 1e-9: bad_pi += 1
        # rounding of an arbitrary frequency v (denominator m) to denominator ell:
        vc = [0]*d
        for _ in range(m): vc[random.randrange(d)] += 1
        v = [Fr(c, m) for c in vc]
        base = [math.floor(x*ell) for x in v]
        rem = ell - sum(base)
        fr = sorted(range(d), key=lambda a: -(v[a]*ell - base[a]))
        for a in fr[:rem]: base[a] += 1
        qv = [Fr(c, ell) for c in base]
        l1 = sum(abs(x - y) for x, y in zip(v, qv))
        if not (l1 <= Fr(2*d, ell) and sum(qv) == 1 and all(x >= 0 for x in qv)): bad_round += 1
        # coupling: changed letters = m * TV = m*l1/2 <= m d / ell
        if m*l1/2 > Fr(m*d, ell): bad_coupling += 1
check("p_m(q) * pi = p_ell(q)^b exactly (400 random cases, both sides)", bad_id == 0)
check("pi >= exp(-b d log(ell+1)) per side", bad_pi == 0)
check("rounding gives ||v-q||_1 <= 2d/ell with denominator ell", bad_round == 0)
check("number of changed letters <= m d/ell under the shared-count coupling", bad_coupling == 0)

# (55): 0 <= log E(sum Z_v)^th - max_v log E Z_v^th <= log(#v), checked on random positive arrays
bad = 0
for trial in range(2000):
    th = random.uniform(0.05, 0.95); K = random.randint(1, 6); S = random.randint(1, 8)
    Z = [[random.lognormvariate(0, 3) for _ in range(K)] for _ in range(S)]   # S signal draws
    tot = sum(sum(row)**th for row in Z)/S
    each = [sum(Z[s][k]**th for s in range(S))/S for k in range(K)]
    lo = math.log(tot) - math.log(max(each))
    if not (-1e-12 <= lo <= math.log(K) + 1e-12): bad += 1
check("types inequality 0 <= P(sum) - max P <= log(#types)/(D theta) on random data", bad == 0)

# E_Pi[Z_bal^th] >= pi Z^th from v^th >= v w^(th-1) (0 <= v <= w)
bad = 0
for trial in range(2000):
    th = random.uniform(0.05, 0.95); w = random.uniform(0.1, 10)
    vs = [random.uniform(0, w) for _ in range(5)]
    pi = sum(vs)/(5*w)
    if sum(x**th for x in vs)/5 < pi*w**th - 1e-12: bad += 1
check("E_Pi Z_bal^theta >= pi Z^theta", bad == 0)

# |d/dz log Phi((u-z)/s)| <= (1+|u-z|/s)/s  (Mills ratio phi(t)/Phi(t) <= 1+|t|)
mp.mp.dps = 30
worst = mp.mpf(0)
t = mp.mpf(-60)
while t <= 60:
    val = mp.npdf(t)/mp.ncdf(t)
    worst = max(worst, val/(1 + abs(t)))
    t += mp.mpf('0.01')
check("phi(t)/Phi(t) <= 1+|t| on [-60,60] (grid 0.01; max ratio %.6f)" % float(worst), worst <= 1)

print("RESULT: PASS" if ok else "RESULT: FAIL")

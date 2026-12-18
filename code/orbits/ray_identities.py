"""Finite algebra of Theorem 16.6 and Theorem 16.7: full-ray completions, the barrier delta sqrt(x) >= 4K on
[R, 2R] for V = delta x^{3/2}, radial elimination and field variances (exact rational arithmetic).
Does not check: the inputs stated as a hypothesis in Section 16.

Usage: python3 -I -B ray_identities.py   (run without -O: the checks are assertions)
"""
from fractions import Fraction as F
from random import Random

rng = Random(18603)

def rand():
    return F(rng.randrange(-20, 21), 12)

def one_trial(index):
    layers = []
    for j in range(index % 6 + 1):
        b = F(j+2, index % 6 + 2)
        a, c, d = rand(), rand(), rand()
        layers.append((b, a*a+c*c, c*d, d*d))
    # Affine shift and precision under a direct sequence of completions.
    s = F(1, 4) + abs(rand())
    g, u = rand(), rand()
    d = s
    gx = g
    aff = F(0)
    for b, xx, xw, ww in reversed(layers):
        gx += b*xx/2
        d += b*ww
        aff += b*xw
    lam = -2*gx + aff**2/d
    for x in (F(0), F(1,4), F(7), F(101)):
        direct = gx*x*x - (u-aff*x)**2/(2*d)
        expanded = -u*u/(2*d) + u*aff*x/d - lam*x*x/2
        assert direct == expanded
    # The barrier for x in [R,2R] uses delta sqrt(x) >= 4K.
    K = F(index+1)
    delta = F(1, index+2)
    R = (4*K/delta)**2
    for j in range(11):
        x = R*(1+F(j,10))
        assert delta**2 * x >= 16*K*K
        assert -K*x*x/(2*R)-K*x+4*K*x >= 2*K*x
    # Check the corrected radial equation by eliminating two field moments.
    s2 = F(1, 2+index%5)
    t2 = 1-s2
    p = F(index+1,index+3)
    v, ex = abs(rand()),rand()
    # s^2 W = (1-p) - E[Yw omega], E[Yw omega] = ex - t^2/s^2.
    w = (1-p-ex+t2/s2)/s2
    twice_g = -p-v-ex
    assert twice_g == s2*w-1/s2-v

for i in range(120):
    one_trial(i)
print("PASS 120 full-ray completions, 1320 barrier checks and 120 radial eliminations")


# Independent field components from the Gram increment bound.
for j in range(200):
    a, b, c, d = (rand() for _ in range(4))
    lower = F(j+1, 27)
    xx, xw, ww = a*a+b*b+lower, a*c+b*d, c*c+d*d+lower
    r = F(rng.randrange(-99,100), 100)
    assert ww - (r*xw)**2/xx >= (1-r*r)*ww
    m = (1-abs(r))*lower
    assert (ww-m)*(xx-m) >= (r*xw)**2
print("PASS 200 field variance and positive definiteness checks")

print("RESULT: PASS")

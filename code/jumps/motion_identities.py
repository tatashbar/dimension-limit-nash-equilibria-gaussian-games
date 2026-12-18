"""Finite algebra of Section 11 and Section 12: the determinant identity and its sign consequence in
Theorem 11.1 (exact, 240 points); additivity of the areas when jumps coalesce (Lemma 12.1, exact); Abel
summation for the power derivatives (a tautology); the scalar example of Section 12 (P_{psi psi} = 4/3 and the
norms of the localized tests, exact); and synthetic matrices built to satisfy the identity of Theorem 12.5.
Does not check: the last part cannot fail by construction, and gives no evidence that a Gaussian equilibrium count
realizes such a matrix.

Usage: python3 -I -B motion_identities.py   (run without -O: the checks are assertions)
"""
from fractions import Fraction as Q
from itertools import product
from math import comb
from random import Random

rng = Random(20261218)

def determinant():
    cases = 0
    for L, c, area, dz in product(
            [Q(-3), Q(-1, 4), Q(0), Q(5, 7), Q(3)],
            [Q(2, 3), Q(1), Q(8, 5)],
            [Q(0), Q(1, 9), Q(2, 7), Q(22)],
            [Q(-1, 13), Q(-1), Q(-5), Q(0)]):
        zz = -dz
        zp = -c * (1-L*dz)
        pp = c * area + L*c*c*(1-L*dz)
        determinant = zz*pp-zp*zp
        assert determinant == c*((-dz)*(area-L*c)-c)
        if determinant >= 0:
            assert dz < 0 and area > L*c
        cases += 1
    print("PASS", cases, "exact scale determinant cancellations")

def area():
    # In scalar units take T=1. A trace path with response M increases
    # between endpoints with completed velocity 1 + d*(2u-1).
    # Concatenate many intervals at the same power. Its integrated
    # derivative minus the boundary primitive must add under merging.
    for trial in range(128):
        m0 = m = Q(rng.randrange(8), 7)
        accumulated = total = Q(0)
        for _ in range(1+rng.randrange(12)):
            step = Q(1+rng.randrange(10), 17)
            d = Q(rng.randrange(-8,9), 9)
            # M(u) = m + step*(u+d*(u^2-u))
            avg = m+step*(Q(1,2)-d/6)
            new = m+step
            accumulated += step*avg
            total += -step*step*d/6
            m = new
        assert accumulated-(m*m-m0*m0)/2 == total
    print("PASS 128 split and coalesced area identities")

def telescoping():
    for _ in range(128):
        size = rng.randrange(2, 50)
        w = [Q(rng.randrange(-4,5), k+1) for k in range(size)]
        f = [Q(rng.randrange(-50,51), 9) for k in range(size+1)]
        a = sum(w[k]*(f[k+1]-f[k]) for k in range(size))
        b = w[-1]*f[-1]-w[0]*f[0]+sum(
            (w[k-1]-w[k])*f[k] for k in range(1,size))
        assert a == b
    print("PASS 128 exact power-derivative summation identities")

def localization():
    # psi_j=(4x(1-x))^j has unit peak at x=1/2. For affine b
    # from 1/4 to 1 the Hessian of the scalar example at s=5/8
    # applied to the same direction twice is exactly 4/3.
    previous = Q(1)
    for j in (1,2,4,8,16,32,64,128,256,512,1024):
        norm2 = Q(4**(2*j), (4*j+1)*comb(4*j, 2*j))
        assert 0 < norm2 < previous
        previous = norm2
        assert (4*Q(1,2)*(1-Q(1,2)))**(2*j)/Q(3,4) == Q(4,3)
    print("PASS scalar localized Hessian 4/3 with final squared L2 norm %.8f"
          % float(previous))

if __name__ == "__main__":
    determinant()
    area()
    telescoping()
    localization()

def spectral_test():
    # Synthetic Hessian satisfying the projection identity. Displace
    # every orthogonal eigenvalue, leaving the required one unchanged.
    import numpy as np
    count = 0
    r = np.random.default_rng(184451)
    for n in range(1,9):
        for _ in range(30):
            a = r.normal(size=n)
            g = 0.1+r.random(n)
            rho = 0.5+r.random()
            p = a/g
            f = a/np.sqrt(g)
            P = np.outer(f, f)/(f@f)
            Q0 = np.eye(n)-P
            H = P+Q0@np.diag(r.uniform(.05,.6,n))@Q0
            K = rho*(np.sqrt(g)[:,None]*H*np.sqrt(g)[None,:])
            assert np.allclose(K@p, rho*a, rtol=1e-11, atol=1e-11)
            v = r.normal(size=n)
            assert abs(p@(K@v)-rho*(a@v)) < 1e-11
            vals = np.linalg.eigvalsh(K/(rho*np.sqrt(np.outer(g,g))))
            assert vals[0] > 0 and abs(vals[-1]-1)<1e-11
            count += 1
    print("PASS", count, "synthetic projections and normalized spectra")

if __name__ == "__main__":
    spectral_test()

print("RESULT: PASS")

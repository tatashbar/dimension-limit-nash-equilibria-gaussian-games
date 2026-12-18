"""The fixed polynomial test of Theorem 13.1: recovery of atoms from the tests x^{j+1}(1-x), with a unit density or
none (216 Vandermonde systems with closed-form determinants, exact), and the projection identity (52) with
the maximum-atom bound in both experiments (2,160 exact instances); the first test is blind to opposite areas at
1/4 and 3/4.
Does not check: the polynomial density argument of Theorem 13.1 (analytic); the (52) part verifies the
pairing step on atoms built from the formula of the proof, so it tests only that algebra.

Usage: python3 -I -B witness.py   (run without -O: the checks are assertions)
"""
from fractions import Fraction as Q
from math import prod
from random import Random


def solve(a, b):
    mat = [row[:] + [v] for row, v in zip(a, b)]
    n = len(mat)
    determinant = Q(1)
    for i in range(n):
        pivot = mat[i][i]
        assert pivot != 0
        determinant *= pivot
        mat[i] = [x/pivot for x in mat[i]]
        for k in range(n):
            if k != i:
                c = mat[k][i]
                mat[k] = [x - c*y for x, y in zip(mat[k], mat[i])]
    return determinant, [row[-1] for row in mat]


def check():
    rng = Random(1841009)
    cases = 0
    for n in range(1, 10):
        for _ in range(24):
            x = [Q(i, 101) for i in sorted(rng.sample(range(1, 101), n))]
            a = [Q(rng.choice([-1, 1])*rng.randrange(1, 20), 23) for _ in x]
            g = [Q(rng.randrange(1, 26), 13) for _ in x]
            rho = Q(rng.randrange(1, 17), 7)
            h = [[u**(j+1)*(1-u) for u in x] for j in range(n)]
            mu = [sum(c*d for c,d in zip(row, a)) for row in h]
            determinant, solution = solve(h, mu)
            assert solution == a
            assert determinant == (prod(u*(1-u) for u in x) *
                                   prod(x[j]-x[i] for j in range(n) for i in range(j)))
            assert max(map(abs, mu)) > 0
            # Unit density in the fixed-slope case. No density in the slow case.
            # Integral from 0 to 1 of x^(j+1)(1-x) dx = 1/((j+2)(j+3)).
            for iota in (0,1):
                integrals = [Q(iota,(j+2)*(j+3)) for j in range(n)]
                full = [moment+f for moment,f in zip(mu,integrals)]
                det, reconstructed = solve(h,[z-f for z,f in zip(full,integrals)])
                assert det == determinant and reconstructed == a
                for row, predicted, value in zip(h,full,integrals):
                    movement = [Q(rng.randrange(-3,4), 17) for _ in x]
                    movement[-1] = (-value-sum(p*d for p,d in zip(a[:-1],movement[:-1])))/a[-1]
                    assert sum(u*v for u,v in zip(a,movement)) == -value
                    atoms = [rho*y*(z-d) for y,z,d in zip(g,row,movement)]
                    assert sum(p*t/y for p,t,y in zip(a,atoms,g)) == rho*predicted
                    assert max(map(abs, atoms)) * sum(abs(p)/y for p,y in zip(a,g)) >= rho*abs(predicted)
            cases += 1
    print("PASS", cases, "rational Vandermonde determinants and signed-area recoveries")
    print("PASS 2160 corrected mixed-response identities and maximum-atom bounds over both experiments")
    # A cancellation in the first test does not imply all moments vanish.
    x, y = Q(1,4), Q(3,4)
    assert x*(1-x) == y*(1-y) and x*x*(1-x) != y*y*(1-y)
    print("PASS two opposite areas invisible to the first test and separated by the second")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without optimization to enable exact assertions.")
    check()

print("RESULT: PASS")

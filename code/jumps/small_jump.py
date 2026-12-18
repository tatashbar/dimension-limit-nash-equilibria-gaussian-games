"""The scalar example of Section 9 (the area of a jump in a scalar version of the endpoint equations) and the
fourth-order scaling of Theorem 9.1.

Checks, in exact rational arithmetic, for g(x) = x(x-1/3)(x-1) and kappa in {1, 2/3, 1/17}: the two stable slopes
1 - kappa/3 > 1 - 2kappa/3 > 0, the area kappa h^4/36 of the scaled jump for h in {1, 1/4, 1/7, 1/128}, and the
left-end stability.
Does not check: anything about the Gaussian game (the example does not come from it).

Usage: python3 -I -B small_jump.py   (run without -O: the checks are assertions)
"""
from fractions import Fraction as Q


def require(flag, explanation):
    if not flag:
        raise ArithmeticError(explanation)


def jump():
    # g(x)=x(x-1/3)(x-1), integrate exactly on the unit interval.
    g = [0, Q(1, 3), -Q(4, 3), Q(1)]
    for kappa in (Q(1), Q(2, 3), Q(1, 17)):
        at0 = 1-kappa*g[1]
        at1 = 1-kappa*sum(i*g[i] for i in range(1, 4))
        require(0 < at1 < at0 < 1, "stable slopes")
        for h in (Q(1), Q(1, 4), Q(1, 7), Q(1, 128)):
            # M_h(z)=z-kappa*h^3*g(z/h) has fixed endpoints 0,h.
            err = -kappa*h**4*sum(coef/(i+1) if i else Q(0)
                                  for i, coef in enumerate(g))
            require(err == kappa*h**4/36, "area of scaled jump")
            require(1-kappa*h*h*g[1] > 0, "left-end stability")
    print("PASS stable scalar branches, positive area and fourth-order scaling")


if __name__ == "__main__":
    jump()

print("RESULT: PASS")

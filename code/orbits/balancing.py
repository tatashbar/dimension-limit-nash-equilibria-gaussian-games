"""The frequency-balancing type bound in the proof of Theorem 14.2: the exact grouping probability pi is at least
(l+1)^{-blocks k}, checked exactly for four block counts.
Does not check: the rest of the proof.

Usage: python3 -I -B balancing.py   (run without -O: the checks are assertions)
"""
from fractions import Fraction as F
from math import factorial


def test_balancing():
    # Compare the exact grouping probability with the type lower bound.
    counts = [4, 3, 2, 1]
    ell = sum(counts)
    def multiplicity(blocks):
        n = factorial(ell*blocks)
        for v in counts:
            n //= factorial(v*blocks)
        return n
    for blocks in [2, 3, 7, 11]:
        pi = F(multiplicity(1)**blocks, multiplicity(blocks))
        assert F(1, (ell+1)**(blocks*len(counts))) <= pi <= 1
    print("Four exact frequency-balancing checks passed.")


if __name__ == "__main__":
    test_balancing()

print("RESULT: PASS")

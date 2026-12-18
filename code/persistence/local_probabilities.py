"""Steps of the proof of Proposition 21.1: U_empty <= Z_m(h) <= sum_T e^{-h|T|} U_T, the factorization at infinite penalty
and the monotone defects, on 15 deterministic games (n = 2, m = 1, 2, 3, integer payoffs, five penalties), exactly.
Does not check: the probabilistic statement.

Usage: python3 -I -B local_probabilities.py   (run without -O: the checks are assertions)
"""
from fractions import Fraction as F
from itertools import product
from random import Random

rng = Random(20261218)
examples = 0
for m in (1, 2, 3):
    D = 2 * m
    words = list(product((0, 1), repeat=m))
    for trial in range(5):
        matrices = [[[rng.choice((-1, 0, 1)) for _ in range(D)]
                     for _ in range(D)] for _ in range(2)]

        def weight(i, x, b):
            loss = sum((int(b[a // 2] == a % 2)
                        - sum(matrices[i][a][2 * j + x[j]]
                              for j in range(m))) ** 2 for a in range(D))
            return F(1, 2 ** loss)

        table = [{(x, b): weight(i, x, b)
                  for x, b in product(words, repeat=2)} for i in range(2)]
        hard = sum(table[0][x2, x1] * table[1][x1, x2]
                   for x1, x2 in product(words, repeat=2)) / 4**m
        mass = [F(0)] * 2**m
        for x1, b1, x2, b2 in product(words, repeat=4):
            bad = sum((1 << j) for j in range(m)
                      if x1[j] != b1[j] or x2[j] != b2[j])
            mass[bad] += table[0][x2, b1] * table[1][x1, b2] / 16**m
        assert mass[0] == hard / 4**m
        assert sum(mass) == (sum(table[0].values()) *
                             sum(table[1].values())) / 16**m
        unrestricted = [sum(value for bad, value in enumerate(mass)
                            if not bad & ~mask) for mask in range(2**m)]
        previous = F(1)
        for penalty in (0, 1, 2, 5, 12):
            # h = penalty * log(2).
            w = [F(1, 2**(penalty * mask.bit_count()))
                 for mask in range(2**m)]
            z = sum(a * b for a, b in zip(mass, w))
            assert mass[0] <= z <= sum(a * b for a, b in zip(unrestricted, w))
            defects = sum(mask.bit_count() * mass[mask] * w[mask]
                          for mask in range(2**m))
            assert 0 <= defects / (m*z) <= previous
            previous = defects / (m*z)
        examples += 1
print(f'PASS {examples} deterministic two-sided games with 1, 2 or 3 blocks')
print('PASS independent endpoint factorization and hard normalization')
print(f'PASS {5*examples} exact subset domination and defect monotonicity checks')

print("RESULT: PASS")

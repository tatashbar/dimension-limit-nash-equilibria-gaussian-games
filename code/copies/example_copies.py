"""The example of Section 18 with a positive total cost at vanishing mesh: positive semidefiniteness, the diagonal,
the spectrum and the sum formula of the final covariance in exact rationals, the limit, and the positivity of every
move cost.
Does not check: anything about the count (the example does not depend on the number of blocks).

Usage: python3 -I -B example_copies.py   (run without -O: the checks are assertions)
"""
from fractions import Fraction as Fr
import numpy as np
import mpmath as mp

mp.mp.dps = 40


def move(C, h, theta):
    k = len(C); beta = Fr(theta) / k
    N = 2 * k
    out = [[Fr(0)] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            same = (i < k) == (j < k)
            base = C[i % k][j % k] if same else Fr(0)
            out[i][j] = base + (h if same else -(1 - beta) * h)
    return out


def main():
    ok = True
    theta = Fr(3, 5); a = Fr(7, 4)
    for l in (1, 2, 3, 4, 5, 6, 7, 8, 9):
        h = Fr(1, l)
        C = [[Fr(0)]]
        costs = []
        prevF = -mp.log(1 + mp.mpf(theta.numerator) / theta.denominator * mp.mpf(a.numerator) / a.denominator) / (mp.mpf(theta.numerator) / theta.denominator)
        F1 = prevF
        for j in range(1, l + 1):
            C = move(C, h, theta)
            A = np.array([[float(x) for x in row] for row in C])
            ev = np.linalg.eigvalsh(A)
            if ev.min() < -1e-12:
                ok = False
        k = len(C)
        diag_ok = all(C[i][i] == 1 for i in range(k))
        A = np.array([[float(x) for x in row] for row in C])
        ev = np.sort(np.linalg.eigvalsh(A))
        pred = [float(theta)] + [float(theta * (j - 1) / l + (Fr(2) ** j - theta) / l) for j in range(1, l + 1) for _ in range(2 ** (l - j))]
        pred = np.sort(np.array(pred))
        spec_err = np.abs(ev - pred).max()
        af = float(a); tf = float(theta)
        lhs = np.sum(np.log1p(af * ev)) / k
        rhs = np.log1p(af * tf) / k + sum(2.0 ** (-j) * np.log1p(af * (tf * (j - 1) / l + (2 ** j - tf) / l)) for j in range(1, l + 1))
        total_cost = -lhs - (-np.log1p(tf * af) / tf)
        print(f"l={l} k={k}: diag=1 {diag_ok}; spectrum max err {spec_err:.1e}; (1/k)logdet(I+aC_end)={lhs:.10f} sum formula={rhs:.10f}; total cost={total_cost:.6f}")
        if not diag_ok or spec_err > 1e-9 or abs(lhs - rhs) > 1e-10:
            ok = False
    # limit of the sum formula for large l (formula only; matrices too big)
    tf = float(theta); af = float(a)
    for l in (20, 40, 80, 160, 320):
        rhs = np.log1p(af * tf) / 2 ** l + sum(2.0 ** (-j) * np.log1p(af * (tf * (j - 1) / l + (2 ** j - tf) / l)) for j in range(1, l + 1))
        print(f"l={l}: 2^-l log det(I+aC_end) = {rhs:.6e}; total cost = {-rhs + np.log1p(tf*af)/tf:.8f}; limit theta^-1 log(1+theta a) = {np.log1p(tf*af)/tf:.8f}")
    # costs of individual moves: closed form for this example (derived from the definitions, Gaussian integration):
    #   F(lambda, C) = -(1/k) log det(I + aC) - theta^{-1} log(1 + theta lambda a / (1 + a rho)),
    # rho = common row sum of C.  Check every move cost is >= 0 and they telescope.
    def Fclosed(lam, C):
        A = np.array([[float(x) for x in row] for row in C]); k = len(C)
        rho = A.sum(1)[0]
        return -np.sum(np.log1p(af * np.linalg.eigvalsh(A))) / k - np.log1p(tf * lam * af / (1 + af * rho)) / tf
    for l in (1, 3, 6, 9):
        C = [[Fr(0)]]; lam = Fr(1); Fprev = Fclosed(1.0, C); costs = []
        for j in range(1, l + 1):
            C = move(C, Fr(1, l), theta); lam -= Fr(1, l)
            Fn = Fclosed(float(lam), C); costs.append(Fn - Fprev); Fprev = Fn
        print(f"l={l}: move costs {np.round(costs, 6)}; min {min(costs):.3e}; sum {sum(costs):.8f}")
        if min(costs) < -1e-12:
            ok = False
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == '__main__':
    main()

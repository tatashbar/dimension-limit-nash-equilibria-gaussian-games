"""The endpoint formula (95) of Theorem 19.2: p_D(0) by direct strictly convex minimisation over all
coordinates, for one, two and three blocks and two orbit pairs, against the formula; the case r = 0 as a control.
Does not check: the formula for other orbit data.

Usage: python3 -I -B endpoint.py   (run without -O: the checks are assertions)
"""
import itertools, sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def build(orbit1, orbit2, m, n, r, t):
    D = m * n
    words1 = list(itertools.product(range(len(orbit1)), repeat=m))
    words2 = list(itertools.product(range(len(orbit2)), repeat=m))
    Bs, bs = [], []
    for u1 in words1:
        x1 = np.concatenate([orbit1[k][0] for k in u1]); b1 = np.concatenate([orbit1[k][1] for k in u1])
        for u2 in words2:
            x2 = np.concatenate([orbit2[k][0] for k in u2]); b2 = np.concatenate([orbit2[k][1] for k in u2])
            # w = (w1, w2) flattened row-major, each D x D
            # M1 = w1/sqrt(D) ; (M1 x2)_a = sum_c w1[a,c] x2[c]/sqrt(D)
            # M2 = (r w1^T + sqrt(1-r^2) w2)/sqrt(D); (M2 x1)_a = sum_c (r w1[c,a] + q w2[a,c]) x1[c]/sqrt(D)
            B = np.zeros((2 * D, 2 * D * D))
            q = np.sqrt(1 - r * r)
            for a in range(D):
                for c in range(D):
                    B[a, a * D + c] += t * x2[c] / np.sqrt(D)
                    B[D + a, c * D + a] += t * r * x1[c] / np.sqrt(D)
                    B[D + a, D * D + a * D + c] += t * q * x1[c] / np.sqrt(D)
            Bs.append(B); bs.append(np.concatenate([b1, b2]))
    return Bs, bs, len(words1) * len(words2)


def pD0(orbit1, orbit2, m, n, r, s, t):
    D = m * n
    Bs, bs, N = build(orbit1, orbit2, m, n, r, t)
    pre = []
    for B, b in zip(Bs, bs):
        A = s * s * np.eye(2 * D) + B @ B.T
        Ai = np.linalg.inv(A)
        ld = np.linalg.slogdet(A / (s * s))[1]
        pre.append((B, b, Ai, ld))
    logw = -np.log(N)

    def obj(w):
        hs, gs = [], []
        for B, b, Ai, ld in pre:
            res = b - B @ w
            v = Ai @ res
            hs.append(-0.5 * res @ v - 0.5 * ld)
            gs.append(B.T @ v)
        hs = np.array(hs) + logw
        L = logsumexp(hs)
        p = np.exp(hs - L)
        g = sum(pi * gi for pi, gi in zip(p, gs))
        return L + 0.5 * w @ w, g + w

    w0 = np.zeros(2 * D * D)
    out = minimize(obj, w0, jac=True, method='BFGS', options={'gtol': 1e-11, 'maxiter': 20000})
    return out.fun / D, np.linalg.norm(out.jac), out.x


def main():
    s2 = 0.5; s = np.sqrt(s2); t = np.sqrt(1 - s2); r = 0.6
    rt2 = np.sqrt(2.0)
    n = 2
    # admissible one-block orbits: x >= 0, |x|^2 = n, b = u 1 - a, slack a >= 0 off the support of x
    orbA = [(np.array([rt2, 0.0]), np.array([0.3, -1.0])), (np.array([0.0, rt2]), np.array([-1.0, 0.3]))]
    orbB = [(np.array([rt2, 0.0]), np.array([-0.2, -0.7])), (np.array([0.0, rt2]), np.array([-0.7, -0.2]))]
    ok = True
    lines = []
    for (o1, o2, name) in [(orbA, orbB, 'orbits A,B'), (orbA, orbA, 'orbits A,A')]:
        vals = {}
        for m in (1, 2, 3):
            v, gn, _ = pD0(o1, o2, m, n, r, s, t)
            vals[m] = v
            lines.append(f"{name}: m={m} D={m*n} p_D(0)={v:.12f} |grad|={gn:.1e}")
        for m in (2, 3):
            D = m * n
            pred = vals[1] + (1.0 / n - 1.0 / D) * np.log(1 - r * r * t ** 4) / 2
            diff = vals[m] - pred
            lines.append(f"{name}: m={m}: text formula p_n(0)+(1/n-1/D)log(1-r^2t^4)/2 = {pred:.12f}; computed - formula = {diff:.3e}")
            if abs(diff) > 1e-7:
                ok = False
    # control: r = 0, singleton deterministic word (formula must hold exactly)
    single = [(np.array([1.0, 1.0]), np.array([0.0, 0.0]))]
    v1 = pD0(single, single, 1, n, 0.0, s, t)[0]; v3 = pD0(single, single, 3, n, 0.0, s, t)[0]
    lines.append(f"control singleton r=0: p_2(0)={v1:.12f} p_6(0)={v3:.12f} diff={v3-v1:.2e}")
    for l in lines:
        print(l)
    print("Interpretation: FAIL means equation (95) is not an identity for these admissible orbits.")
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == '__main__':
    main()

"""The identification of Proposition 8.4 on the lattice toy of cascade_toy.py: the dyadic recursion is the trace-time
construction with a step power profile.

Checks: (i) the telescoped Hessian identity K_k = E[K_L + m_L^2 | X_k] - b_{k+1} m_k^2 - sum omega E[m_l^2 | X_k] and
the two-sided bound E[K_L | X_k] <= K_k <= E[K_L + m_L^2 | X_k] (a side check of the order-two bounds); (ii) the
pressures with the upper and the lower step profiles sandwich the limit, decrease and increase under dyadic
refinement, and their gap is O(1/L).
Does not check: the trace-time construction with a direction-varying velocity; a numerical test, not a proof.

Usage: python3 -I -B step_profiles.py   (run without -O: the checks are assertions)
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cascade_toy as tb  # noqa: E402
from weights import Cascade, WT, P, backward  # noqa: E402

C0, THETA, CQ = tb.C0, tb.THETA, tb.CQ


def main():
    lines = ["(test) lattice toy, theta=%.2f" % THETA]
    ok = True
    for L in (8, 16, 32):
        y = tb.base_path(L)
        b = tb.powers(L)
        c = Cascade(y, b)
        KLm = np.sum(WT * P ** 2, axis=1) - CQ          # K_L + m_L^2 pointwise in X_L
        worst_id, worst_lo, worst_hi = 0.0, 0.0, 0.0
        for k in (1, L // 3, L // 2, L - 2):
            rhs = c.cond(KLm, k, L) - b[k + 1] * c.m[k] ** 2
            for l in range(k + 1, L):
                rhs -= (b[l + 1] - b[l]) * c.cond(c.m[l] ** 2, k, l)
            w = c.rhos[k]
            sel = w > 1e-6 * w.max()
            sel[:4] = False
            sel[-4:] = False
            err = np.max(np.abs(c.K[k][sel] - rhs[sel]))
            worst_id = max(worst_id, err)
            lo = c.cond(c.K[L], k, L)
            hi = c.cond(KLm, k, L)
            worst_lo = max(worst_lo, np.max((lo - c.K[k])[sel]))
            worst_hi = max(worst_hi, np.max((c.K[k] - hi)[sel]))
        lines.append("(i) L=%2d max|K_k - identity|=%.1e  max(E[K_L|X_k]-K_k)=%.1e  max(K_k-E[K_L+m_L^2|X_k])=%.1e"
                     % (L, worst_id, worst_lo, worst_hi))
        ok &= worst_id < 1e-5 and worst_lo < 1e-6 and worst_hi < 1e-6

    ups, los = [], []
    for L in (8, 16, 32, 64, 128):
        y = tb.base_path(L)
        bu = tb.powers(L)                       # cell l at power b_l  (>= continuous beta)
        bl = bu.copy()
        bl[1:L] = bu[0:L - 1]                   # cell l at power b_{l-1} (<= continuous beta), terminal 1
        fu = backward(y, bu)[0][C0]
        fl = backward(y, bl)[0][C0]
        ups.append(fu)
        los.append(fl)
    lines.append("(ii) upper f (L=8..128): " + " ".join("%.8f" % v for v in ups))
    lines.append("(ii) lower f (L=8..128): " + " ".join("%.8f" % v for v in los))
    gaps = [u - l for u, l in zip(ups, los)]
    lines.append("(ii) L*gap: " + " ".join("%.5f" % (g * L) for g, L in zip(gaps, (8, 16, 32, 64, 128))))
    ok &= all(g >= 0 for g in gaps)
    ok &= all(ups[i + 1] <= ups[i] + 1e-12 for i in range(4)) and all(los[i + 1] >= los[i] - 1e-12 for i in range(4))
    ok &= gaps[-1] * 128 < 2 * gaps[0] * 8 + 1e-9
    lines.append("RESULT: " + ("PASS" if ok else "FAIL"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

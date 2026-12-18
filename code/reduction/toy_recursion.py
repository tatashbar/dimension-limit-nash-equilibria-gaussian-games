"""The tilted hierarchy of Section 4 on a toy: one site, two field coordinates, depth 2, a finite configuration
set and a scalar root signal; Gaussian integrals by tensor Gauss-Hermite quadrature, derivatives by finite
differences.

Checks: the field derivative (3) and the signal-derivative analogue of (4); the two integration by
parts identities and the range of the forms B_l in the proof of Lemma 4.1; the identities, the recursion, the
Jensen lower bound and the semiconvexity of the proof of Lemma 4.2; the bound K_l >= theta V_l - s^{-2}E22 and
the regression bound behind (7); the last-increment integration of Section 4; the slack
identity E[aw] = -1 of Section 4.6.
Does not check: the limits n, m, L -> infinity; numerical identities on a toy, not a proof. About five minutes.

Usage: python3 -I -B toy_recursion.py   (run without -O: the checks are assertions)
"""
import math, sys
import numpy as np
from scipy import special, integrate

ok_all = True
def report(name, ok, detail=""):
    global ok_all
    ok_all = ok_all and bool(ok)
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))

s = 0.8; t = math.sqrt(1 - s * s); theta = 0.4; L = 2
b = [theta + (1 - theta) * l / L for l in range(L + 1)]      # b[0]=theta, b[1], b[2]=1
omega = (1 - theta) / L
xs = np.array([0.0, 1.2, 0.7]); xis = np.array([1.0, 0.5, -0.8])
vs = np.array([0.3, -0.5, 1.0]); cs = np.array([0.0, 0.2, -0.1])
E22 = np.diag([0.0, 1.0])

NG, NZ = 40, 18
gx, gw = np.polynomial.hermite_e.hermegauss(NG); gw = gw / gw.sum()
zx, zw = np.polynomial.hermite_e.hermegauss(NZ); zw = zw / zw.sum()
Z2 = np.array([[a, c] for a in zx for c in zx]); W2d = np.array([a * c for a in zw for c in zw])

def sqrtm_psd(S):
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(np.maximum(w, 0))) @ V.T

def model(csig, dy1, dy2, shift=(0.0, 0.0), B1=None, B2=None, full=True):
    """Return Phi and (optionally) all full-law quantities. dy_l are the 2x2 increments Delta y_l
    (increment covariance 2 Delta y_l). B1, B2 override the amplitude matrices."""
    if B1 is None: B1 = sqrtm_psd(2 * dy1)
    if B2 is None: B2 = sqrtm_psd(2 * dy2)
    g = math.sqrt(csig) * gx                                  # (G,)
    Y1 = Z2 @ B1.T                                            # (N,2) level-1 increment values
    Y2 = Z2 @ B2.T
    Yx = shift[0] + Y1[None, :, None, 0] + Y2[None, None, :, 0]          # (1,N,N)
    Yw = shift[1] + Y1[None, :, None, 1] + Y2[None, None, :, 1]
    G = g[:, None, None]
    # configuration axis last
    w = (vs - t * G[..., None] * xis - Yw[..., None]) / (s * s)          # (G,N,N,S)
    H = -(s * s) * w ** 2 / 2 + Yx[..., None] * xs + cs
    F2 = special.logsumexp(H, axis=-1)                                    # (G,N,N)
    if not full:
        F1 = special.logsumexp(F2 + np.log(W2d)[None, None, :], axis=2)
        F0 = special.logsumexp(b[1] * F1 + np.log(W2d)[None, :], axis=1) / b[1]
        return special.logsumexp(theta * F0 + np.log(gw)) / theta
    pi = np.exp(H - F2[..., None])
    P = np.stack([np.broadcast_to(xs, w.shape), w], axis=-1)            # (G,N,N,S,2)
    m2 = (pi[..., None] * P).sum(axis=3)                                 # (G,N,N,2)
    S2 = (pi[..., None, None] * P[..., :, None] * P[..., None, :]).sum(axis=3)   # E[pp^T|F2]
    F1 = special.logsumexp(F2 + np.log(W2d)[None, None, :], axis=2)      # (G,N)
    Wt2 = np.exp(F2 - F1[..., None]) * W2d[None, None, :]                 # tilt of level 2 (b2=1)
    m1 = (Wt2[..., None] * m2).sum(axis=2)                                # (G,N,2)
    F0 = special.logsumexp(b[1] * F1 + np.log(W2d)[None, :], axis=1) / b[1]   # (G,)
    Wt1 = np.exp(b[1] * (F1 - F0[:, None])) * W2d[None, :]
    m0 = (Wt1[..., None] * m1).sum(axis=1)                                # (G,2)
    Phi = special.logsumexp(theta * F0 + np.log(gw)) / theta
    Wt0 = np.exp(theta * F0 - theta * Phi) * gw
    def Efull(X):   # X with shape (G,N,N,...) ; returns full-law expectation
        a = (Wt2.reshape(Wt2.shape + (1,) * (X.ndim - 3)) * X).sum(axis=2)
        a = (Wt1.reshape(Wt1.shape + (1,) * (a.ndim - 2)) * a).sum(axis=1)
        return (Wt0.reshape(Wt0.shape + (1,) * (a.ndim - 1)) * a).sum(axis=0)
    out = dict(Phi=Phi, F0=F0, F1=F1, F2=F2, m0=m0, m1=m1, m2=m2, S2=S2, pi=pi, P=P, w=w, H=H,
               Wt0=Wt0, Wt1=Wt1, Wt2=Wt2, Efull=Efull, B1=B1, B2=B2, g=g)
    return out

csig = 0.6
dy1 = np.array([[0.30, 0.10], [0.10, 0.25]])
dy2 = np.array([[0.20, -0.05], [-0.05, 0.35]])
M = model(csig, dy1, dy2)
Ef = M['Efull']
# full-law second moments
EQ2 = Ef(M['S2']) - E22 / (s * s)           # E Q_L
EQ1 = (M['Wt0'][:, None, None, None] * M['Wt1'][..., None, None] * np.einsum('gni,gnj->gnij', M['m1'], M['m1'])).sum((0, 1))
EQ0 = (M['Wt0'][:, None, None] * np.einsum('gi,gj->gij', M['m0'], M['m0'])).sum(axis=0)
Ts = [np.array([[1.0, 0], [0, 0]]), np.array([[0, 0], [0, 1.0]]), np.array([[0, 1.0], [1.0, 0]])]
h = 1e-5

# (3): d Phi / d Delta y_k in direction T = T : (E Q_L - omega sum_{l=k}^{L-1} E Q_l)
err = 0.0
for k, (Gk) in enumerate([EQ2 - omega * EQ1, EQ2], start=1):
    for T in Ts:
        if k == 1:
            fp = model(csig, dy1 + h * T, dy2, full=False); fm = model(csig, dy1 - h * T, dy2, full=False)
        else:
            fp = model(csig, dy1, dy2 + h * T, full=False); fm = model(csig, dy1, dy2 - h * T, full=False)
        fd = (fp - fm) / (2 * h)
        err = max(err, abs(fd - np.sum(T * Gk)))
report("(3) field derivative = E Q_L - omega sum_{l>=k} E Q_l (finite differences)", err < 1e-6, "max err %.2e" % err)

# (4) analogue for the root signal: dPhi/dc = 1/2 { E[H_gg + H_g^2] - omega sum_{l=0}^{L-1} E (E[H_g|F_l])^2 }
Hg = t * xis * M['w']                         # dH/dg per configuration
Hgg = -(t * xis) ** 2 / (s * s) * np.ones_like(M['w'])
pi = M['pi']
termT = Ef((pi * (Hgg + Hg ** 2)).sum(axis=-1))
mg2 = (pi * Hg).sum(axis=-1)                                           # E[H_g|F_2]
mg1 = (M['Wt2'] * mg2).sum(axis=2)                                     # E[H_g|F_1]
mg0 = (M['Wt1'] * mg1).sum(axis=1)                                     # E[H_g|F_0]
E1 = (M['Wt0'][:, None] * (M['Wt1'] * mg1 ** 2)).sum()
E0 = (M['Wt0'] * mg0 ** 2).sum()
formula = 0.5 * (termT - omega * (E0 + E1))
fd = (model(csig + h, dy1, dy2, full=False) - model(csig - h, dy1, dy2, full=False)) / (2 * h)
report("(4)-type signal derivative with root power theta (finite differences)", abs(fd - formula) < 1e-6,
       "fd %.9f formula %.9f" % (fd, formula))

# Lemma 4.1, field identity (n = 1):  E[Y_w w] = -2 s^{-2} y_L^{ww} + 2 sum_l [dy_l^{ww} B_l(w,w) + dy_l^{wx} B_l(w,x)]
# with B_l(U,V) = E UV - omega sum_{h=l}^{L-1} E(E[U|F_h] E[V|F_h])
Yw_full = (Z2 @ M['B1'].T)[None, :, None, 1] + (Z2 @ M['B2'].T)[None, None, :, 1]
lhs = Ef((pi * (Yw_full[..., None] * M['w'])).sum(axis=-1))
def Bform(Ufun, Vfun, l):
    # Ufun, Vfun: per-config arrays (G,N,N,S)
    EUV = Ef((pi * Ufun * Vfun).sum(axis=-1))
    u2 = (pi * Ufun).sum(-1); v2 = (pi * Vfun).sum(-1)
    u1 = (M['Wt2'] * u2).sum(2); v1 = (M['Wt2'] * v2).sum(2)
    u0 = (M['Wt1'] * u1).sum(1); v0 = (M['Wt1'] * v1).sum(1)
    cond = {0: (M['Wt0'] * u0 * v0).sum(), 1: (M['Wt0'][:, None] * M['Wt1'] * u1 * v1).sum()}
    return EUV - omega * sum(cond[hh] for hh in range(l, L))
Wc = M['w']; Xc = np.broadcast_to(xs, Wc.shape)
yL = dy1 + dy2
rhs = -2 * yL[1, 1] / (s * s)
for l, dyl in [(1, dy1), (2, dy2)]:
    # increment l is integrated at level l; its B form starts at h = l (levels l..L-1)
    rhs += 2 * (dyl[1, 1] * Bform(Wc, Wc, l) + dyl[0, 1] * Bform(Wc, Xc, l))
report("Lemma 4.1 field integration-by-parts identity", abs(lhs - rhs) < 1e-8, "lhs %.9f rhs %.9f" % (lhs, rhs))

# Lemma 4.1, signal identity: E[z w] = -t^2 c s^{-2} E xi^2 + t^2 c B_0(xi w, xi w)
z = t * M['g'][:, None, None, None] * xis
lhs = Ef((pi * z * Wc).sum(-1))
XI = np.broadcast_to(xis, Wc.shape)
rhs = -t * t * csig / (s * s) * Ef((pi * XI ** 2).sum(-1)) + t * t * csig * Bform(XI * Wc, XI * Wc, 0)
report("Lemma 4.1 signal integration-by-parts identity", abs(lhs - rhs) < 1e-8, "lhs %.9f rhs %.9f" % (lhs, rhs))
# B forms between theta and 1
vals = [Bform(Wc, Wc, l) / Ef((pi * Wc * Wc).sum(-1)) for l in range(L)]
report("Lemma 4.1 forms B_l lie in [theta, 1]", all(theta - 1e-12 <= v <= 1 + 1e-12 for v in vals),
       "ratios " + ", ".join("%.4f" % v for v in vals))

# Lemma 4.2 / Section 4.4: m_0 = grad_Y F_0 and K_0 = Hess_Y F_0 by finite differences in a constant
# field shift; then E[V_1] = T:E[A_0], A_0 = K_0 + b_1 m_0 m_0^T;  E[V_2] = E[T:Q_L];
# E A_1 - E A_0 = omega E Q_1, A_1 = K_1 + b_2 m_1 m_1^T; and K_l >= theta V_l - s^{-2} E22.
hs = 1e-4
def F0_shift(sh):
    Mx = model(csig, dy1, dy2, shift=sh)
    return Mx['F0'], Mx['F1']
base0, base1 = M['F0'], M['F1']
grad0 = np.zeros((NG, 2)); hess0 = np.zeros((NG, 2, 2)); grad1 = np.zeros(base1.shape + (2,)); hess1 = np.zeros(base1.shape + (2, 2))
e = [np.array([1.0, 0]), np.array([0, 1.0])]
cache = {}
for i in range(2):
    for sgn in (1, -1):
        cache[(i, sgn)] = F0_shift(tuple(sgn * hs * e[i]))
    grad0[:, i] = (cache[(i, 1)][0] - cache[(i, -1)][0]) / (2 * hs)
    grad1[..., i] = (cache[(i, 1)][1] - cache[(i, -1)][1]) / (2 * hs)
    hess0[:, i, i] = (cache[(i, 1)][0] - 2 * base0 + cache[(i, -1)][0]) / hs ** 2
    hess1[..., i, i] = (cache[(i, 1)][1] - 2 * base1 + cache[(i, -1)][1]) / hs ** 2
pp = F0_shift((hs, hs)); mm = F0_shift((-hs, -hs))
hess0[:, 0, 1] = hess0[:, 1, 0] = ((pp[0] - 2 * base0 + mm[0]) / hs ** 2 - hess0[:, 0, 0] - hess0[:, 1, 1]) / 2
hess1[..., 0, 1] = hess1[..., 1, 0] = ((pp[1] - 2 * base1 + mm[1]) / hs ** 2 - hess1[..., 0, 0] - hess1[..., 1, 1]) / 2
report("m_l = grad_Y F_l = E[p|F_l] (l=0,1)", max(np.abs(grad0 - M['m0']).max(), np.abs(grad1 - M['m1']).max()) < 1e-6,
       "max err %.2e" % max(np.abs(grad0 - M['m0']).max(), np.abs(grad1 - M['m1']).max()))
A0 = hess0 + b[1] * np.einsum('gi,gj->gij', M['m0'], M['m0'])
A1 = hess1 + b[2] * np.einsum('gni,gnj->gnij', M['m1'], M['m1'])
EA0 = (M['Wt0'][:, None, None] * A0).sum(0)
EA1 = (M['Wt0'][:, None, None, None] * M['Wt1'][..., None, None] * A1).sum((0, 1))
EQ1b = (M['Wt0'][:, None, None, None] * M['Wt1'][..., None, None] * np.einsum('gni,gnj->gnij', M['m1'], M['m1'])).sum((0, 1))
err_rec = np.abs((EA1 - EA0) - omega * EQ1b).max()
report("Lemma 4.2 recursion E A_k - E A_{k-1} = omega E Q_k (k=1)", err_rec < 1e-4, "max err %.2e" % err_rec)
# V at level 1 and 2:  V = p . (T B^{-T} zeta)
p_cfg = M['P']                                                     # (G,N,N,S,2)
err_v = 0.0
for T in Ts:
    for lev, Bm in [(1, M['B1']), (2, M['B2'])]:
        vec = Z2 @ (T @ np.linalg.inv(Bm).T).T                     # (N,2)  T B^{-T} zeta
        if lev == 1:
            Vc = (p_cfg * vec[None, :, None, None, :]).sum(-1)
        else:
            Vc = (p_cfg * vec[None, None, :, None, :]).sum(-1)
        EV = Ef((pi * Vc).sum(-1))
        target = np.sum(T * EA0) if lev == 1 else np.sum(T * EQ2)
        err_v = max(err_v, abs(EV - target))
report("Lemma 4.2: E V_k = T:E A_{k-1} (k=1) and E V_L = E T:Q_L (terminal)", err_v < 1e-4, "max err %.2e" % err_v)
# K_l >= theta V_l - s^{-2} E22 at every grid point (l = 0, 1)
S2 = M['S2']
Ep1 = (M['Wt2'][..., None, None] * S2).sum(2)        # E[pp^T|F_1]
V1 = Ep1 - np.einsum('gni,gnj->gnij', M['m1'], M['m1'])
Ep0 = (M['Wt1'][..., None, None] * Ep1).sum(1)
V0 = Ep0 - np.einsum('gi,gj->gij', M['m0'], M['m0'])
mins = min(np.linalg.eigvalsh(hess0 - theta * V0 + E22 / s ** 2).min(), np.linalg.eigvalsh(hess1 - theta * V1 + E22 / s ** 2).min())
report("Section 4.4: K_l - theta V_l + s^{-2}E22 >= 0", mins > -1e-4, "min eigenvalue %.3e" % mins)
# regression bound at level 1 given F_0 (each g node): E[|m_1 - m_0|^2 | F_0] >= tr[H((BB^T)^{-1}+b_1 H)^{-1}H], H = K_0
B1 = M['B1']; Minv = np.linalg.inv(B1 @ B1.T)
worst = np.inf
for gi in range(NG):
    Hm = hess0[gi]
    lhs = (M['Wt1'][gi][:, None] * (M['m1'][gi] - M['m0'][gi]) ** 2).sum()
    rhs = np.trace(Hm @ np.linalg.inv(Minv + b[1] * Hm) @ Hm)
    worst = min(worst, lhs - rhs)
report("Section 4.4 regression lower bound (level 1, all g nodes)", worst > -1e-5, "min(lhs-rhs) %.2e" % worst)

# Lemma 4.2 Jensen step: P(z)-P(0) >= theta^{-1} log E_0 exp(theta(H(z)-H(0))) along the exact segment
# B(z) = B (I + 2z B^{-1} T B^{-T})^{1/2} at level k; and semiconvexity Phi'' >= theta E[H''].
def Bz(Bm, T, zz):
    Bi = np.linalg.inv(Bm)
    return Bm @ sqrtm_psd(np.eye(2) + 2 * zz * Bi @ T @ Bi.T)
ok = True; det = []
for T in Ts:
    for lev in (1, 2):
        for zz in (0.05, -0.05, 0.15):
            if lev == 1:
                Mz = model(csig, dy1, dy2, B1=Bz(M['B1'], T, zz), B2=M['B2'], full=False)
                Yz = Z2 @ Bz(M['B1'], T, zz).T - Z2 @ M['B1'].T
                dYx = Yz[None, :, None, 0]; dYw = Yz[None, :, None, 1]
            else:
                Mz = model(csig, dy1, dy2, B1=M['B1'], B2=Bz(M['B2'], T, zz), full=False)
                Yz = Z2 @ Bz(M['B2'], T, zz).T - Z2 @ M['B2'].T
                dYx = Yz[None, None, :, 0]; dYw = Yz[None, None, :, 1]
            wz = M['w'] - dYw[..., None] / (s * s)
            Hz = -(s * s) * wz ** 2 / 2 + (dYx[..., None]) * xs   # change of H (old Y_x part cancels)
            dH = Hz - (-(s * s) * M['w'] ** 2 / 2)
            rhs = math.log(Ef((pi * np.exp(theta * dH)).sum(-1))) / theta
            lhs = Mz - M['Phi']
            det.append(lhs - rhs)
            ok = ok and lhs >= rhs - 1e-9
report("Lemma 4.2 Jensen lower bound P(z)-P(0) >= theta^{-1} log E e^{theta(H(z)-H(0))}", ok, "min gap %.2e" % min(det))
ok = True; gaps = []
hz = 1e-3
for T in Ts:
    for lev in (1, 2):
        Bm = M['B1'] if lev == 1 else M['B2']
        vals = []
        for zz in (-hz, 0.0, hz):
            if lev == 1: vals.append(model(csig, dy1, dy2, B1=Bz(Bm, T, zz), B2=M['B2'], full=False))
            else: vals.append(model(csig, dy1, dy2, B1=M['B1'], B2=Bz(Bm, T, zz), full=False))
        d2 = (vals[0] - 2 * vals[1] + vals[2]) / hz ** 2
        # E[H''] at z=0: H'' = p . Y'' - s^{-2} |Y'_w|^2 with Y' = T B^{-T} zeta, Y'' = d2/dz2 B(z) zeta at 0
        Bi = np.linalg.inv(Bm); Mx = Bi @ T @ Bi.T
        Ypp = Z2 @ (Bm @ (-Mx @ Mx)).T                      # second derivative of B(I+2zMx)^{1/2} at 0 is -B Mx^2
        Yp = Z2 @ (T @ Bi.T).T
        if lev == 1:
            Hpp = (p_cfg * Ypp[None, :, None, None, :]).sum(-1) - (Yp[None, :, None, None, 1] ** 2) / s ** 2
        else:
            Hpp = (p_cfg * Ypp[None, None, :, None, :]).sum(-1) - (Yp[None, None, :, None, 1] ** 2) / s ** 2
        EHpp = Ef((pi * Hpp).sum(-1))
        gaps.append(d2 - EHpp)       # Phi'' (normalized by theta already in Phi) >= E[H'']
        ok = ok and d2 >= EHpp - 1e-4
report("Section 4.2 semiconvexity: Phi'' >= E[H''] along the exact segment", ok, "min gap %.2e" % min(gaps))

# Section 4.5: last-increment integration at b_L = 1
ok = True
fx, fw = np.polynomial.hermite_e.hermegauss(80); fw = fw / fw.sum()   # finer grid for this check
Z2f = np.array([[a, c] for a in fx for c in fx]); W2f = np.array([a * c for a in fw for c in fw])
for (dxx, dxw, dww) in [(0.2, 0.05, 0.3), (0.5, -0.2, 0.1), (0.01, 0.0, 0.7)]:
    Dm = np.array([[dxx, dxw], [dxw, dww]]); Bm = sqrtm_psd(2 * Dm)
    for (xv, vv) in [(0.0, 0.3), (1.3, -0.4), (0.6, 2.0)]:
        Zs = Z2f @ Bm.T
        lhs = (W2f * np.exp(Zs[:, 0] * xv - (vv - Zs[:, 1]) ** 2 / (2 * s * s))).sum()
        S_ = s * s + 2 * dww
        rhs = math.sqrt(s * s / S_) * math.exp(dxx * xv * xv - (vv - 2 * dxw * xv) ** 2 / (2 * S_))
        ok = ok and abs(lhs - rhs) < 1e-9 * max(1, rhs)
report("Section 4.5 terminal integration: variance s^2+2dy^ww, score shift 2dy^xw x, factor e^{dy^xx x^2}", ok)

# Section 4.6: E[a w] = -1 on an inactive ray, w = (v - a)/sigma^2, density ~ exp(-(v-a)^2/(2 sigma^2)) on a>=0
ok = True
for sig in (0.3, 1.0, 2.0):
    for vv in (-3.0, 0.0, 1.5):
        f = lambda a: math.exp(-(vv - a) ** 2 / (2 * sig * sig))
        Z = integrate.quad(f, 0, np.inf)[0]
        val = integrate.quad(lambda a: a * (vv - a) / sig ** 2 * f(a), 0, np.inf)[0] / Z
        ok = ok and abs(val + 1) < 1e-8
report("Section 4.6 slack identity E[a w] = -1", ok)

print("RESULT: PASS" if ok_all else "RESULT: FAIL")

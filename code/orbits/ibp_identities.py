"""The finite-size Gaussian integration-by-parts identities of Lemma 15.2 and Lemma 15.4 and the translation
derivative of Lemma 15.6, in a model with one block per side, D = n = 3, no fields (simulation, 200,000 samples).
Does not check: anything exactly; a Monte Carlo test.

Usage: python3 -I -B ibp_identities.py   (run without -O: the checks are assertions)
"""
import itertools
import numpy as np

rng = np.random.default_rng(20261218)
n = D = 3
theta, t, r = 0.55, 0.8, -0.45
h0 = 1.0 - theta
a = np.array([0.7, 1.3])
m = np.array([0.9, 1.2])
xt = [np.array([0.6, -0.1, -0.5]), np.array([-0.7, 0.2, 0.5])]       # zero block sums
ellv = [np.array([0.5, -0.3, 0.9]), np.array([-0.4, 0.8, 0.1])]       # letter functions

perms = list(itertools.permutations(range(3)))                         # words: letter at site
W = len(perms)


def letters(vals):
    return np.array([[vals[p[s]] for s in range(3)] for p in perms])   # (W, D)


def run(mvec, N, seed):
    g = np.random.default_rng(seed)
    G1 = g.standard_normal((N, D, D)) / np.sqrt(D)
    G2 = g.standard_normal((N, D, D)) / np.sqrt(D)
    M1 = G1
    M2 = r * np.transpose(G1, (0, 2, 1)) + np.sqrt(1 - r * r) * G2
    X1 = mvec[0] + letters(xt[0])          # (W,D) strategy of side 1 per word
    X2 = mvec[1] + letters(xt[1])
    L1 = letters(ellv[0]); L2 = letters(ellv[1])
    V1 = t * np.einsum('kab,wb->kwa', M1, X2)      # depends on side-2 word: (N,W2,D)
    V2 = t * np.einsum('kab,wb->kwa', M2, X1)      # depends on side-1 word: (N,W1,D)
    # H[k,w1,w2]
    H = (np.einsum('ua,kwa->kuw', L1, V1) - 0.5 * a[0] * np.sum(V1 ** 2, -1)[:, None, :]
         + np.einsum('wa,kua->kuw', L2, V2) - 0.5 * a[1] * np.sum(V2 ** 2, -1)[:, :, None])
    Hmax = H.max(axis=(1, 2), keepdims=True)
    E = np.exp(H - Hmax)
    Zs = E.sum(axis=(1, 2))
    p = E / Zs[:, None, None]                      # Gibbs weights (N,W1,W2)
    logZ = np.log(Zs / (W * W)) + Hmax[:, 0, 0]
    # omega_1[k,w1,w2,a] = L1[w1,a] - a1 V1[k,w2,a]
    om1 = L1[None, :, None, :] - a[0] * V1[:, None, :, :]
    om2 = L2[None, None, :, :] - a[1] * V2[:, :, None, :]
    return dict(M1=M1, M2=M2, X1=X1, X2=X2, L1=L1, L2=L2, V1=V1, V2=V2, p=p,
                logZ=logZ, om1=om1, om2=om2)


def gibbs(p, f):            # f broadcastable to (N,W1,W2,...)
    while p.ndim < f.ndim:
        p = p[..., None]
    return np.sum(p * f, axis=(1, 2))


def tilt_stats(logZ, f):
    """ratio estimator of E[Z^th f]/E[Z^th] and its standard error"""
    lw = theta * logZ
    w = np.exp(lw - lw.max())
    w = w / w.mean()
    est = np.mean(w * f)
    se = np.std(w * f - est * w) / np.sqrt(len(f))
    return est, se


def identities(S):
    p, X1, X2, L1, L2 = S['p'], S['X1'], S['X2'], S['L1'], S['L2']
    V1, om1, om2 = S['V1'], S['om1'], S['om2']
    N2 = np.mean(X2[0] ** 2)
    out = {}
    for name, hvec in (('h=1', np.ones(3)), ('h=x1', None)):
        Hh = np.tile(hvec, (W, 1)) if hvec is not None else X1          # (W1,D)
        # LHS: <h.V_1>/D
        lhs = gibbs(p, np.einsum('ua,kwa->kuw', Hh, V1)[..., None])[:, 0] / D
        # single replica terms
        hom = np.einsum('ua,kuwa->kuw', Hh, om1) / D
        t1 = gibbs(p, (hom * N2)[..., None])[:, 0]
        hx1 = np.sum(Hh * X1, -1) / D                                     # (W1,)
        x2om2 = np.einsum('wa,kuwa->kuw', X2, om2) / D
        t3 = gibbs(p, (hx1[None, :, None] * x2om2)[..., None])[:, 0]
        # two-replica terms via matrices A_ab = <h_a x2_b>, B_ab = <om1_a x2_b>, C_ab = <x1_a om2_b>
        A = gibbs(p, Hh[None, :, None, :, None] * X2[None, None, :, None, :])
        B = gibbs(p, om1[..., :, None] * X2[None, None, :, None, :])
        C = gibbs(p, X1[None, :, None, :, None] * om2[..., None, :])
        t2 = np.sum(A * B, axis=(1, 2)) / D ** 2
        t4 = np.sum(A * C, axis=(1, 2)) / D ** 2
        rhs = t ** 2 * (t1 - h0 * t2 + r * (t3 - h0 * t4))
        out[name] = (lhs, rhs)
        # (I2): LHS via ell and score: (<h,ell_1> - <h.om_1>/D)/a_1
        hell = np.sum(Hh * L1, -1) / D
        lhs2 = (gibbs(p, (hell[None, :, None] - hom)[..., None])[:, 0]) / a[0]
        out[name + ' (score form)'] = (lhs2, rhs)
    return out


def deriv_ibp(S):
    p, X1, X2, M2, om1, om2 = S['p'], S['X1'], S['X2'], S['M2'], S['om1'], S['om2']
    ones = np.ones(D)
    # direct: (1/D) < t om_2^T M_2 1 >
    M21 = np.einsum('kba,a->kb', M2, ones)                     # (N,D)
    direct = gibbs(p, (t * np.einsum('kuwb,kb->kuw', om2, M21))[..., None])[:, 0] / D
    m1 = np.mean(X1[0])
    s1 = gibbs(p, (np.sum(om2 ** 2, -1) / D * m1)[..., None])[:, 0]
    Om2Om2 = gibbs(p, om2[..., :, None] * om2[..., None, :])  # not used; two-replica below
    # two-replica: sum_{ba} <om2_b 1_a><om2_b x1_a>  = sum_b <om2_b> <om2_b x1 . 1>/... build matrices
    P = gibbs(p, om2[..., :, None] * np.ones(D)[None, None, None, None, :])   # <om2_b 1_a>
    Q = gibbs(p, om2[..., :, None] * X1[None, :, None, None, :])              # <om2_b x1_a>
    s2 = np.sum(P * Q, axis=(1, 2)) / D ** 2
    # r-part: sum_{ba} <om2_b 1_a om1_a x2_b> and two-replica <om2_b 1_a><om1_a x2_b>
    s3 = gibbs(p, (np.sum(om2 * X2[None, None, :, :], -1) * np.sum(om1, -1) / D ** 2)[..., None])[:, 0]
    R = gibbs(p, om1[..., None, :] * X2[None, None, :, :, None])             # <x2_b om1_a> as [b,a]
    s4 = np.sum(P * R, axis=(1, 2)) / D ** 2
    ibp = -a[1] * t ** 2 * m1 + t ** 2 * (s1 - h0 * s2 + r * (s3 - h0 * s4))
    return direct, ibp


def batch_scalars(mvec, N, seed, nb=10):
    """process nb batches of N samples; return dict of per-sample scalar arrays"""
    acc = {}
    for bi in range(nb):
        S = run(mvec, N, seed * 1000 + bi)
        vals = {'logZ': S['logZ']}
        for name, (lhs, rhs) in identities(S).items():
            vals['L:' + name] = lhs
            vals['R:' + name] = rhs
        d, ib = deriv_ibp(S)
        vals['L:dm1'] = d
        vals['R:dm1'] = ib
        for k, v in vals.items():
            acc.setdefault(k, []).append(v)
        del S
    return {k: np.concatenate(v) for k, v in acc.items()}


def pressure(mvec, N, seed, nb=10):
    lz = []
    for bi in range(nb):
        lz.append(run(mvec, N, seed * 1000 + bi)['logZ'])
    lz = theta * np.concatenate(lz)
    return (np.log(np.mean(np.exp(lz - lz.max()))) + lz.max()) / (D * theta)


def main():
    N, nb, seed = 20000, 10, 7
    A = batch_scalars(m, N, seed, nb)
    ok = True
    lines = []
    names = [k[2:] for k in A if k.startswith('L:')]
    for name in names:
        lhs, rhs = A['L:' + name], A['R:' + name]
        est, se = tilt_stats(A['logZ'], lhs - rhs)
        L, _ = tilt_stats(A['logZ'], lhs)
        z = est / se if se > 0 else 0.0
        lines.append(f"{name:22s} E_th[LHS]={L:+.5f}  E_th[LHS-RHS]={est:+.2e}  se={se:.1e}  z={z:+.2f}")
        ok &= abs(z) < 4.5
    Dv, _ = tilt_stats(A['logZ'], A['L:dm1'])
    dlt = 1e-4
    fd = (pressure(m + np.array([dlt, 0]), N, seed, nb) - pressure(m - np.array([dlt, 0]), N, seed, nb)) / (2 * dlt)
    lines.append(f"dm1: finite difference of sample pressure = {fd:+.7f}, sample tilted direct derivative = {Dv:+.7f}")
    ok &= abs(fd - Dv) < 1e-6
    for lab, est, se, z in negative_controls():
        lines.append(f"negative control ({lab}): E_th[LHS-RHS]={est:+.3e}  se={se:.1e}  z={z:+.1f}  (must be rejected)")
        ok &= abs(z) > 20
    for l in lines:
        print(l)
    print("Monte Carlo test (200000 samples) of exact finite-size identities; |z| < 4.5 required;")
    print("the finite-difference line is exact on the sample (common random numbers).")
    print("RESULT: PASS" if ok else "RESULT: FAIL")



def negative_controls():
    """the test must reject wrong coefficients: h0 -> 1 and r -> -r in the RHS"""
    global h0, r
    res = []
    base_h0, base_r = h0, r
    for lab, nh0, nr_in_rhs in (('h0 replaced by 1', 1.0, base_r), ('sign of r term flipped', base_h0, -base_r)):
        # the model keeps the true r; only the coefficient in the identity is changed
        acc_l, acc_r, acc_z = [], [], []
        for bi in range(10):
            S = run(m, 20000, 7000 + bi)
            h0 = nh0
            r_true = r
            r = nr_in_rhs
            out = identities(S)
            r = r_true
            h0 = base_h0
            lhs, rhs = out['h=x1']
            acc_l.append(lhs); acc_r.append(rhs); acc_z.append(S['logZ'])
        lhs = np.concatenate(acc_l); rhs = np.concatenate(acc_r); lz = np.concatenate(acc_z)
        est, se = tilt_stats(lz, lhs - rhs)
        res.append((lab, est, se, est / se))
    return res


if __name__ == '__main__':
    main()

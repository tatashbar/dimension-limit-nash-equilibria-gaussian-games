"""The Gaussian example of Section 21: 1 - tau q = s^2/h, the bound on E tanh^2 V, the two integration by parts
identities, the limits as n grows and the integral t^2/(4s^2), by quadrature at high precision.
Does not check: anything about the count (the example factors at fixed block size).

Usage: python3 -I -B gaussian_example.py   (run without -O: the checks are assertions)
"""
import numpy as np
import mpmath as mp


def moments(n, lam, u, s2):
    t2 = 1 - s2; t = np.sqrt(t2)
    tau = 1 - lam; h = s2 + tau * t2
    q = t2 / h; a = t / (np.sqrt(2) * h)
    kap = (1 - tau * q) / (lam * a * a * n)      # Gaussian factor in V
    bet = tau / lam
    # grid in V: tails from both factors
    Vmax = min(60.0 / np.sqrt(kap), 80.0 / bet + 40.0) + 20
    V = np.linspace(-Vmax, Vmax, 400001); dV = V[1] - V[0]
    logp = -kap * V ** 2 / 2 - bet * (np.abs(V) + np.log1p(np.exp(-2 * np.abs(V))) - np.log(2))
    p = np.exp(logp - logp.max()); p /= p.sum() * dV
    E = lambda x: (p * x).sum() * dV
    w = V / (a * np.sqrt(n))
    th = np.tanh(V)
    g = -q * w + a * np.sqrt(n) * th
    F2 = -q + a * a * n * (1 - th ** 2)
    out = dict(q=q, a=a, tau=tau, h=h, oneminus=1 - tau * q, s2h=s2 / h)
    out['Eth2'] = E(th ** 2); out['rhs_ii'] = lam - (1 - tau * q) / (a * a * n) * E(V * th)
    out['lhs_iii'] = E(F2 - bet * g ** 2); out['rhs_iii'] = E(w * g) / lam
    out['Eg2n'] = E(g ** 2) / n; out['EF2n'] = E(F2) / n
    # conditional expectation given Y: coarse-grain the V grid for the kernel
    sel = slice(None, None, 200)
    Vc = V[sel]; pc = p[sel] * dV * 200; wc = w[sel]; gc = g[sel]
    pc /= pc.sum()
    sig = np.sqrt(lam * (1 - u))
    ys = np.linspace(np.sqrt(u) * wc.min() - 10 * sig, np.sqrt(u) * wc.max() + 10 * sig, 6001); dy = ys[1] - ys[0]
    K = np.exp(-(ys[:, None] - np.sqrt(u) * wc[None, :]) ** 2 / (2 * sig * sig)) / np.sqrt(2 * np.pi * sig * sig)
    den = K @ pc; num = K @ (pc * gc)
    Econd2 = (num ** 2 / np.maximum(den, 1e-300)).sum() * dy
    out['Econd2n'] = Econd2 / n
    out['contrib'] = (E(g ** 2) - Econd2) / (2 * n * lam)
    out['bound'] = q * q / (n * (1 - tau * q)) + a * a
    out['Ew2'] = E(w ** 2)
    return out


def main():
    ok = True
    s2 = 0.55
    for lam, u in [(0.3, 0.5), (0.7, 0.2), (0.5, 0.9)]:
        print(f"lambda={lam} u={u} s^2={s2}")
        for n in (4, 16, 64, 256, 1024, 4096):
            o = moments(n, lam, u, s2)
            ii = abs(o['Eth2'] - o['rhs_ii']); iii = abs(o['lhs_iii'] - o['rhs_iii'])
            print(f"  n={n:5d}: (i) {abs(o['oneminus']-o['s2h']):.1e}  Etanh^2={o['Eth2']:.6f}(<=lam:{o['Eth2']<=lam+1e-9}) (ii)err={ii:.1e} (iii)err={iii:.1e}"
                  f"  Eg^2/n={o['Eg2n']:.5f}[a^2lam={o['a']**2*lam:.5f}]  EF''/n={o['EF2n']:.5f}[a^2tau={o['a']**2*o['tau']:.5f}]"
                  f"  E|E[g|Y]|^2/n={o['Econd2n']:.5f}  contrib={o['contrib']:.5f}[a^2/2={o['a']**2/2:.5f}, bound {o['bound']:.4f}]")
            if ii > 1e-6 or iii > 1e-6 * max(1, abs(o['rhs_iii'])) or o['Eth2'] > lam + 1e-9 or o['contrib'] > o['bound'] + 1e-9 or abs(o['oneminus'] - o['s2h']) > 1e-12:
                ok = False
        if not abs(o['contrib'] - o['a'] ** 2 / 2) < 0.05 * o['a'] ** 2:
            ok = False
    mp.mp.dps = 30
    for s2 in (mp.mpf('0.55'), mp.mpf('0.2')):
        t2 = 1 - s2
        I = mp.quad(lambda l: t2 / (4 * (s2 + (1 - l) * t2) ** 2), [0, 1])
        print(f"(vi) s^2={s2}: integral={I}  t^2/(4s^2)={t2/(4*s2)}  diff={I - t2/(4*s2)}")
        if abs(I - t2 / (4 * s2)) > mp.mpf(10) ** -25:
            ok = False
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == '__main__':
    main()

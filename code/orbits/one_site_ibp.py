"""Lemma 16.2 and Lemma 16.3 in a one-site model with two Gaussian levels, caps and the potential V = delta x^{3/2}:
the field integration by parts identity in all four entries, E Y = 2 y E(varsigma), the three ray identities and the
prefix score formula, by quadrature (30^2 Gauss-Hermite points per level, 120 Gauss-Legendre points per ray).
Does not check: anything exactly; a quadrature test.

Usage: python3 -I -B one_site_ibp.py   (run without -O: the checks are assertions)
"""
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from numpy.polynomial.legendre import leggauss

theta, s2, B, G, delta, u, L, H = 0.4, 0.5, 0.2, -0.3, 0.1, 0.4, 3.0, 3.0
C1 = np.array([[0.30, 0.10], [0.10, 0.25]])
C2 = np.array([[0.20, -0.05], [-0.05, 0.30]])

ng = 30
xi, wi = hermegauss(ng); wi = wi/wi.sum()
X1, X2 = np.meshgrid(xi, xi, indexing='ij'); W2 = np.outer(wi, wi)
std = np.stack([X1.ravel(), X2.ravel()], 1); wstd = W2.ravel()
Z1 = std @ np.linalg.cholesky(C1).T      # (N,2)
Z2 = std @ np.linalg.cholesky(C2).T
N = len(wstd)

# spin quadrature: x = w^2 to smooth x^{3/2}
nq = 120
gx, gw = leggauss(nq)
wv = (gx + 1)/2*np.sqrt(L); xs = wv**2; xw = gw/2*np.sqrt(L)*2*wv
av = (gx + 1)/2*H; aw = gw/2*H
const = -0.5*np.log(2*np.pi*s2)
V = lambda x: delta*x**1.5
Vp = lambda x: 1.5*delta*x**0.5

def site(Y):
    """Y: (...,2). Returns log integral and conditional moments given Y."""
    yx = Y[..., 0:1]; yw = Y[..., 1:2]
    ea = B + G*xs**2 + V(xs) + yx*xs - (u - yw)**2/(2*s2) + const     # active, (...,nq)
    ei = -(u - av - yw)**2/(2*s2) + const                              # inactive
    m = np.maximum(ea.max(-1, keepdims=True), ei.max(-1, keepdims=True))
    pa = np.exp(ea - m)*xw; pi = np.exp(ei - m)*aw
    Z = pa.sum(-1) + pi.sum(-1)
    logZ = np.log(Z) + m[..., 0]
    pa /= Z[..., None]; pi /= Z[..., None]
    om_a = (u - yw)/s2; om_i = (u - av - yw)/s2
    out = {}
    out['J'] = pa.sum(-1)
    out['x'] = (pa*xs).sum(-1)
    out['om'] = (pa*om_a).sum(-1) + (pi*om_i).sum(-1)
    out['xx'] = (pa*xs**2).sum(-1)
    out['xom'] = (pa*xs*om_a).sum(-1)
    out['omom'] = (pa*om_a**2).sum(-1) + (pi*om_i**2).sum(-1)
    out['a'] = (pi*av).sum(-1)
    out['aom'] = (pi*av*om_i).sum(-1)
    out['xVp'] = (pa*xs*Vp(xs)).sum(-1)
    # densities at the ends (conditional, unnormalized by tilt over Y)
    eL = B + G*L**2 + V(L) + yx[..., 0]*L - (u - yw[..., 0])**2/(2*s2) + const
    e0a = B - (u - yw[..., 0])**2/(2*s2) + const
    eH = -(u - H - yw[..., 0])**2/(2*s2) + const
    e0i = -(u - yw[..., 0])**2/(2*s2) + const
    out['lL'] = np.exp(eL - logZ); out['l0'] = np.exp(e0a - logZ)
    out['dH'] = np.exp(eH - logZ); out['d0'] = np.exp(e0i - logZ)
    return logZ, out

Y = Z1[:, None, :] + Z2[None, :, :]                 # (N,N,2)
F2, mom = site(Y)
F1 = np.log((wstd[None, :]*np.exp(F2)).sum(1))       # power one at level 2
phi = np.log((wstd*np.exp(theta*F1)).sum())/theta
pi1 = wstd*np.exp(theta*F1); pi1 /= pi1.sum()
pi2 = wstd[None, :]*np.exp(F2 - F1[:, None])          # rows sum to one
PJ = pi1[:, None]*pi2                                  # joint weights over (i,j)
E = lambda A: (PJ*A).sum()

m1x = (pi2*mom['x']).sum(1); m1om = (pi2*mom['om']).sum(1); m1a = (pi2*mom['a']).sum(1)
P1 = np.array([[(pi1*m1x*m1x).sum(), (pi1*m1x*m1om).sum()],
               [(pi1*m1x*m1om).sum(), (pi1*m1om*m1om).sum()]])
Ps = np.array([[E(mom['xx']), E(mom['xom'])], [E(mom['xom']), E(mom['omom'])]])
y1 = C1/2; ys = (C1 + C2)/2
Bpair = lambda f1, fs, g1, gs: fs*gs - (1 - theta)*f1*g1

ok = True
def check(name, lhs, rhs, tol=1e-7):
    global ok
    good = abs(lhs - rhs) <= tol*max(1.0, abs(lhs))
    ok &= good
    print(f'{name}: lhs={lhs:.12f} rhs={rhs:.12f} diff={lhs-rhs:.2e} {"ok" if good else "FAIL"}')

Yx = Y[..., 0]; Yw = Y[..., 1]
# 1. general IBP
sig = ['x', 'om']
EYs = {('x', 'x'): E(Yx*mom['x']), ('x', 'om'): E(Yx*mom['om']),
       ('w', 'x'): E(Yw*mom['x']), ('w', 'om'): E(Yw*mom['om'])}
ai = {'x': 0, 'w': 1}; bi = {'x': 0, 'om': 1}
for (a, b), lhs in EYs.items():
    rhs = sum(2*Bpair(y1[ai[a], c], ys[ai[a], c], P1[c, bi[b]], Ps[c, bi[b]]) for c in range(2))
    if b == 'om':
        rhs += 2*ys[ai[a], 1]*(-1/s2)          # E[d_w omega] = -1/s^2
    check(f'1. E[Y_{a} {b}]', lhs, rhs)
# 2. mean field
Es = np.array([E(mom['x']), E(mom['om'])])
mean_pred = (theta*C1 + C2) @ Es
check('2. E[Y_x]', E(Yx), mean_pred[0]); check('2. E[Y_w]', E(Yw), mean_pred[1])
# 3. ray identities
p = E(mom['J'])
check('3. L l(L)', L*E(mom['lL']), p + 2*G*E(mom['xx']) + E(mom['xVp']) + E(Yx*mom['x']), 1e-6)
check('3. H d(H)', H*E(mom['dH']), 1 - p + E(mom['aom']), 1e-6)
check('3. l(0)=e^B d(0)', E(mom['l0']), np.exp(B)*E(mom['d0']))
# 4. conditional score at the prefix
pred = (u - Z1[:, 1] - m1a - C2[1, 0]*m1x)/(s2 + C2[1, 1])
err = np.max(np.abs(pred - m1om))
print(f'4. prefix score formula: max abs error {err:.2e}'); ok &= err < 1e-7
print(f'(phi = {phi:.6f}, p = {p:.6f}, E x^2 = {E(mom["xx"]):.6f})')
print('RESULT: PASS' if ok else 'RESULT: FAIL')

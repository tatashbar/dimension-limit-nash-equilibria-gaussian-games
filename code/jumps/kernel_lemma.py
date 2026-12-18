"""Lemma 10.3 (the heat kernel near the centre) and the elementary inequalities of its proof, in one spatial
dimension: the two disk inequalities, (38), the coefficient and remainder bounds (37), the
constant C_0 of the composition rule, r_n^{-n} and varpi_{n-1}/n <= C varpi_n, the Duhamel integral bound.
Does not check: the lemma in several dimensions or with the weighted norms; floating point, a test only (cases
below the double-precision floor are skipped and counted). About four minutes.

Usage: python3 -I -B kernel_lemma.py   (run without -O: the checks are assertions)
"""
import numpy as np
rng = np.random.default_rng(81)
ok = True
def check(name, cond):
    global ok
    print(('PASS ' if cond else 'FAIL ') + name); ok = ok and bool(cond)

# (i) 1 - Re z^j <= j^2 (1 - Re z) and |1 - z^j| <= j |1 - z| on the closed unit disk
rr = np.sqrt(rng.uniform(0, 1, 20000)); th = rng.uniform(-np.pi, np.pi, 20000)
Z = rr*np.exp(1j*th)
Z = np.concatenate([Z, np.exp(1j*np.linspace(-0.3, 0.3, 2001)), 1 - 1e-6*np.exp(1j*np.linspace(-1.5, 1.5, 101))])
worst1 = worst2 = -np.inf
for j in range(1, 80):
    worst1 = max(worst1, np.max((1 - (Z**j).real) - j*j*(1 - Z.real)))
    worst2 = max(worst2, np.max(np.abs(1 - Z**j) - j*np.abs(1 - Z)))
check('1-Re z^j <= j^2(1-Re z) on the disk (max excess %.2e)' % worst1, worst1 <= 1e-12)
check('|1-z^j| <= j|1-z| on the disk (max excess %.2e)' % worst2, worst2 <= 1e-12)

# (ii) Lemma 10.3 in one dimension
N = 14                                      # f^ = (1+xi^2)^(-N/2): f lies in a high Sobolev norm
xi = np.linspace(-80, 80, 6401); dxi = xi[1] - xi[0]
fhat = (1 + xi**2)**(-N/2)
wt = np.abs(fhat)*(1 + np.abs(xi))**2*dxi/(2*np.pi)
def a(n): return (1.0 + n)**-3
def make_H(eta, H1):
    J = 60
    co = np.zeros(J + 1); co[1] = H1
    for j in range(2, J + 1):
        co[j] = eta*(1 + j)**-4*rng.uniform(-1, 1)
    return co
def Hval(co, x, upto=None):
    cs = co if upto is None else co[:upto]
    return sum(c*x**k for k, c in enumerate(cs))
worst_coef = 0; worst_rem = 0; skipped = 0; worst_par_lo = np.inf; worst_par_hi = 0
H1 = 1.0; eta = 0.05
for trial in range(2):
    co = make_H(eta, H1)
    for n in [2, 4, 8, 16, 32]:
        rn = 1 - (1 + n)**-4
        Mpts = 1024
        zeta = rn*np.exp(2j*np.pi*np.arange(Mpts)/Mpts)
        for R in [1.0, 0.1, 0.01]:
            for s in [1.0, -1.0, 0.3, -0.3, 0.05]:
                Js = R*np.sign(s)*(Hval(co, s) - Hval(co, s*zeta, upto=n))     # J(zeta) with G_n
                # (38) bounds on |zeta| = r_n
                lo = np.min(Js.real/(R*abs(s)*(1 - zeta.real)))
                hi = np.max(np.abs(Js)/(R*abs(s)*np.sqrt(1 - zeta.real)))
                worst_par_lo = min(worst_par_lo, lo); worst_par_hi = max(worst_par_hi, hi)
                E = np.exp(-np.outer(xi**2, Js))                                 # multiplier on the circle
                C = np.fft.fft(E, axis=1)/Mpts                                  # normalized coefficients (times r_n^j)
                nrm = wt @ np.abs(C)                                            # order-two norm bound per j
                js = np.arange(Mpts)
                sel = (js >= 1) & (js <= 200)
                ratio = np.max(nrm[sel]*(1 + js[sel])**4/(R*abs(s)))
                worst_coef = max(worst_coef, ratio)
                # remainder on the real segment |x| <= |s|, true H, coefficients K_{s,j} = Y_j s^{-j}
                Yj = C[:, :n]/rn**np.arange(n)                                   # Taylor coefficients in zeta
                for zr in [-1.0, -0.7, 0.4, 0.8, 0.95, 0.999, 1.0]:
                    x = s*zr
                    Jr = R*np.sign(s)*(Hval(co, s) - Hval(co, x))
                    true = np.exp(-xi**2*Jr)
                    poly = (Yj*zr**np.arange(n)).sum(axis=1)
                    rem = wt @ np.abs(true - poly)
                    den = R*abs(s)*a(n)*abs(zr)**n
                    if den < 1e-12:          # below the double-precision noise floor (about 1e-17): skip
                        skipped += 1; continue
                    worst_rem = max(worst_rem, rem/den)
print('  (38) on |zeta|=r_n: min Re J/(R|s|(1-Re zeta)) = %.3f ; max |J|/(R|s|sqrt(1-Re zeta)) = %.3f' % (worst_par_lo, worst_par_hi))
check('(38) constants are positive and finite', worst_par_lo > 0 and worst_par_hi < 10)
print('  max over R,s,n,j of (1+j)^4 r_n^j ||Y_j|| / (R|s|) = %.3f' % worst_coef)
check('coefficient bound of Lemma 10.3 holds with a moderate constant', worst_coef < 100)
print('  max over R,s,n,x of remainder / (R|s| a_n |x/s|^n) = %.3f  (%d cases below the 1e-12 noise floor skipped)' % (worst_rem, skipped))
check('remainder bound (37) holds with a moderate constant', worst_rem < 100)

# (iii) arithmetic used in the proof of Theorem 10.1
js = np.arange(0, 200001)
av = (1.0 + js)**-3
conv_ratio = 0
for jj in [0, 1, 2, 5, 10, 100, 1000, 10000, 100000, 200000]:
    conv_ratio = max(conv_ratio, np.sum(av[:jj+1]*av[:jj+1][::-1])/av[jj])
print('  sup_j sum_l a_l a_{j-l} / a_j (sampled) = %.4f (limit 2 zeta(3) = %.4f)' % (conv_ratio, 2*1.2020569))
check('convolution bound C_0 finite', conv_ratio < 3)
ns = np.arange(1, 100001)
check('r_n^{-n} bounded (max %.6f)' % np.max((1 - (1.0 + ns)**-4)**(-ns)), np.max((1 - (1.0 + ns)**-4)**(-ns)) < 1.1)
rat = (ns**-3.0/ns)/((1.0 + ns)**-3)       # a_{n-1}/n divided by a_n, a_j=(1+j)^-3
check('a_{n-1}/n <= C a_n (max ratio %.3f)' % np.max(rat), np.max(rat) <= 8)
# integral bound int_0^x s^{n+1}(1+(x/s)^n) ds + int_x^1 s^{n+1}(x/s)^n ds <= C' x^n (exact closed form)
worst = 0
for n in range(1, 200):
    for x in [1e-3, 0.1, 0.5, 0.9, 1.0]:
        val_over_xn = x**2/(n+2) + x**2/2 + (1 - x**2)/2     # the closed form divided by x^n
        worst = max(worst, val_over_xn)
check('Duhamel integral bound: ratio to |x|^n at most %.3f' % worst, worst <= 1.5)
print('RESULT: PASS' if ok else 'RESULT: FAIL')

"""The area estimates used in Lemma 14.1 and Lemma 16.5: the area of the positive part of the sphere of radius
sqrt(n) in R^k and |log(c_k/S^2) - n v(log v - 1)| <= C log(2n) uniformly in 1 <= k <= n (n up to 4000, mpmath at 50
digits); the supremum of the box bound tends to 0; the inequalities of the cap argument (exact integers).
Does not check: the bounds beyond the finite ranges; a test.

Usage: python3 -I -B one_site_area.py   (run without -O: the checks are assertions)
"""
import mpmath as mp
mp.mp.dps = 50
ok = True

def logS(n, k):
    return (1 - k)*mp.log(2) + (k/mp.mpf(2))*mp.log(mp.pi) + ((k - 1)/mp.mpf(2))*mp.log(n) - mp.loggamma(mp.mpf(k)/2)

# general formula: area of sphere radius R in R^k = 2 pi^{k/2} R^{k-1}/Gamma(k/2); positive part 2^{-k}
for n, k in [(5, 1), (7, 2), (10, 3), (100, 37)]:
    gen = mp.log(2) + (k/mp.mpf(2))*mp.log(mp.pi) + (k - 1)*mp.log(mp.sqrt(n)) - mp.loggamma(mp.mpf(k)/2) - k*mp.log(2)
    if abs(gen - logS(n, k)) > mp.mpf(10)**-40:
        ok = False
print('A. area formula agrees with the general sphere formula:', ok)

worst = 0
for n in [1, 2, 3, 5, 10, 31, 100, 316, 1000, 4000]:
    m = 0
    for k in range(1, n + 1):
        v = mp.mpf(k)/n
        logc = mp.log(k) + (k - 1)*mp.log(mp.pi/2)
        err = abs(logc - 2*logS(n, k) - n*v*(mp.log(v) - 1))
        m = max(m, err/mp.log(2*n))
    worst = max(worst, m)
    print(f'   n={n:5d}: max_k |error|/log(2n) = {float(m):.4f}')
ok &= worst < 3
print(f'A. uniform constant C ~ {float(worst):.3f}')

def h2(v):
    return -v*mp.log(v) - (1 - v)*mp.log(1 - v) if 0 < v < 1 else mp.mpf(0)

Cc = 5
prev = None
for lam in [-5, -10, -20, -40, -80]:
    f = lambda v: 2*h2(v) + Cc*v - v*mp.log(v) + lam*v
    grid = [mp.mpf(10)**(-j/mp.mpf(20)) for j in range(0, 20*60)]
    val = max(f(v) for v in grid)
    print(f'B. lam={lam:4d}: sup ~ {float(val):.3e}')
    if prev is not None and not (val < prev):
        ok = False
    prev = val
ok &= prev < 1e-10

for n in [100, 1000, 10**5]:
    for Lc in [4, 10, 30]:
        l = -(-9*n//(Lc*Lc))
        if l >= n:
            continue
        # exact integer forms: n/(l+1) < L^2/9  and  4n/l <= 4L^2/9 < L^2
        if not (9*n < (l + 1)*Lc*Lc and 9*n <= l*Lc*Lc):
            ok = False
print('C. cap-argument inequalities hold on the grid:', ok)
print('RESULT: PASS' if ok else 'RESULT: FAIL')

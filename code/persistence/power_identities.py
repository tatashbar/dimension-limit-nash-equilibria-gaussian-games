"""Lemma 20.2 and Theorem 20.3 on a scalar two-word model with D = 1: finite differences of p against E S and the
formula (97); the variance decomposition; p_{psi psi} <= Var S; the gradient identity; and
0 <= Var S - T <= 2 E|grad S|^2 (the Brascamp-Lieb step), by Gauss-Hermite quadrature.
Does not check: the telescoping in more than one dimension; quadrature diagnostics.

Usage: python3 -I -B power_identities.py   (run without -O: the checks are assertions)
"""
from math import pi
import numpy as np
from numpy.polynomial.hermite import hermgauss

theta = 0.26
b1, b2, b3 = 0.07, 0.17, 0.12
s2 = 1.2**2
assert (b1*b1+b2*b2)/2 < s2/4

def tilt(field, beta, w):
    logs = np.log(w) + beta*field
    norm = np.logaddexp.reduce(logs, axis=-1, keepdims=True)
    return norm[..., 0]/beta, np.exp(logs - norm)

def run(order):
    nodes, w = hermgauss(order)
    w = w/np.sqrt(pi)
    g, z1, z2, z3 = np.ix_(*[nodes*np.sqrt(2)]*4)
    u = b1*z1 + b2*z2 + b3*z3

    def residual(word):
        return 0.9*word-0.55*g-u
    def exponent(word):
        return 0.45*word*u-residual(word)**2/(2*s2)
    hp, hm = exponent(1), exponent(-1)
    denom = np.logaddexp(hp, hm)
    post = np.exp(hp-denom)
    F3 = denom-np.log(2)
    F2, p3 = tilt(F3, 1., w)
    m3 = (post*(0.45+residual(1)/s2)
          +(1-post)*(-0.45+residual(-1)/s2))
    m2 = (p3*m3).sum(-1)
    word_plus = (p3*post).sum(-1)

    for u1, u2 in [(0.4, -0.9), (-0.72, 0.11), (0.33, 0.65), (0., 1.)]:
        def diff(x):
            q1, q2 = 0.44+x*u1, 0.76+x*u2
            assert theta < q1 < q2 < 1.
            F1, p2 = tilt(F2, q2, w)
            F0, p1 = tilt(F1, q1, w)
            p, pg = tilt(F0, theta, w)
            if x:
                return p
            v1, v2 = u1/q1, u2/q2
            d1, d2 = (F1-F0[:,None])[...,None], F2-F1[...,None]
            S = v1*d1+v2*d2
            N1 = (p2*S).sum(-1)
            N0 = (p1*N1).sum(-1)
            joint = pg[:,None,None]*p1[...,None]*p2
            E = lambda arr: np.sum(joint*arr)
            assert abs(E(1)-1) < 1e-12
            es = E(S)
            var = E((S-es)**2)
            d0 = E((N0[:,None,None]-es)**2)
            dN1 = E((N1-N0[:,None])[...,None]**2)
            dN2 = E((S-N1[...,None])**2)
            assert abs(var-d0-dN1-dN2) < 1e-12
            pxx = theta*d0+q1*dN1+q2*dN2-2*(v1**2*E(d1)+v2**2*E(d2))
            assert pxx <= var+1e-12
            m1 = (p2*m2).sum(-1)[...,None]
            grad_sq = E(b1**2*(v1*m1+v2*(m2-m1))**2+b2**2*(v2*m2)**2)
            before = b1**2*E(m1**2)
            after = (b1**2+b2**2)*E(m2**2)
            err = abs(grad_sq-v1**2*before-v2**2*(after-before))
            assert err < 1e-12
            T = 0.
            for prob in [word_plus, 1.-word_plus]:
                weights = joint*prob
                T += (((weights*(S-es)).sum((1,2)))**2/weights.sum((1,2))).sum()
            assert -1e-12 <= var-T <= 2*grad_sq+1e-11
            return p, es, pxx, err, T, var-T, 2*grad_sq
        h = 0.001
        p, pd, pdd, err, T, residual_var, bound = diff(0.)
        a,b,c,d = (diff(h*j) for j in (-2,-1,1,2))
        e1 = abs((a-8*b+8*c-d)/(12*h)-pd)
        e2 = abs((-a+16*b-30*p+16*c-d)/(12*h*h)-pdd)
        assert e1 < 1e-9 and e2 < 2e-8, (e1,e2)
        print(f"{order:2d}  {u1:+.2f} {u2:+.2f}   {e1:.2e}  {e2:.2e}  {err:.2e}"
              f"   {T:.8f}  {residual_var:.8f}  {bound:.8f}")
if __name__ == '__main__':
    print("Nodes per coordinate, probe, derivative errors, gradient identity error, projected variance, residual, upper bound")
    print(" n   psi1  psi2   first     second    gradient   T           Var(S)-T    2 E|grad|^2")
    for n in (16,22,28):
        run(n)
    print('PASS finite identities and conditional field estimates within tolerances')

print("RESULT: PASS")

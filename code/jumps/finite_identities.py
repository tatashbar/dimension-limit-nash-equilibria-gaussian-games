"""Finite algebra of Section 10: the zero-integral rate inside a short jump; for Lemma 10.3, eigenvalue and
norm inequalities (38) for J = R sgn(s)(H(s) - G(z)) at 101 points of shrinking circles with
non-commuting 2x2 coefficients; the product-remainder identities of the composition rule (exact); toy rates.
Does not check: the lemma itself (finite samples of its inequalities, exact or binary64 with tolerances).

Usage: python3 -I -B finite_identities.py   (run without -O: the checks are assertions)
"""
from fractions import Fraction as F
from itertools import product
from math import pi, cos, sin
import numpy as np

def check_composition():
    rng = np.random.default_rng(29260)
    def poly(m):
        return [F(int(k), (1+j)**3) for j,k in enumerate(rng.integers(-5,6,m))]
    def value(p,t):
        return sum(c*t**j for j,c in enumerate(p))
    cases=0
    for n in (2,3,7,15,29):
        f=poly(n+7)
        g=poly(n+6)
        fg=[sum(f[j]*g[k-j] for j in range(k+1)) for k in range(n)]
        for x in (F(1), F(-1), F(1,5), F(-2,7)):
            left=value(f,x)*value(g,x)-value(fg,x)
            right=value(f[n:],x)*value(g,x)+sum(f[j]*value(g[n-j:],x)
                                                 for j in range(n))
            assert left==x**n*right
            cases+=1
    print('PASS',cases,'exact product remainder identities')

def check_kernel():
    # Use two non-commuting coefficient matrices. Check both signs of
    # the convolution interval and the shrinking complex circle.
    A=np.array([[2.,.31],[.31,1.]])
    B=np.array([[.2,-.18],[-.18,-.15]])
    D=np.array([[-.15,.25],[.25,.18]])
    assert np.linalg.norm(B@D-D@B)>.01
    def coeff(j):
        return A if j==1 else .02*(B if j%2 else D)/(1+j)**4
    cases=0
    for n,s,R in product((2,3,7,15,31),(-1.,-.3,.1,1.),(.15,1.)):
        exact=sum(coeff(j)*s**j for j in range(1,n))
        exact+=.02*B*s**n/(1+n)**4
        rad=1.-1./(1+n)**4
        for k in range(101):
            a=2*pi*k/101
            z=rad*complex(cos(a),sin(a))
            G=sum(coeff(j)*(z*s)**j for j in range(1,n))
            J=R*np.sign(s)*(exact-G)
            assert np.linalg.eigvalsh(J.real).min()>=.5*R*abs(s)*(1-z.real)
            assert np.linalg.norm(J)<=5*R*abs(s)*(1-z.real)**.5
            cases+=1
    print('PASS',cases,'complex covariance bounds for the heat multiplier')

def check_border():
    # Scalar analogue: T=eps=1, B(x)=1+c*(2x-1).
    # The velocity is one and the virtual rate has zero integral
    # even though it need not vanish on the inserted interval.
    for c in [F(2,5), F(-2,3), F(1,1000)]:
        for n in (3,7,27):
            d=[1-(1+c*(2*F(2*j+1,2*n)-1)) for j in range(n)]
            assert max(d)>0 and min(d)<0 and sum(d)==0
    print('PASS 9 exact zero-integral rates on toy scalar intervals')

if __name__=='__main__':
    check_composition()
    check_kernel()
    check_border()

print("RESULT: PASS")

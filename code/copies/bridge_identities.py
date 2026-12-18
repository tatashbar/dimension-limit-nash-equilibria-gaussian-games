"""The identity (94) of Theorem 19.2 (integrated prediction error) and the entropy decomposition, on
scalar Gaussian cases (Legendre 96 x 96) and two-word cases (Hermite 90 x 90, Legendre 36).
Does not check: the identity for the game; quadrature diagnostics.

Usage: python3 -I -B bridge_identities.py   (run without -O: the checks are assertions)
"""
from math import log
import numpy as np

def scalar_checks():
    z, w = np.polynomial.legendre.leggauss(96)
    lam, dw = (1+z)*.5, w*.5
    count = 0
    for s2 in (.125,.25,.5,.75,1.):
        for c in (.1,.5,1.,2.):
            A = s2+(1-lam)*c
            k = -c/A
            assert np.all(1+(1-lam)*k>=s2/(s2+c)-1e-12)
            cost=.5*k[:,None]**2/(1.+((1-lam)*k)[:,None]+(lam/(1-lam))[None,:])
            integral = dw@cost@dw
            for b in (-1.75,0.,.5,2.25):
                # One frozen word with B=sqrt(c), target b.
                # The left endpoint minimizes with residual variance s2+c.
                y=-b*np.sqrt(c)/s2
                p0=-.5*log(1+c/s2)-.5*(b-np.sqrt(c)*y)**2/(s2+c)+.5*y*y
                p1=-.5*(b*b+c)/s2
                assert abs(p0-integral-p1)<5e-11
                count+=1
    print("PASS",count,"scalar endpoint and integrated prediction-error identities")

def mixture_checks():
    x,gw=np.polynomial.hermite.hermgauss(90)
    x=x*np.sqrt(2.)
    gw=gw/np.sqrt(np.pi)
    w2=gw[:,None]*gw[None,:]
    u,dw=np.polynomial.legendre.leggauss(36)
    u=(1+u)*.5
    dw*=.5
    count=0
    for lam in (.18,.36,.63,.83):
        alpha=1-1/lam
        for s2 in (.7,1.25):
            for t in (.3,.6):
                for bias in (-.35,.65):
                    def fg(w):
                        v=s2+(1-lam)*t*t
                        b=np.array([bias-.2,bias+.4])
                        a=b-t*w[...,None]
                        h=-.5*a*a/v-.5*log(v/s2)
                        f=np.logaddexp(h[...,0],h[...,1])-log(2)
                        g=.5*np.sum(t*a/v*np.exp(h-f[...,None]),axis=-1)
                        return f,g
                    f,g=fg(np.sqrt(lam)*x)
                    Z=gw@np.exp(alpha*f)
                    p=gw*np.exp(alpha*f)/Z
                    kl=p@(alpha*f-log(Z))
                    predicted=0.
                    for v,d in zip(u,dw):
                        w=np.sqrt(lam)*(np.sqrt(v)*x[:,None]+np.sqrt(1-v)*x[None,:])
                        f,g=fg(w)
                        h=np.exp(alpha*f)/Z
                        pred=(h*g)@gw/(h@gw)
                        predicted+=d*np.sum(w2*h*pred[:,None]**2)
                    assert abs(kl-.5*alpha**2*lam*predicted)<2e-10
                    count+=1
    print("PASS",count,"two-word entropy decompositions by Gaussian quadrature")

if __name__=="__main__":
    scalar_checks()
    mixture_checks()

print("RESULT: PASS")

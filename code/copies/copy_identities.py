"""Lemma 18.2 (the exact two-copy cost (87)) for quadratic log-likelihoods, the endpoint covariance,
determinant defect and regression in the proof of Theorem 18.1, and the spectrum of the example of
Section 18: 48 Gauss-Legendre integrals against the closed form (tolerance 1e-11), 36 matrix checks, 21 spectra
against numerical eigenvalues.
Does not check: the general smooth case (quadrature diagnostics).

Usage: python3 -I -B copy_identities.py   (run without -O: the checks are assertions)
"""
import numpy as np
from math import log

rng=np.random.default_rng(914924)

def transfer(c,theta,h):
    k=len(c)
    j=np.full_like(c,h)
    d=c+j
    block=-(1-theta/k)*j
    return np.block([[d,block],[block,d]])

def cost_test():
    x,w=np.polynomial.legendre.leggauss(128)
    count=0
    for theta in (.1,.4,.8):
        for k in [1,2,4,8]:
            for a in [.15,1.,5.,15.]:
                h=.61
                beta=theta/k
                # f(w)=-a w^2/2. Two-copy contrast variance separates from w.
                v=1+beta*a*h
                jump=(log(v)/beta-(log(v)+log(1+(2-beta)*a*h))/2)/(2*k)
                u=h*(1+x)/2
                d=1+beta*a*(h-u)
                q=(2-beta)*u
                diff=2*a*a*q/(d*(d+a*q))
                integral=(1-beta)/(4*k)*h/2*float(w@diff)
                assert jump>0 and abs(jump-integral)<1e-11
                count+=1
    print("PASS",count,"two-copy cost integrals for quadratic log likelihoods")

def endpoint_test():
    count=0
    for r in [-.82,0,.72]:
        for d in [2,4,8]:
            X=rng.normal(size=(2,d,4))
            b=rng.normal(size=(2,d,4))
            X/=np.linalg.norm(X,axis=1,keepdims=True)
            for theta in [.05,.7]:
                c=np.zeros((1,1))
                for h in [.35,.65]:
                    c=transfer(c,theta,h)
                    k=len(c)
                    assert np.min(np.linalg.eigvalsh(c))>=-1e-12
                    L=np.linalg.cholesky(c)
                    H=np.linalg.cholesky(np.array([[1,r],[r,1.]]))
                    t=.9
                    s2=1-t*t
                    def op(y):
                        z=np.einsum('ij,lc,jcuv->iluv',H,L,y.reshape(2,k,d,d))
                        return t*np.r_[np.einsum('auv,va->au',z[0],X[1,:,:k]).ravel(),
                                       np.einsum('auv,ua->av',z[1],X[0,:,:k]).ravel()]
                    B=np.stack([op(u) for u in np.eye(2*k*d*d)],axis=1)
                    A=B@B.T+s2*np.eye(2*k*d)
                    side=np.array([np.kron(s2*np.eye(k)+t*t*c*(x[:,:k].T@x[:,:k]),
                                           np.eye(d)) for x in X[::-1]])
                    assert np.allclose(A[:k*d,:k*d],side[0])
                    assert np.allclose(A[k*d:,k*d:],side[1])
                    cross=t*t*r*np.einsum('ab,ub,va->aubv',c,X[0,:,:k],
                                                      X[1,:,:k]).reshape(k*d,k*d)
                    assert np.allclose(A[:k*d,k*d:],cross)
                    defect=np.linalg.slogdet(side)[1].sum()-np.linalg.slogdet(A)[1]
                    assert -1e-10<=defect<=-k*k*log(1-r*r)+1e-10
                    v=b[:,:,:k].transpose((0,2,1)).ravel()
                    q=np.linalg.solve(A,v)
                    y=B.T@q
                    assert abs(v@q-y@y-np.linalg.norm(v-B@y)**2/s2)<1e-9
                    count+=1
    print("PASS",count,"endpoint covariance, determinant and regression checks")

if __name__=="__main__":
    cost_test()
    endpoint_test()
    for theta in (.2,.6,.9):
        c=np.zeros((1,1))
        levels=7
        for j in range(1,levels+1):
            c=transfer(c,theta,1/levels)
            spectrum=[j*theta/levels]
            for h in range(1,j+1):
                val=(theta*(h-1)+2**h-theta)/levels
                spectrum.extend([val]*2**(j-h))
            assert np.allclose(np.sort(spectrum),np.linalg.eigvalsh(c))
    print("PASS 21 exact-form contrast spectra against numerical eigenvalues")

print("RESULT: PASS")

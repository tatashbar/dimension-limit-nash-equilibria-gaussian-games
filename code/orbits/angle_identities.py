"""Lemma 17.2: R(w, n) is the top eigenvalue and is monotone under partial observation; the completions and the
Schur reduction in the proofs of Theorem 17.1 and Theorem 17.14 (250 exact completions, 2,295 eigenvalue
comparisons at tolerance 1e-11).
Does not check: the probabilistic parts.

Usage: python3 -I -B angle_identities.py   (run without -O: the checks are assertions)
"""
from fractions import Fraction as Q
from random import Random
import numpy as np

seed=Random(731018)

def trial():
    K=seed.randint(1,8)
    L=seed.choice([2,3,4,5,7])
    theta=Q(seed.randint(1,9),10)
    h=1-theta
    dt=h/L
    s=Q(seed.randint(1,9),10)  # s squared
    beta=[theta+(k+1)*dt for k in range(L)]
    def val():
        return Q(seed.randint(-12,12),7)
    # One scalar payoff coordinate with one scalar input per step.
    c=[val() for k in range(L)]
    eps=[val() for k in range(L)]
    y=[a*a for a in c]
    d=[s+sum(beta[j]*y[j] for j in range(k,L)) for k in range(L+1)]
    f=val()
    ws=[[val() for t in range(K)] for k in range(L)]
    mw=[sum(row)/K for row in ws]
    mww=[sum(w*w for w in row)/K for row in ws]
    u=[f+sum(c[j]*eps[j] for j in range(k)) for k in range(L+1)]
    v=[eps[j]+beta[j]*c[j]*u[j]/d[j] for j in range(L)]
    J=[d[j]/d[j+1] for j in range(L)]
    A=[dt*sum(mw[j+1:]) for j in range(L)]
    for j in range(L):
        assert u[j+1]/d[j+1]==f/d[0]+sum(c[k]*v[k]/d[k+1] for k in range(j+1))
    init=sum(x*x for x in eps)+u[-1]**2/s
    loss=dt*sum((u[j]**2+2*u[j]*mw[j])/d[j]+mww[j]/s for j in range(L))
    square=sum(J[j]*(v[j]-c[j]*A[j]/d[j])**2 for j in range(L))
    exact=square+(theta*f*f-2*dt*sum(mw)*f)/d[0]-dt*sum(mww)/s
    exact-=sum(y[j]*A[j]**2/(d[j]*d[j+1]) for j in range(L))
    assert init-loss==exact
    assert sum((1-beta[k])*y[k]/(d[k]*d[k+1]) for k in range(L))<=sum((1-beta[k])*y[k] for k in range(L))/(s*d[0])
    lower=square+(theta*f*f-2*dt*f*sum(mw)-dt*(1+sum(y)/s)*sum(mww))/d[0]
    assert exact>=lower
    g=val()
    total=sum(y)
    den=s+theta*total
    # Eliminate one auxiliary common mode by completing its square.
    reduced=(f*f-h*g*g-h*total*(g-f)**2/s)/den
    assert reduced==(f*f-h*g*g)/s-total*(f-h*g)**2/(s*den)

def eigtrial(q,theta,signal,y):
    h=1-theta
    f=np.sqrt([signal,0,y])
    g=np.sqrt([signal*q*q,signal*(1-q*q),y])
    w=signal+y
    n=signal*(1-q)
    R=(np.sqrt(theta**2*w**2+4*h*n*(2*w-n))-theta*w)/2
    K=h*np.outer(g,g)-np.outer(f,f)
    assert abs(np.linalg.eigvalsh(K)[-1]-R)<1.e-11
    return R

for _ in range(250):
    trial()
print("PASS 250 exact weighted completions, covariance inequalities and Schur reductions")
count=0
for theta in [0.01,0.3,0.9]:
    for q in [0.,0.2,0.8,0.95,1.]:
        for r in [-.9,0.,.5]:
            t2=.7
            c=(1+abs(r))*t2
            bound=eigtrial(q,theta,c,0.)
            for lam in np.linspace(0.,1.,17):
                for b in [.01,.5,1.]:
                    value=eigtrial(q,theta,c*lam*b,t2*(1-lam))
                    assert value<=bound+1.e-11
                    count+=1
print("PASS",count,"paired-vector spectral bounds including partial matrix observations")

print("RESULT: PASS")

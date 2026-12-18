"""The identities of Theorem 15.1 (G = P^{-1}Q, the chi J identity, the terminal bounds): 1,296 exact cases.
Does not check: the estimate itself.

Usage: python3 -I -B ordered_identities.py   (run without -O: the checks are assertions)
"""
from fractions import Fraction as F
from itertools import product

def avg(x):
    return sum(x,F(0))/len(x)

def cov(x,y):
    return avg([a*b for a,b in zip(x,y)])-avg(x)*avg(y)

def check(N1,N2,d1,d2,r,h,q1,q2):
    D=(N2+d1)*(N1+d2)-r*r*N1*N2
    a=q2*(d2+(1-r*r)*N1)/D
    b=r*d2*q1/D
    c=r*d1*q2/D
    d=q1*(d1+(1-r*r)*N2)/D
    assert 0<=a*d+b*c<=1
    assert (1+d1/N2)*a>=(1-r*r)*q2/N2
    assert (1+d2/N1)*d>=(1-r*r)*q1/N1
    assert (N2+d1)*a+r*N1*c==q2
    assert (N2+d1)*b+r*N1*d==r*q1
    assert (N1+d2)*c+r*N2*a==r*q2
    assert (N1+d2)*d+r*N2*b==q1
    chi=1 if r>0 else -1
    for x,y in [([1,-3,2],[3,2,-5]), ([1,-2,1],[5,-6,1]),
                ([1,1,-1,-1],[1,-1,-1,1])]:
        T=[h*(a*u+b*v) for u,v in zip(x,y)]
        U=[h*(c*u+d*v) for u,v in zip(x,y)]
        S=cov(x,y)
        J=S-cov(T,U)/h
        assert chi*J==chi*S*(1-h*(a*d+b*c))-h*(abs(a*c)*cov(x,x)+abs(b*d)*cov(y,y))
        assert chi*J<=max(0,chi*S)
        if chi*S>0:
            R=chi*cov(T,U)*(1+d1/N2)*(1+d2/N1)
            assert R>=h*h*(1-r*r)**2*q1*q2/(N1*N2)*chi*S

count=0
for x,y,d1,d2,r,h in product([1,3,100],[1,7],[F(1,17),F(1),F(10**5)],
                            [F(1,15),F(3),F(10**6)],
                            [F(-9,10),F(-1,10**5),F(7,10),F(99,100)],
                            [F(1,3),F(9,10)]):
    N1,N2=F(x*x+1),F(y*y+2)
    check(N1,N2,d1,d2,r,h,N1-F(3,5),N2-F(1,4))
    count+=3
print("PASS",count,"exact signed covariance transports and terminal bounds")

print("RESULT: PASS")

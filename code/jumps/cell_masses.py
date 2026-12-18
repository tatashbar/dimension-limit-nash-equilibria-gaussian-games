"""The test with squared cell masses in Section 13 and (52) in both experiments: one signed
measure (masses 5/4, -2, 3/4 at 1/4, 1/2, 3/4, total zero) on 4 to 256 cells including the terminal endpoint, a unit
density, one moving unit mass; (52) for j = 0, ..., 9 (exact).
Does not check: the general rate of the cross term (see cells_and_algebra.py), or the derivation of
(48); the projection part is an algebraic substitution.

Usage: python3 -I -B cell_masses.py   (run without -O: the checks are assertions)
"""
from fractions import Fraction as F

# Both signs, an interior cut, and the terminal endpoint at e=3/4.
d, e = F(1,4), F(3,4)
masses = {d:F(5,4), F(1,2):F(-2), e:F(3,4)}
diag = sum(a*a for a in masses.values())
def cells(k):
    bins = [F(0)]*k
    for x,a in masses.items():
        j = min(k-1,(x-d)*k//(e-d))
        bins[j] += a
    return bins

assert cells(1) == [0]
assert cells(2) == [F(5,4),F(-5,4)]
for k in (4, 8, 16, 64, 256):
    bs = cells(k)
    assert bs[k//2] == -2 and bs[0] == masses[d] and bs[-1] == masses[e]
    assert sum(a*a for a in bs)==diag
    # Continuous density 1 on [d,e]. Cross terms cancel because sum(masses)=0.
    assert sum((a+(e-d)/k)**2 for a in bs)==diag+(e-d)**2/k
    # A single moving unit mass uniformly distributed in [d,e].
    assert sum(F(1,k)**2 for _ in bs)==F(1,k)
print('PASS signed cells and terminal endpoint. Sum of squared atoms =',diag)
print('PASS moving unit mass. Before averaging = 1, after averaging = 1/k')

# Substitute (48) into the atom coefficients in each experiment.
# Choose simple rational data satisfying this one relation only.
z = (F(1,3),F(2,3))
a = (F(-1,4), F(3,8))
g = (F(2,3), F(1,5))
dot = lambda x,y: sum(i*j for i,j in zip(x,y))
for j in range(10):
    psi = tuple(t**(j+1)*(1-t) for t in z)
    # Unit continuous density, integral of chi_j.
    cont = F(1,(j+2)*(j+3))
    for first,rho in [(True,F(7,5)),(False,F(1))]:
        ds0=F(j-3,7)
        ds=(ds0,(-first*cont-a[0]*ds0)/a[1])
        assert dot(a,ds)==-first*cont
        atom=tuple(rho*r*(v-w) for r,v,w in zip(g,psi,ds))
        lhs=dot(tuple(x/y for x,y in zip(a,g)),atom)
        assert lhs==rho*(dot(a,psi)+first*cont)
        assert (lhs!=rho*dot(a,psi))==first
print('PASS projection algebra in both experiments for j=0,...,9')

print("RESULT: PASS")

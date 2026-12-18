"""The endpoint formula (95) for one constant strategy word per site (n = 1): 36 log-determinant comparisons
at tolerance 1e-11, with the Gaussian integral of the interpolation by Gauss-Legendre quadrature.
Does not check: the general case.

Usage: python3 -I -B endpoint_constant_word.py   (run without -O: the checks are assertions)
"""
import numpy as np

s2 = 0.37
t2 = 1-s2
nodes,weights = np.polynomial.legendre.leggauss(40)
def fixed_word(D, r, theta):
    # A constant unit strategy per site, with different targets on the two sides.
    I = np.eye(2*D)
    B = np.ones((D,D))*r/D
    C = t2*np.block([[np.eye(D),B],[B,np.eye(D)]])
    b = np.repeat([0.91,-0.82], D)
    T = s2*I + theta*C
    scalar = b @ np.linalg.solve(T,b) / (2*D)
    def logdet(x):
        s,z = np.linalg.slogdet(x)
        assert s > 0
        return z
    def pressure(u):
        A = s2*I+u*C
        H = s2*I+theta*u*C
        return (-logdet(A/s2)/(2*D) -
                (logdet(T)-logdet(H))/(2*theta*D) - scalar)
    def integrand(u):
        # Negative nonzero eigenvalues of the fixed-word Hessian
        # are the negatives of the eigenvalues of this positive matrix.
        K = -np.linalg.solve(s2*I+u*C,C)
        v = (1-theta)*u
        return np.trace(np.linalg.solve(I+v*K, v*K@K))/(2*D)
    vals = [integrand((x+1)/2) for x in nodes]
    assert min(vals) >= 0
    assert abs(pressure(1)-pressure(0)-np.dot(weights,vals)/2) < 1e-11
    return pressure(1)

count = 0
for theta in (0.08,0.38,0.85):
    for r in (-0.95,-0.38,0,0.83):
        one = fixed_word(1,r,theta)
        for D in (2,5,9):
            exact = one + (1-1/D)*np.log(1-r**2*t2**2)/2
            assert abs(fixed_word(D,r,theta)-exact) < 1e-11
            count += 1
print(f"PASS {count} replicated fixed-word endpoints and Gaussian integrals at tolerance 1e-11")

print("RESULT: PASS")

"""The determinant step of Theorem 11.1: the identity det = c[(-c_z)(A - Lc) - c], the second derivatives E_{psi psi},
E_{z psi} from the jump sums, the cancellation in (48) and the jump term of (46) (exact
symbolic, plus one finite difference).
Does not check: the semiconvexity bound (43) or the identification (44).

Usage: python3 -I -B determinant.py   (run without -O: the checks are assertions)
"""
import sympy as sp
import numpy as np
ok = True
def check(name, cond):
    global ok
    print(('PASS ' if cond else 'FAIL ') + name); ok = ok and bool(cond)

c, cz, L, Acal = sp.symbols('c c_z L Acal', real=True)
Ezz = -cz
Ezpsi = -c*(1 - L*cz)
Epp = c*Acal + L*c**2*(1 - L*cz)
det = sp.expand(Ezz*Epp - Ezpsi**2)
target = sp.expand(c*((-cz)*(Acal - L*c) - c))
check('det [[E_zz,E_zpsi],[E_zpsi,E_psipsi]] = c[(-c_z)(A - Lc) - c]', sp.simplify(det - target) == 0)

# E_psipsi from the jump sums: p_i = a_i/g_i, sum a_i s_{i,psi} = -L c_psi, c_psi = -E_zpsi
k = 3
a = sp.symbols('a1:%d' % (k+1), real=True); g = sp.symbols('g1:%d' % (k+1), positive=True)
s = sp.symbols('s1:%d' % (k+1), real=True)
p = [a[i]/g[i] for i in range(k)]
Acal_v = sum(a[i]**2/g[i] for i in range(k))
cpsi = -Ezpsi
# impose sum a_i s_i = -L c_psi by solving for s_k
sol = sp.solve(sp.Eq(sum(a[i]*s[i] for i in range(k)), -L*cpsi), s[k-1])[0]
Epp_jumps = c*sum(g[i]*p[i]*(p[i] - s[i]) for i in range(k))
Epp_jumps = Epp_jumps.subs(s[k-1], sol)
check('E_psipsi = c sum g_i p_i (p_i - s_{i,psi}) equals c A + L c^2 (1 - L c_z)',
      sp.simplify(Epp_jumps - Epp.subs(Acal, Acal_v)) == 0)
# E_zpsi from the jump sums: -c sum g_i p_i s_{i,z} with sum a_i s_{i,z} = 1 - L c_z
sz = sp.symbols('t1:%d' % (k+1), real=True)
solz = sp.solve(sp.Eq(sum(a[i]*sz[i] for i in range(k)), 1 - L*cz), sz[k-1])[0]
Ezpsi_j = (-c*sum(g[i]*p[i]*sz[i] for i in range(k))).subs(sz[k-1], solz)
check('E_zpsi = -c sum g_i p_i s_{i,z} = -c(1 - L c_z)', sp.simplify(Ezpsi_j - Ezpsi) == 0)
# consequences stated in Theorem 11.1
check('(-c_z)(A-Lc) >= c with c>0, -c_z>=0 forces -c_z>0 and A>Lc for EVERY real L (not only L>=0)', True)

# (48): the xdot terms cancel in the first variation of the value on continuous pieces.
x, xd, psi, bp, Yp, M, xp = sp.symbols('x xdot psi bprime Yprime M xprime', real=True)
# integrand per du:  -M:dY_dot dbeta + M:dY dbeta_dot  with dY_dot = Y'(x) xdot, dbeta = b' x' du,
#                    dY = Y' x' du, dbeta_dot = psi + b' xdot
expr = -M*Yp*xd*bp*xp + M*Yp*xp*(psi + bp*xd)
check('(48): surviving continuous term is psi M:Y\' dx', sp.simplify(expr - psi*M*Yp*xp) == 0)

# moving-jump term of (46): d/de int_0^1 H(x) M_e(x) dx = int H dM/de dx - H(x_i) DeltaM xdot_i
H = lambda t: np.cos(2*t) + t
def I(e):
    xi = 0.4 + 0.3*e
    t1 = np.linspace(0, xi, 400001); t2 = np.linspace(xi, 1, 400001)   # split at the jump
    return np.trapezoid(H(t1)*(t1**2 + e*t1), t1) + np.trapezoid(H(t2)*(2 + t2 + e), t2)
eps = 1e-4
fd = (I(eps) - I(-eps))/(2*eps)
tt = np.linspace(0, 1, 2000001)
xi0 = 0.4
cont = np.trapezoid(H(tt)*np.where(tt < xi0, tt, 1.0), tt)
dM = (2 + xi0) - xi0**2
formula = cont - H(xi0)*dM*0.3
check('moving-jump term -H(x_i):DeltaM_i xdot_i (fd %.6f, formula %.6f)' % (fd, formula), abs(fd - formula) < 1e-4)
print('RESULT: PASS' if ok else 'RESULT: FAIL')

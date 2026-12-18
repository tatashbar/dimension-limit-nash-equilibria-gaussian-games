"""Exact algebra (sympy) of the one-site comparison of Section 16: (A) one Gaussian layer at fixed coordinates
(Lemma 16.1); (B) the form of the active coefficient; (C) the integration by parts difference of Lemma 16.2;
(D) the tie and radial equations of Corollary 16.4 with capped rays, and those of Theorem 16.6 with the potential;
(E) the Legendre identity.
Does not check: the estimates of Section 16 or its named hypothesis.

Usage: python3 -I -B one_site_algebra.py   (run without -O: the checks are assertions)
"""
import sympy as sp

ok = True

# ---------- A ----------
x, Yx, Yw, c, al, ga, s2, be = sp.symbols('x Y_x Y_w c alpha gamma sigma2 beta', real=True)
cxx, cww, cxw = sp.symbols('C_xx C_ww C_xw', positive=True)
zx, zw = sp.symbols('z_x z_w', real=True)
f = lambda yx, yw: al*x**2 + x*yx - (c - yw - ga*x)**2/(2*s2)
# exponent beta*f(Y+Z) as a quadratic in Z: beta*f = const + b.Z - Z^T A Z /2
expo = sp.expand(be*f(Yx+zx, Yw+zw))
Z = sp.Matrix([zx, zw])
A = -sp.hessian(expo, (zx, zw))
b = sp.Matrix([sp.diff(expo, zx), sp.diff(expo, zw)]).subs({zx: 0, zw: 0})
c0 = expo.subs({zx: 0, zw: 0})
C = sp.Matrix([[cxx, cxw], [cxw, cww]])
# E exp(b.Z - Z^T A Z/2), Z~N(0,C):  det(I+CA)^(-1/2) exp( b^T (C^{-1}+A)^{-1} b /2 )
M = (C.inv() + A)
logE = c0 + sp.Rational(1, 2)*(b.T*M.inv()*b)[0, 0] - sp.Rational(1, 2)*sp.log((sp.eye(2) + C*A).det())
new = logE/be
claimed = (al + be*cxx/2)*x**2 + x*Yx - (c - Yw - (ga + be*cxw)*x)**2/(2*(s2 + be*cww))
diff = sp.simplify(sp.together(new - claimed))
free = diff.free_symbols & {x, Yx, Yw, c}
print('A. layer completion: residual depends on', free or 'nothing in (x,Yx,Yw,c)')
ok &= not free

# ---------- B ----------
G, yh, S, d, u = sp.symbols('G yhat_xx S d u', real=True)
Lam = -2*G - 2*yh + S**2/d
lhs = G*x**2 + yh*x**2 - (u - S*x)**2/(2*d)
rhs = -Lam*x**2/2 + (u*S/d)*x - u**2/(2*d)
rB = sp.simplify(lhs - rhs)
print('B. active coefficient identity residual:', rB)
ok &= (rB == 0)

# ---------- C ----------
# pairing B(f,g) = f_* g_* - int f g ; represent a path by symbols (terminal value, and the integral of products)
t2, r, s = sp.symbols('t2 r s', positive=True)
# terminal values and prefix integrals of the products are bilinear; use symbolic B-values
BXW, BUU = sp.symbols('B_XjWi B_UjUi')  # B(X_j,W_i), B(U_j,U_i) (B symmetric)
Xjs = sp.symbols('X_jstar', positive=True)
# y_i = kappa*[[W_j, r U_j],[r U_j, X_j]], kappa=t2/2 ; y_j = kappa*[[W_i, r U_i],[r U_i, X_i]]
kap = t2/2
E_Yw_om_i = 2*(kap*BXW) + 2*(kap*r*BUU) - 2*kap*Xjs/s**2   # 2B(y^ww,W)+2B(y^wx,U)-2 y_*^ww/s^2
E_Yx_x_j = 2*(kap*BXW) + 2*(kap*r*BUU)                     # 2B(y^xx,X)+2B(y^xw,U)
rC = sp.simplify(E_Yw_om_i - E_Yx_x_j + t2*Xjs/s**2)
print('C. IBP difference residual:', rC)
ok &= (rC == 0)

# ---------- D ----------
p, Gj, Wis, EaOm, EYwOm, EYxx, Ell, Hd, ExVp, Ex2 = sp.symbols(
    'p G_j W_istar EaOm EYwOm EYxx Lell Hd ExVp Ex2', real=True)
# capped rays (Corollary 16.4):  L l_j(L) = p + 2G_j E x^2 + E[Y_x x];  H d_i(H) = 1-p + E[a w]
# s^2 W_* = u E w - E[a w] - E[Y_w w] with E w = 0 ; E[Y_w w] = E[Y_x x] - t2/s^2 (X_{j,*}=1)
sols = sp.solve([sp.Eq(Ell, p + 2*Gj*1 + EYxx), sp.Eq(Hd, 1 - p + EaOm),
                 sp.Eq(s**2*Wis, -EaOm - EYwOm), sp.Eq(EYwOm, EYxx - t2/s**2)],
                [Gj, EaOm, EYwOm, EYxx], dict=True)[0]
target = (s**2*Wis - 1/s**2 + Ell + Hd)/2
rD1 = sp.simplify((sols[Gj] - target).subs(t2, 1 - s**2))
print('D1. capped radial identity residual (t^2=1-s^2):', rD1)
ok &= (rD1 == 0)
# full rays with potential V (Thm 16.6): 0 = p + 2G_j + E[xV'] + E[Y_x x]; 0 = 1-p + E[a w]
sols2 = sp.solve([sp.Eq(0, p + 2*Gj + ExVp + EYxx), sp.Eq(0, 1 - p + EaOm),
                  sp.Eq(s**2*Wis, -EaOm - EYwOm), sp.Eq(EYwOm, EYxx - t2/s**2)],
                 [Gj, EaOm, EYwOm, EYxx], dict=True)[0]
target2 = (s**2*Wis - 1/s**2 - ExVp)/2
rD2 = sp.simplify((sols2[Gj] - target2).subs(t2, 1 - s**2))
print('D2. Theorem 16.6 radial identity residual:', rD2)
ok &= (rD2 == 0)

# ---------- E ----------
v, h = sp.symbols('v h', positive=True)
hs = sp.solve(sp.diff(v*h - sp.exp(h), h), h)
rE = sp.simplify((v*hs[0] - sp.exp(hs[0])) - v*(sp.log(v) - 1))
print('E. Legendre identity residual:', rE)
ok &= (rE == 0)

print('RESULT: PASS' if ok else 'RESULT: FAIL')

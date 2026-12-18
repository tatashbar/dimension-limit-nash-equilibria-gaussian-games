"""The quadratic reduction and the two heat equations (36) of Section 10, and the Hessian drift
used in Section 9: exact symbolic algebra (sympy) in two spatial dimensions.
Does not check: the weighted-norm estimates of Section 10.

Usage: python3 -I -B heat_identities.py   (run without -O: the checks are assertions)
"""
import sympy as sp
ok = True
def check(name, cond):
    global ok
    print(('PASS ' if cond else 'FAIL ') + name); ok = ok and bool(cond)

z, b, beta = sp.symbols('z b beta', real=True)
x1, x2 = sp.symbols('x1 x2', real=True)
X = sp.Matrix([x1, x2])
a11, a12, a22 = sp.symbols('a11 a12 a22', real=True)
A = sp.Matrix([[a11, a12], [a12, a22]])

# ---- (a) quadratic reduction: F(z,h) = -1/2 h'D0 h + c + G(z, L h)
h1, h2 = sp.symbols('h1 h2', real=True)
h = sp.Matrix([h1, h2])
d11, d12, d22, l11, l12, l21, l22, u11, u12, u22, cc = sp.symbols('d11 d12 d22 l11 l12 l21 l22 u11 u12 u22 c', real=True)
D0 = sp.Matrix([[d11, d12], [d12, d22]]); L = sp.Matrix([[l11, l12], [l21, l22]])
U = sp.Matrix([[u11, u12], [u12, u22]])
g1, g2, H11, H12, H22, Gz = sp.symbols('g1 g2 H11 H12 H22 Gz', real=True)   # grad, Hessian, time derivative of G at Lh
g = sp.Matrix([g1, g2]); HG = sp.Matrix([[H11, H12], [H12, H22]])
D0p = 2*beta*D0*U*D0; Lp = 2*beta*L*U*D0; cp = (U*D0).trace(); Aeff = L*U*L.T
Gz_val = -sum(Aeff.multiply_elementwise(HG)) - beta*(g.T*Aeff*g)[0]
# dF/dz at fixed h: -1/2 h'D0' h + c' + G_z + grad G . (L' h)
Fz = -sp.Rational(1, 2)*(h.T*D0p*h)[0] + cp + Gz_val + (g.T*Lp*h)[0]
gradF = -D0*h + L.T*g
HessF = -D0 + L.T*HG*L
rhs = -sum(U.multiply_elementwise(HessF)) - beta*(gradF.T*U*gradF)[0]
check('quadratic reduction: D0\'=2bD0[U]D0, L\'=2bL[U]D0, c\'=tr([U]D0), A=L[U]L\' give the backward equation',
      sp.expand(Fz - rhs) == 0)

# ---- (b) the two heat equations (36) at reference power b
Gf = sp.Function('G')(z, x1, x2); pf = sp.Function('p')(z, x1, x2)
grad = lambda f: sp.Matrix([sp.diff(f, x1), sp.diff(f, x2)])
hess = lambda f: sp.Matrix([[sp.diff(f, x1, x1), sp.diff(f, x1, x2)], [sp.diff(f, x1, x2), sp.diff(f, x2, x2)]])
AH = lambda f: sum(A.multiply_elementwise(hess(f)))
div = lambda V: sp.diff(V[0], x1) + sp.diff(V[1], x2)
nG = (grad(Gf).T*A*grad(Gf))[0]
Gz_rule = -AH(Gf) - beta*nG                       # backward equation for G
pz_rule = AH(pf) - div(2*beta*pf*A*grad(Gf))       # forward equation for the tilted density
u = sp.exp(b*Gf); w = pf/u
def sub_time(expr):
    expr = expr.subs(sp.Derivative(Gf, z), Gz_rule)
    expr = expr.subs(sp.Derivative(pf, z), pz_rule)
    return expr
uz = sub_time(sp.diff(u, z))
u_claim = -AH(u) - (beta - b)*b*u*nG
check('(36) first line: u_z = -A:D^2u - (beta-b) b u |grad G|_A^2', sp.simplify(uz - u_claim) == 0)
wz = sub_time(sp.diff(w, z))
w_claim = AH(w) + (beta - b)*(b*w*nG - 2/u*div(u*w*A*grad(Gf)))
check('(36) second line: w_z = A:D^2w + (beta-b){b w|grad G|^2 - 2u^{-1}div(u w A grad G)}', sp.simplify(sp.expand(wz - w_claim)) == 0)
# K = -D0 + b^{-1} L' D^2 log u L : check D^2 log u = b D^2 G
check('D^2 log u = b D^2 G', sp.simplify(hess(sp.log(u)) - b*hess(Gf)) == sp.zeros(2, 2))

# ---- (c) Hessian drift used in Section 9 (one dimension, scalar U): for the backward equation
#   F_z = -U F_xx - beta U F_x^2  and the tilted diffusion dX = 2 beta U F_x dz + sqrt(2U) dW,
#   the generator applied to K=F_xx plus its explicit time derivative equals -2 beta U K^2.
Uc = sp.symbols('U', positive=True)
F = sp.Function('F')(z, x1)
Fz_rule = -Uc*sp.diff(F, x1, 2) - beta*Uc*sp.diff(F, x1)**2
K = sp.diff(F, x1, 2)
dK = sp.diff(K, z).subs(sp.Derivative(F, z), Fz_rule)
dK = sp.diff(Fz_rule, x1, 2)  # time derivative of F_xx
gen = dK + 2*beta*Uc*sp.diff(F, x1)*sp.diff(K, x1) + Uc*sp.diff(K, x1, 2)
check('Hessian drift along the tilted process is -2 beta K[U]K (1-d)', sp.simplify(gen + 2*beta*Uc*K**2) == 0)
gradF1 = sp.diff(F, x1)
dg = sp.diff(Fz_rule, x1) + 2*beta*Uc*sp.diff(F, x1)*sp.diff(gradF1, x1) + Uc*sp.diff(gradF1, x1, 2)
check('gradient has zero drift along the tilted process (martingale)', sp.simplify(dg) == 0)
print('RESULT: PASS' if ok else 'RESULT: FAIL')

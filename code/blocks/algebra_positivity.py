"""Algebra and finite-dimensional positivity in Section 6 to Section 8.

Checks: (i) symbolically (exact): det L(X) = X11 X22 - r^2 X12^2, self-adjointness of the operator calT of
Section 8, the endpoint identity in the proof of Corollary 8.5, the trapezoid identity behind Lemma 6.2;
(ii) in exact rationals: the Perron structure of the response T of Section 8.3, and its failure without the xw
blocks; (iii) in floating point: invertibility of the bordered map (29) and the order-norm bound in the
proof of Proposition 7.3; (iv) by quadrature: the first-variation identity of Section 8.4 and, with one jump,
the variation a_j delta b_j of Corollary 8.5.
Does not check: the analytic steps (smooth dependence, compactness); parts (iii) and (iv) are tests.

Usage: python3 -I -B algebra_positivity.py   (run without -O: the checks are assertions)
"""
import itertools
from fractions import Fraction as Fr
import numpy as np
import sympy as sp

ok = True
out = []

# ---------------- (i) symbolic ----------------
r, t2 = sp.symbols('r t2', real=True)
def Lop(X):
    return sp.Matrix([[X[1, 1], r * X[0, 1]], [r * X[0, 1], X[0, 0]]])
def sym(name):
    a, b, c = sp.symbols(name + 'a ' + name + 'b ' + name + 'c', real=True)
    return sp.Matrix([[a, b], [b, c]])
def dot(X, Y):
    return sum(X[i, j] * Y[i, j] for i in range(2) for j in range(2))
def calT(P):  # P = (P1, P2)
    return (t2 / 2 * Lop(P[1]), t2 / 2 * Lop(P[0]))
def pdot(P, R):
    return dot(P[0], R[0]) + dot(P[1], R[1])
X = sym('x')
e1 = sp.simplify(Lop(X).det() - (X[0, 0] * X[1, 1] - r ** 2 * X[0, 1] ** 2))
Mp = (sym('m'), sym('n')); Np = (sym('p'), sym('q'))
e2 = sp.expand(pdot(Mp, calT(Np)) - pdot(calT(Mp), Np))
# Corollary 8.5 endpoint identity: D = calT(M1 - M0) =>
#   1/2 (M0:calT M0 - M1:calT M1) = -1/2 D:(M0 + M1)
M0 = (sym('a'), sym('b')); M1 = (sym('c'), sym('d'))
diff = (M1[0] - M0[0], M1[1] - M0[1])
D = calT(diff)
lhs = sp.Rational(1, 2) * (pdot(M0, calT(M0)) - pdot(M1, calT(M1)))
rhs = -sp.Rational(1, 2) * pdot(D, (M0[0] + M1[0], M0[1] + M1[1]))
e3 = sp.expand(lhs - rhs)
# trapezoid: for phi(t) = f(q + t h) with f cubic along the segment,
#   f(1) - f(0) - (phi'(0)+phi'(1))/2 = -phi'''/12
tt, a0, a1, a2, a3 = sp.symbols('tt a0 a1 a2 a3')
F = a0 + a1 * tt + a2 * tt ** 2 + a3 * tt ** 3
e4 = sp.expand(F.subs(tt, 1) - F.subs(tt, 0) - (sp.diff(F, tt).subs(tt, 0) + sp.diff(F, tt).subs(tt, 1)) / 2
               + sp.diff(F, tt, 3) / 12)
out.append("(i) det L(X) identity: %s; calT self-adjoint: %s; Cor 8.5 endpoint identity: %s; trapezoid: %s"
           % (e1 == 0, e2 == 0, e3 == 0, e4 == 0))
ok &= (e1 == 0 and e2 == 0 and e3 == 0 and e4 == 0)

# ---------------- (ii) exact Perron structure ----------------
def mat(a, b, c):
    return ((Fr(a), Fr(b)), (Fr(b), Fr(c)))
def mmul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(2)) for j in range(2)) for i in range(2))
def madd(A, B):
    return tuple(tuple(A[i][j] + B[i][j] for j in range(2)) for i in range(2))
def Lq(X, rr):
    return ((X[1][1], rr * X[0][1]), (rr * X[0][1], X[0][0]))
def side_map(H, Ks, rr):
    acc = mat(0, 0, 0)
    for K in Ks:
        acc = madd(acc, mmul(mmul(K, H), K))
    return Lq(acc, rr)  # positive constant t^2/2 omitted
def is_pd(X):
    return X[0][0] > 0 and X[0][0] * X[1][1] - X[0][1] * X[1][0] > 0
def is_psd_nonzero(X):
    return X[0][0] >= 0 and X[1][1] >= 0 and X[0][0] * X[1][1] - X[0][1] ** 2 >= 0 and (X[0][0] + X[1][1]) > 0
rr = Fr(3, 7)
full = [mat(1, 0, 0), mat(0, 1, 0), mat(0, 0, 1)]           # xx, xw, ww blocks present
noxw = [mat(1, 0, 0), mat(0, 0, 1), mat(2, 0, 3)]            # K_xw identically zero
inputs = [mat(1, 0, 0), mat(0, 0, 1)]
for p, q in itertools.product(range(-3, 4), range(-3, 4)):
    if (p, q) != (0, 0):
        inputs.append(((Fr(p * p), Fr(p * q)), (Fr(p * q), Fr(q * q))))
good_full = all(is_pd(side_map(side_map(H, full, rr), full, rr)) for H in inputs)
one_step_nonzero = all(is_psd_nonzero(side_map(H, full, rr)) for H in inputs)
bad_noxw = any(not is_pd(side_map(side_map(H, noxw, rr), noxw, rr)) for H in inputs)
four_noxw = any(not is_pd(side_map(side_map(side_map(side_map(H, noxw, rr), noxw, rr), noxw, rr), noxw, rr))
                for H in inputs)
out.append("(ii) with xx,xw,ww blocks: T nonzero on PSD: %s, T^2 strongly positive on rank-one and projector inputs: %s"
           % (one_step_nonzero, good_full))
out.append("     without xw blocks: T^2 fails strong positivity: %s, T^4 also fails: %s (role of K_xw != 0)"
           % (bad_noxw, four_noxw))
ok &= good_full and one_step_nonzero and bad_noxw and four_noxw

# ---------------- (iii) (A) invertibility and order norm ----------------
rng = np.random.default_rng(3)
def basis():
    B = []
    for s in range(2):
        for (i, j) in ((0, 0), (0, 1), (1, 1)):
            P = [np.zeros((2, 2)), np.zeros((2, 2))]
            P[s][i, j] = P[s][j, i] = 1.0
            B.append(P)
    return B
BAS = basis()
def to_vec(P):
    return np.array([P[0][0, 0], P[0][0, 1], P[0][1, 1], P[1][0, 0], P[1][0, 1], P[1][1, 1]])
def Lnp(X, rv):
    return np.array([[X[1, 1], rv * X[0, 1]], [rv * X[0, 1], X[0, 0]]])
def T_apply(P, K1, K2, rv, c):
    o1 = sum(K @ P[0] @ K for K in K1)
    o2 = sum(K @ P[1] @ K for K in K2)
    return [c * Lnp(o2, rv), c * Lnp(o1, rv)]
def T_matrix(K1, K2, rv, c):
    return np.column_stack([to_vec(T_apply(P, K1, K2, rv, c)) for P in BAS])
I_pair = to_vec([np.eye(2), np.eye(2)])
TR = np.array([1, 0, 1, 1, 0, 1.0])
min_sv_at1, min_sv_below, order_ok = np.inf, np.inf, True
for trial in range(200):
    rv = rng.uniform(-0.95, 0.95)
    K1 = [ (lambda A: (A + A.T) / 2)(rng.normal(size=(2, 2))) for _ in range(3)]
    K2 = [ (lambda A: (A + A.T) / 2)(rng.normal(size=(2, 2))) for _ in range(3)]
    T0 = T_matrix(K1, K2, rv, 1.0)
    rho = max(abs(np.linalg.eigvals(T0)))
    for target, store in ((1.0, 'at1'), (rng.uniform(0.2, 0.95), 'below')):
        T = T0 * target / rho
        eps = 0.7
        Aug = np.zeros((7, 7))
        Aug[:6, :6] = np.eye(6) - T
        Aug[:6, 6] = -eps * I_pair
        Aug[6, :6] = TR
        sv = np.linalg.svd(Aug, compute_uv=False).min()
        if store == 'at1':
            min_sv_at1 = min(min_sv_at1, sv / np.linalg.norm(Aug, 2))
        else:
            min_sv_below = min(min_sv_below, sv / np.linalg.norm(Aug, 2))
            # Prop 7.3: U = (I-T)^{-1} y', y' >= eps I; order norm of T <= 1 - eps/||U||_op
            yprime = eps * I_pair + to_vec([np.diag(rng.uniform(0, 1, 2)), np.diag(rng.uniform(0, 1, 2))])
            Uv = np.linalg.solve(np.eye(6) - T, yprime)
            U = [np.array([[Uv[0], Uv[1]], [Uv[1], Uv[2]]]), np.array([[Uv[3], Uv[4]], [Uv[4], Uv[5]]])]
            TUv = T @ Uv
            TU = [np.array([[TUv[0], TUv[1]], [TUv[1], TUv[2]]]), np.array([[TUv[3], TUv[4]], [TUv[4], TUv[5]]])]
            cnorm = 0.0
            for s in range(2):
                w, V = np.linalg.eigh(U[s])
                Uih = V @ np.diag(w ** -0.5) @ V.T
                cnorm = max(cnorm, max(abs(np.linalg.eigvalsh(Uih @ TU[s] @ Uih))))
            Uop = max(np.linalg.eigvalsh(U[0]).max(), np.linalg.eigvalsh(U[1]).max())
            if cnorm > 1 - eps / Uop + 1e-10:
                order_ok = False
out.append("(iii) (A) relative least singular value over 200 random positive maps: at radius one %.3e, below %.3e;"
           " order-norm bound of Prop 7.3 holds: %s" % (min_sv_at1, min_sv_below, order_ok))
ok &= (min_sv_at1 > 1e-8 and min_sv_below > 1e-8 and order_ok)

# ---------------- (iv) first-variation identities of Section 8 ----------------
theta, eps, tsq, rv = 0.35, 0.4, 0.8, 0.45
def calT_np(P):
    return [tsq / 2 * Lnp(P[1], rv), tsq / 2 * Lnp(P[0], rv)]
Tm = np.column_stack([to_vec(calT_np(P)) for P in BAS])
Tinv = np.linalg.inv(Tm)
G = np.diag([1, 2, 1, 1, 2, 1.0])  # trace pairing in the 6-vector coordinates
def pair(a, b):
    return a @ G @ b
y0 = to_vec([np.array([[0.5, 0.1], [0.1, 0.4]]), np.array([[0.6, -0.1], [-0.1, 0.5]])])
ystar = y0 + 1.3 * I_pair
def cumtrap(f, z):
    c = np.zeros_like(f)
    dz = np.diff(z)
    c[1:] = np.cumsum(0.5 * (f[1:] + f[:-1]) * dz[:, None] if f.ndim == 2 else 0.5 * (f[1:] + f[:-1]) * dz, axis=0)
    return c
def trap(f, z):
    return np.trapezoid(f, z, axis=0)

def explicit_part(Q0, qs, U, d, z):
    v = cumtrap(d, z)
    beta_p = (1 - theta) * d
    Q = Q0 + cumtrap(U, z)
    Y = y0 + eps * v[:, None] * I_pair
    R = Q - Y
    integrand = np.einsum('zi,ij,jk,zk->z', R, G, Tinv, R) * beta_p
    return -0.5 * pair(qs - ystar, Tinv @ (qs - ystar)) + 0.5 * trap(integrand, z)

def claimed_df(Q0, qs, U, d, z, dQ0, dqs, dU, dd):
    v = cumtrap(d, z); dv = cumtrap(dd, z)
    beta_p = (1 - theta) * d; dbeta = (1 - theta) * dv
    Q = Q0 + cumtrap(U, z); dQ = dQ0 + cumtrap(dU, z)
    Y = y0 + eps * v[:, None] * I_pair
    M = (Tinv @ (Q - Y).T).T
    Ms = Tinv @ (qs - ystar)
    return (pair(Ms, dqs) - trap(beta_p * np.einsum('zi,ij,zj->z', M, G, dQ), z)
            + trap(np.einsum('zi,ij,zj->z', M, G, U) * dbeta, z))

res = []
for Nz in (400, 1600, 6400):
    z = np.linspace(0, 1, Nz)
    U = np.array([to_vec([np.array([[1 + 0.3 * np.sin(3 * s), 0.2 * np.cos(s)], [0.2 * np.cos(s), 1.1]]),
                          np.array([[0.9, 0.1 * s], [0.1 * s, 1 + 0.2 * s * s]])]) for s in z])
    d = 1 + 0.5 * np.cos(2 * np.pi * z)
    d = d / trap(d, z)
    Q0 = y0 + 0.2 * I_pair
    qs = ystar + 0.5 * I_pair
    rng2 = np.random.default_rng(11)
    dQ0 = rng2.normal(size=6); dqs = rng2.normal(size=6)
    dU = np.outer(np.sin(z), rng2.normal(size=6)) + np.outer(z ** 2, rng2.normal(size=6))
    dd = np.cos(2 * np.pi * z) + 0.3 * np.sin(4 * np.pi * z)
    dd = dd - trap(dd, z)  # int dd = 0
    h = 1e-6
    num = (explicit_part(Q0 + h * dQ0, qs + h * dqs, U + h * dU, d + h * dd, z)
           - explicit_part(Q0 - h * dQ0, qs - h * dqs, U - h * dU, d - h * dd, z)) / (2 * h)
    df = claimed_df(Q0, qs, U, d, z, dQ0, dqs, dU, dd)
    res.append((Nz, num + df, abs(num) + abs(df)))
out.append("(iv) continuous prefix: delta(explicit part) + claimed delta f, for Nz=400,1600,6400: "
           + ", ".join("%.2e (scale %.2e)" % (a, b) for (_, a, b) in res))
ok &= abs(res[-1][1]) < 1e-5 * res[-1][2] and abs(res[-1][1]) < abs(res[0][1]) + 1e-12

# one interior jump: piece 1 on [0,1], jump interval [1,2] with U = Dj and power b_j, piece 2 on [2,3]
def jump_value_and_claim(Nz, vary):
    z1 = np.linspace(0, 1, Nz); z2 = np.linspace(0, 1, Nz); rho_ = np.linspace(0, 1, Nz)
    U1b = np.array([to_vec([np.array([[1 + 0.2 * s, 0.1], [0.1, 1.0]]), np.array([[1.0, 0.05], [0.05, 0.8 + 0.1 * s]])]) for s in z1])
    U2b = np.array([to_vec([np.array([[0.9, -0.1 * s], [-0.1 * s, 1.2]]), np.array([[1.1, 0.0], [0.0, 1.0 + 0.3 * s]])]) for s in z2])
    d1b = 0.6 * (1 + 0.3 * np.sin(np.pi * z1)); d2b = 1 + 0.2 * np.cos(np.pi * z2)
    tot = trap(d1b, z1) + trap(d2b, z2); d1b /= tot; d2b /= tot
    Djb = to_vec([np.array([[0.3, 0.05], [0.05, 0.2]]), np.array([[0.25, 0.0], [0.0, 0.35]])])
    Q0b = y0 + 0.2 * I_pair; qsb = ystar + 0.4 * I_pair
    Gam = to_vec([np.array([[0.2, 0.1], [0.1, -0.1]]), np.array([[0.05, 0.0], [0.0, 0.1]])])
    rng3 = np.random.default_rng(5)
    dU1 = np.outer(np.cos(z1), rng3.normal(size=6)); dU2 = np.outer(np.sin(z2), rng3.normal(size=6))
    dd1 = 0.5 + np.cos(np.pi * z1); dd2 = 0.5 + np.sin(np.pi * z2)  # int dd1 != 0 moves the jump
    shift = trap(dd1, z1) + trap(dd2, z2); dd2 = dd2 - shift / trap(np.ones_like(z2), z2)  # total int = 0
    dDj = rng3.normal(size=6); dQ0 = rng3.normal(size=6); dqs = rng3.normal(size=6)
    def state(s):
        U1 = U1b + s * dU1; U2 = U2b + s * dU2; d1 = d1b + s * dd1; d2 = d2b + s * dd2
        Dj = Djb + s * dDj; Q0 = Q0b + s * dQ0; qs = qsb + s * dqs
        v1 = cumtrap(d1, z1); vj = v1[-1]; v2 = vj + cumtrap(d2, z2)
        Q1 = Q0 + cumtrap(U1, z1); Q2 = Q1[-1] + Dj + cumtrap(U2, z2)
        return U1, U2, d1, d2, Dj, Q0, qs, v1, vj, v2, Q1, Q2
    def explicit(s):
        U1, U2, d1, d2, Dj, Q0, qs, v1, vj, v2, Q1, Q2 = state(s)
        val = -0.5 * pair(qs - ystar, Tinv @ (qs - ystar))
        for Q, v, dd_, zz in ((Q1, v1, d1, z1), (Q2, v2, d2, z2)):
            R = Q - (y0 + eps * v[:, None] * I_pair)
            val += 0.5 * trap(np.einsum('zi,ij,jk,zk->z', R, G, Tinv, R) * (1 - theta) * dd_, zz)
        return val
    num = (explicit(1e-6) - explicit(-1e-6)) / 2e-6
    U1, U2, d1, d2, Dj, Q0, qs, v1, vj, v2, Q1, Q2 = state(0.0)
    dv1 = cumtrap(dd1, z1); dvj = dv1[-1]; dv2 = dvj + cumtrap(dd2, z2)
    dQ1 = dQ0 + cumtrap(dU1, z1); dQ2 = dQ1[-1] + dDj + cumtrap(dU2, z2)
    M1 = (Tinv @ (Q1 - (y0 + eps * v1[:, None] * I_pair)).T).T
    M2 = (Tinv @ (Q2 - (y0 + eps * v2[:, None] * I_pair)).T).T
    Mj0, Mj1 = M1[-1], M2[0]
    Mj = Mj0[None, :] + rho_[:, None] * (Mj1 - Mj0)[None, :] + (rho_ * (1 - rho_))[:, None] * Gam[None, :]
    Ms = Tinv @ (qs - ystar)
    dbj = (1 - theta) * dvj
    claimed = pair(Ms, dqs)
    for M, dQ, U, d_, dv, zz in ((M1, dQ1, U1, d1, dv1, z1), (M2, dQ2, U2, d2, dv2, z2)):
        claimed += -trap((1 - theta) * d_ * np.einsum('zi,ij,zj->z', M, G, dQ), zz)
        claimed += trap(np.einsum('zi,ij,zj->z', M, G, U) * (1 - theta) * dv, zz)
    claimed += dbj * trap(np.einsum('zi,ij,j->z', Mj, G, Dj), rho_)   # jump interval: M_j : D_j * delta b_j
    aj = trap(np.einsum('zi,ij,j->z', Mj, G, Dj), rho_) - 0.5 * pair(Mj0 + Mj1, Dj)
    check_DjT = np.max(np.abs(Dj - Tm @ (Mj1 - Mj0)))
    return num + claimed, aj * dbj, check_DjT
jr = [jump_value_and_claim(Nz, True) for Nz in (400, 1600, 6400)]
out.append("(iv) one jump: total first variation vs a_j*delta b_j for Nz=400,1600,6400: "
           + ", ".join("%.6e vs %.6e" % (a, b) for (a, b, _) in jr)
           + "; max|D_j - calT(M_j(1)-M_j(0))| = %.1e" % jr[-1][2])
# quadrature error is O(Nz^-2): require relative agreement 1e-4 at Nz=6400 and a shrinking error
errs = [abs(a - b) for (a, b, _) in jr]
ok &= errs[-1] < 1e-4 * abs(jr[-1][1]) and errs[-1] < errs[0] / 50 and abs(jr[-1][1]) > 1e-4 and jr[-1][2] < 1e-12

out.append("RESULT: " + ("PASS" if ok else "FAIL"))
print("\n".join(out))

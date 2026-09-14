import numpy as np
from scipy.integrate import solve_ivp

a, beta, h = 1.0, 0.05, 1e4
eps = np.sqrt(a / h)
p, q, n = np.eye(3)
B = a * np.outer(p, q) + a * beta * np.outer(n, q)
assert abs(np.trace(B)) < 1e-12

def rhs(t, y):
    m, v, pp, qq, hh = y[:3], y[3:6], y[6:9], y[9:12], y[12]
    Bpp, Bqq, Bpq = pp @ B @ pp, qq @ B @ qq, pp @ B @ qq
    Mt = B + hh * np.outer(qq, pp)
    Mv = Mt @ v
    return np.concatenate([-Mt.T @ m,
                           -Mv + 2 * m * (m @ Mv) / (m @ m),
                           -B.T @ pp + Bpp * pp,
                           -B @ qq + 2 * Bpq * pp + Bqq * qq,
                           [-hh * (Bpp + Bqq)]])

x_tar = 2.0
tau_tar = x_tar / np.sqrt(beta)
t_tar = eps * tau_tar / a
y0 = np.concatenate([n, q, p, q, [h]])
sol = solve_ivp(rhs, (0, t_tar), y0, rtol=1e-11, atol=1e-13, dense_output=True)

t = np.linspace(0, t_tar, 2001)
Y = sol.sol(t)
m, v, pf, qf, hf = Y[:3], Y[3:6], Y[6:9], Y[9:12], Y[12]
nf = np.cross(pf, qf, axis=0)
Mt = B[None] + hf[:, None, None] * np.einsum("it,jt->tij", qf, pf)
M = Mt[-1]
tau = a * t / eps
x = np.sqrt(beta) * tau
vnorm = np.linalg.norm(v, axis=0)
mMv = np.einsum("it,tij,jt->t", m, Mt, v)

print(f"a={a} beta={beta} h={h:.0e} eps={eps:.3g}  t_tar={t_tar:.4f} (tau_tar={tau_tar:.2f})\n")
print("transversality  max|m.v| =", f"{np.max(np.abs(np.einsum('it,it->t', m, v))):.1e}")
i1 = np.argmin(np.abs(x - 1))
print(f"(4.22) growth to x=1: |v| = {vnorm[i1]:.2f}, bound cosh(tau/sqrt2) = {np.cosh(tau[i1]/np.sqrt(2)):.2f}, "
      f"exp(1/sqrt(beta)) = {np.exp(1/np.sqrt(beta)):.1f}")
print(f"       |v| at target x={x_tar}: {vnorm[-1]:.2f}   (|v|/|v(x=1)| = {vnorm[-1]/vnorm[i1]:.2f})")
mask = tau >= 1
print(f"(4.9)  m.Mv > 0 for tau>=1: {np.all(mMv[mask] > 0)}   (min over tau>=1 = {mMv[mask].min():.3g}; "
      f"sign changes for tau<1: {np.sum(np.diff(np.sign(mMv[~mask])) != 0)})")
p2, q2 = m[:, -1] / np.linalg.norm(m[:, -1]), v[:, -1] / np.linalg.norm(v[:, -1])
n2 = np.cross(p2, q2)
a2 = p2 @ M @ q2
beta2 = (n2 @ M @ q2) / a2
print(f"(4.10) a2/a = {a2/a:.4f}   (claim 1 +- {x_tar**-4 + beta/x_tar**2:.3f})")
print(f"       beta2 * x_tar^2 = {beta2 * x_tar**2:.4f}   (claim 1 +- {np.sqrt(beta):.2f})")
x_prev = 1 / np.sqrt(beta)
print(f"(4.11) p2.Mp2 = {p2 @ M @ p2:.3f}   vs  -sqrt(h)/(x_prev x_tar) = {-np.sqrt(h)/(x_prev*x_tar):.3f}")
print(f"       new frame orthonormal: p2.q2 = {p2@q2:.1e}, |n2| = {np.linalg.norm(n2):.6f}")
print(f"       new frame vs old (p2.p, p2.n, q2.q) = ({p2@pf[:,-1]:.3f}, {p2@nf[:,-1]:.3f}, {q2@qf[:,-1]:.3f})")
P0, Q0 = x**2, -2 * beta * tau
mp, mq, mn = np.einsum("it,it->t", pf, m), np.einsum("it,it->t", qf, m), np.einsum("it,it->t", nf, m)
print(f"\n(4.17) ideal ray  max|m_p - x^2| = {np.max(np.abs(mp - P0)):.2e}, "
      f"max|m_q/eps - Q0| = {np.max(np.abs(mq/eps - Q0)):.2e}, max|m_n - 1| = {np.max(np.abs(mn-1)):.2e}")
print(f"       frame rotation: p(t_tar).p(0) = {pf[:,-1]@p:.4f}, h(t_tar)/h(0) = {hf[-1]/h:.4f}")

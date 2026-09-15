"""Stage-one packet-on-parent experiment for the OpenAI Euler blowup mechanism (Secs. 2.1, 4).

Question: does a localized high-frequency packet riding on a real, compactly
supported, odd Euler parent flow amplify and rotate its gradient at the origin
the way the modulation ODEs (2.4)/(4.1) predict?

    m' = -M^T m,   v' = -M v + 2 m (m . M v)/|m|^2,      leading gradient  alpha v (x) m.

Protocol (all runs odd-symmetric, so the origin is a fixed particle, fixed dt):
  R0  parent alone                    -> M(t) = grad u(0, t), recorded every step
  R1  parent + packet, amplitude a1   -> G1(t)
  R2  parent + packet, amplitude a2   -> G2(t)
  measured increment   dG_i(t) = G_i(t) - M(t)
  predicted increment  dG_pred(t) = alpha_i v(t) (x) m(t), ODE driven by the *recorded* M(t)
  reference            same ODE with M frozen at M(0) (the paper's constant-shear idealisation)

Pressure-closure diagnostic (added 2026-09-15). At the fixed point the exact gradient equation
is dG' = -(M dG + dG M) - dH with dH = Hess p_1(0) - Hess p_0(0) the packet's pressure Hessian
(u(0) = w(0) = 0 by oddness, so no advection or parent-curvature terms). The modulation ODE is
exactly this equation with the plane-wave closure dH_wkb = -2 m m^T (m.M dG m)/|m|^4, which
is its only approximation. Both dH (measured every chunk) and dH_wkb (from the measured dG and
the ODE's m) are tabulated, so a departure is attributed to the closure, not to "the shear".
The parent's shear-uniformity scale L_par = sqrt(|M|/|grad^3 u(0)|) and the WKB parameter
K|m| L_par are printed alongside.

Parent:  u = curl[ chi(|x|/R) A ],  chi = exp(-(r/R)^4),  A = (M0 x) x x / 3  so that grad u(0) = M0 exactly
         (curl(x x v) = -3 v for linear div-free v = M0 x), M0 = B + h q p^T with
         B = a p q^T + a beta n q^T, frame (p, q, n) = (e_x, e_y, e_z) as in Sec. 4.1.
Packet:  w = (alpha/K) chi1(|x|/l) q sin(K n . x), Leray-projected; grad w(0) = alpha q (x) n.

Usage:  python packet_experiment.py [N] [h] [K] [ell] [T] [P] [frozen]
        (P = total device count; EULER_DECOMP=auto|slab|block, EULER_MESH=2x4 override;
         "frozen": hold the parent stationary with the static force f = -P[u_par x omega_par]
         (steady_force), so the packet rides on genuinely constant shear and the frozen-M ODE
         is the exact prediction to test)
Outputs: packet_results_N{N}_h{h}_K{K}_ell{ell}[_frozen].npz, packet_experiment_N{N}_h{h}_K{K}_ell{ell}[_frozen].png,
         and a table on stdout.
"""
import os
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp
from scipy.integrate import solve_ivp

from euler3d import (setup, make_advance, make_diagnostics, make_origin_diagnostics, make_origin_curvature, to_hat,
                     analyticity_strip, init_distributed, local_slices, spmd, state_spec, curl_hat, project,
                     enforce_odd, steady_force, REAL)

# ---------------------------------------------------------------- parameters
N = int(sys.argv[1]) if len(sys.argv) > 1 else 128
h = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
K = int(sys.argv[3]) if len(sys.argv) > 3 else 16
ell = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6
T = float(sys.argv[5]) if len(sys.argv) > 5 else 1.2
P = int(sys.argv[6]) if len(sys.argv) > 6 else 1
FROZEN = len(sys.argv) > 7 and sys.argv[7].lower() in ("frozen", "1", "true")
a, beta = 1.0, 0.05
R = float(os.environ.get("PKT_R", 1.2))       # parent size; the shear is uniform to O((r/R)^4) inside it
CFL = float(os.environ.get("PKT_CFL", 0.4))   # dt = CFL dx / max|u|
alphas = (0.05, 0.10)
L = 2 * np.pi

p, q, n = np.eye(3)
B = a * np.outer(p, q) + a * beta * np.outer(n, q)
M0 = B + h * np.outer(q, p)


# ---------------------------------------------------------------- host-side fields
def envelope(r, scale):
    """Super-Gaussian exp(-(r/scale)^4): flat near the origin, negligible beyond ~2*scale.

    Not compactly supported, but its spectral tail decays far faster than a
    C-infinity bump's exp(-c sqrt k), which at 64^3..128^3 otherwise removes a
    large part of the origin gradient under dealiasing (the origin sums every
    mode's derivative in phase). Corrections to grad u(0) from the envelope
    vanish there to O(r^2), so grad u(0) = M0 exactly.
    """
    return np.exp(-(r / scale) ** 4)


def centred_coords(g, mesh):
    """Coordinates in [-pi, pi) with the origin at grid point 0; only this process's block in multi-process runs."""
    x = np.arange(g.shape[0]) * (L / g.shape[0])
    x = (x + np.pi) % (2 * np.pi) - np.pi
    xs, ys = local_slices(g, mesh)
    return np.meshgrid(x[xs], x[ys], x, indexing="ij")


def parent_state(g, mesh):
    """Spectral parent state: curl (on device) of the host-built vector potential A = chi (M0 x) x x / 3."""
    X, Y, Z = centred_coords(g, mesh)
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    xs = np.stack([X, Y, Z])
    v = np.einsum("ij,j...->i...", M0, xs)
    A = envelope(r, R) * np.cross(v, xs, axis=0) / 3.0
    A_hat = to_hat(A, g, mesh)
    curl = spmd(lambda Ah: enforce_odd(curl_hat(Ah, g.local()) * g.local().dealias()), g, mesh,
                in_specs=(state_spec(g),), out_specs=state_spec(g))
    return curl(A_hat)


def packet_state(g, mesh, alpha):
    """Spectral packet state: Leray projection (on device) of (alpha/K) chi1 q sin(K n.x)."""
    X, Y, Z = centred_coords(g, mesh)
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    phase = K * (n[0] * X + n[1] * Y + n[2] * Z)
    w = (alpha / K) * envelope(r, ell) * np.sin(phase) * q[:, None, None, None]
    proj = spmd(lambda wh: enforce_odd(project(wh, g.local())), g, mesh,
                in_specs=(state_spec(g),), out_specs=state_spec(g))
    return proj(to_hat(w, g, mesh))


# ---------------------------------------------------------------- packet ODE
def packet_ode(times, Mseries, m0, v0):
    """Integrate m' = -M^T m, v' = -Mv + 2m(m.Mv)/|m|^2 with M(t) interpolated from samples."""
    def M_of(t):
        i = np.clip(np.searchsorted(times, t) - 1, 0, len(times) - 2)
        w = (t - times[i]) / (times[i + 1] - times[i])
        return (1 - w) * Mseries[i] + w * Mseries[i + 1]

    def rhs(t, y):
        m, v = y[:3], y[3:]
        M = M_of(t)
        Mv = M @ v
        return np.concatenate([-M.T @ m, -Mv + 2 * m * (m @ Mv) / (m @ m)])

    sol = solve_ivp(rhs, (times[0], times[-1]), np.concatenate([m0, v0]), t_eval=times,
                    rtol=1e-11, atol=1e-13, method="DOP853")
    return sol.y[:3].T, sol.y[3:].T


# ---------------------------------------------------------------- runs
def run_case(g, mesh, u_hat, dt, nsteps, label, chunk=25, f_hat=None, origin=None, curvature=None):
    """Advance nsteps; returns (times, grad u(0) per step, final strip width, Hessian p(0) and
    |grad^3 u(0)| sampled at t=0 and every chunk boundary)."""
    assert nsteps % chunk == 0
    diag = make_diagnostics(g, mesh)
    origin = origin or make_origin_diagnostics(g, mesh)
    curvature = curvature or make_origin_curvature(g, mesh)
    adv = make_advance(g, chunk, mesh=mesh, dt_fixed=dt, odd=True, record_origin=True, forced=f_hat is not None)
    t, bkm, wp, dp = 0.0, 0.0, 0.0, 0.0
    times, grads = [], []
    hess = [np.asarray(origin(u_hat)[1])]
    curv = [float(jnp.linalg.norm(curvature(u_hat)))]
    wall = time.time()
    done = 0
    while done < nsteps:
        u_hat, t, _, bkm, wp, dp, rt, rg = adv(u_hat, t, 1e9, bkm, wp, dp, f_hat)
        times.append(np.asarray(rt)); grads.append(np.asarray(rg))
        done += chunk
        t = float(t)
        hess.append(np.asarray(origin(u_hat)[1]))
        curv.append(float(jnp.linalg.norm(curvature(u_hat))))
        d = diag(u_hat)
        delta, _, _ = analyticity_strip(d["spectrum"], g)
        if jax.process_index() == 0:
            print(f"  {label}: t={t:.4f} E={float(d['energy']):.8f} |w|max={float(d['wmax']):.3f} "
                  f"delta={delta:.3e} ({'ok' if delta >= 2 * g.dx else 'UNDER-RESOLVED'}) "
                  f"|grad u(0)|={float(jnp.linalg.norm(d['gradient'])):.4f} ({time.time() - wall:.0f}s)", flush=True)
    G_end = np.asarray(origin(u_hat)[0])
    times = np.concatenate(times); grads = np.concatenate(grads)
    return np.append(times, t), np.concatenate([grads, G_end[None]]), float(delta), np.stack(hess), np.array(curv)


def main():
    init_distributed()
    g, mesh = setup(N, L, P)
    if jax.process_index() != 0:                       # rank 0 prints; everyone computes
        import builtins
        globals()["print"] = lambda *a, **k: None
    print(f"N={N} h={h} K={K} ell={ell} T={T} P={P} R={R} mesh={g.mesh_shape}  kcut={g.kcut:.1f}  K*ell={K * ell:.1f}  "
          f"eps=sqrt(a/h)={np.sqrt(a / h):.3f}  tau(T)={a * T / np.sqrt(a / h):.2f}  x(T)={np.sqrt(beta) * a * T / np.sqrt(a / h):.2f}"
          + ("  parent FROZEN by steady_force" if FROZEN else ""))

    u_par = parent_state(g, mesh)
    f_par = steady_force(u_par, g, mesh) if FROZEN else None
    umax = float(make_diagnostics(g, mesh)(u_par)["umax"])
    chunk = 25
    dt = CFL * g.dx / umax
    nsteps = chunk * int(np.ceil(T / dt / chunk))
    dt = T / nsteps
    print(f"parent |u|max={umax:.3f}  dt={dt:.5f}  steps={nsteps}")

    origin, curvature = make_origin_diagnostics(g, mesh), make_origin_curvature(g, mesh)
    t0, M_t, delta0, H0, D0 = run_case(g, mesh, u_par, dt, nsteps, "R0 parent", f_hat=f_par,
                                       origin=origin, curvature=curvature)
    print("grad u(0) at t=0 measured:\n", np.array2string(M_t[0], precision=4), "\nprescribed M0:\n", M0)
    if FROZEN:
        print(f"frozen parent check: max_t |M(t) - M(0)| = {np.max(np.abs(M_t - M_t[0])):.2e} (should be roundoff)")

    results = {}
    for i, alpha in enumerate(alphas, 1):
        u = u_par + packet_state(g, mesh, alpha)
        ti, Gi, deltai, Hi, _ = run_case(g, mesh, u, dt, nsteps, f"R{i} alpha={alpha}", f_hat=f_par,
                                         origin=origin, curvature=curvature)
        results[alpha] = (ti, Gi, deltai, Hi)

    # predictions
    m_rec, v_rec = packet_ode(t0, M_t, n, q)
    m_frz, v_frz = packet_ode(t0, np.repeat(M0[None], len(t0), axis=0), n, q)

    # ---- comparison table
    print("\n t      |dG|/alpha (meas a1, a2)  pred(recM)  pred(frozenM)   align(meas,pred)  rank1(s2/s1)  "
          "linearity(dG2/dG1)  K|m|")
    rows = []
    idx = np.unique(np.linspace(0, len(t0) - 1, 13).astype(int))
    for j in idx:
        line = [t0[j]]
        dGs = []
        for alpha in alphas:
            dG = results[alpha][1][j] - M_t[j]
            dGs.append(dG)
            line.append(np.linalg.norm(dG) / alpha)
        pred = np.outer(v_rec[j], m_rec[j])
        predf = np.outer(v_frz[j], m_frz[j])
        line += [np.linalg.norm(pred), np.linalg.norm(predf)]
        dG1 = dGs[0]
        line.append(np.sum(dG1 * pred) / (np.linalg.norm(dG1) * np.linalg.norm(pred)))
        s = np.linalg.svd(dG1, compute_uv=False)
        line.append(s[1] / s[0])
        line.append(np.linalg.norm(dGs[1]) / np.linalg.norm(dGs[0]))
        line.append(K * np.linalg.norm(m_rec[j]))
        rows.append(line)
        print(f"{line[0]:5.3f}  {line[1]:8.3f} {line[2]:8.3f}   {line[3]:8.3f}    {line[4]:8.3f}      "
              f"{line[5]:7.4f}         {line[6]:.2e}        {line[7]:.3f}        {line[8]:5.1f}")

    # ---- pressure-closure diagnostic: measured packet pressure Hessian vs the plane-wave closure
    jH = np.arange(0, len(t0), chunk)                  # chunk boundaries (t0 has nsteps+1 entries)
    assert len(jH) == len(H0), (len(jH), len(H0))
    alpha = alphas[0]
    print("\n pressure closure at the origin (alpha=%.2f; dH = Hess p(0) increment, dH_wkb = -2 m m^T (m.M dG m)/|m|^4"
          " from the measured dG):" % alpha)
    print(" t      |dH|/a   |dH_wkb|/a  |dH-dH_wkb|/|dH|  <dH,dH_wkb>  |mm^T-frac|  lin(dH2/dH1)  |MdG+dGM|/a   L_par   K|m|L_par")
    closure = []
    for i, j in enumerate(jH):
        M = M_t[j]; m = m_rec[j]
        dG = (results[alpha][1][j] - M) / alpha
        dH = (results[alpha][3][i] - H0[i]) / alpha
        mm = np.outer(m, m) / (m @ m)
        dH_wkb = -2 * mm * (m @ M @ dG @ m) / (m @ m)
        nH, nW = np.linalg.norm(dH), np.linalg.norm(dH_wkb)
        rel = np.linalg.norm(dH - dH_wkb) / nH if nH > 0 else np.nan
        cos = np.sum(dH * dH_wkb) / (nH * nW) if nH * nW > 0 else np.nan
        frac = abs(m @ dH @ m) / (m @ m) / nH if nH > 0 else np.nan
        dH2 = results[alphas[1]][3][i] - H0[i]
        lin = np.linalg.norm(dH2) / np.linalg.norm(results[alpha][3][i] - H0[i]) if nH > 0 else np.nan
        local = np.linalg.norm(M @ dG + dG @ M)
        L_par = np.sqrt(np.linalg.norm(M) / D0[i]) if D0[i] > 0 else np.inf
        closure.append([t0[j], nH, nW, rel, cos, frac, lin, local, L_par, K * np.linalg.norm(m) * L_par])
        print(f"{t0[j]:5.3f}  {nH:8.3f}  {nW:8.3f}      {rel:7.3f}        {cos:7.4f}     {frac:7.3f}      {lin:6.3f}       "
              f"{local:8.3f}     {L_par:6.3f}   {K * np.linalg.norm(m) * L_par:7.1f}")
    closure = np.array(closure)

    # ---- frame transfer at the end (paper's (4.10)/(4.11) quantities), from the measured increment
    j = len(t0) - 1
    dG = results[alphas[0]][1][j] - M_t[j]
    U, s, Vt = np.linalg.svd(dG)
    q2_meas, p2_meas = U[:, 0] * np.sign(U[:, 0] @ v_rec[j]), Vt[0] * np.sign(Vt[0] @ m_rec[j])
    p2_ode, q2_ode = m_rec[j] / np.linalg.norm(m_rec[j]), v_rec[j] / np.linalg.norm(v_rec[j])
    M_end = M_t[j]
    print(f"\nend t={t0[j]:.3f}: measured rank-one directions vs ODE:  p2.p2_ode={p2_meas @ p2_ode:.5f}  "
          f"q2.q2_ode={q2_meas @ q2_ode:.5f}")
    print(f"  ray turned from n toward p: p2 = {np.array2string(p2_ode, precision=3)}   "
          f"(4.11) compression p2.M(t)p2 = {p2_ode @ M_end @ p2_ode:.3f} (ODE), {p2_meas @ M_end @ p2_meas:.3f} (meas)")
    a2 = p2_ode @ M_end @ q2_ode
    n2 = np.cross(p2_ode, q2_ode)
    print(f"  (4.10) a2/a = {a2 / a:.4f}   beta2 = {(n2 @ M_end @ q2_ode) / a2:.4f}   "
          f"[paper asymptotics need x_tar>=2; here x(T)={np.sqrt(beta) * a * T / np.sqrt(a / h):.2f}]")
    print(f"  resolution at end: delta/2dx = R0 {delta0 / (2 * g.dx):.2f}, "
          + ", ".join(f"R{i} {results[al][2] / (2 * g.dx):.2f}" for i, al in enumerate(alphas, 1)))

    if jax.process_index() != 0:
        return
    tag = (f"_N{N}_h{h:g}_K{K}_ell{ell:g}" + (f"_R{R:g}" if R != 1.2 else "") + (f"_cfl{CFL:g}" if CFL != 0.4 else "")
           + ("_frozen" if FROZEN else ""))
    np.savez(f"packet_results{tag}.npz", t=t0, M=M_t, alphas=np.array(alphas),
             G=np.stack([results[al][1] for al in alphas]), m_rec=m_rec, v_rec=v_rec, m_frz=m_frz, v_frz=v_frz,
             M0=M0, params=np.array([N, h, K, ell, T, a, beta, R]),
             tH=t0[jH], H0=H0, H=np.stack([results[al][3] for al in alphas]), D0=D0, closure=closure)

    # ---- figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 4, figsize=(20, 4.2))
        for alpha, c in zip(alphas, ("C0", "C1")):
            dG = results[alpha][1] - M_t
            ax[0].plot(t0, np.linalg.norm(dG, axis=(1, 2)) / alpha, c, label=f"measured, alpha={alpha}")
        ax[0].plot(t0, np.linalg.norm(v_rec, axis=1) * np.linalg.norm(m_rec, axis=1), "k--", label="ODE, recorded M(t)")
        ax[0].plot(t0, np.linalg.norm(v_frz, axis=1) * np.linalg.norm(m_frz, axis=1), "k:", label="ODE, frozen M0")
        ax[0].set_xlabel("t"); ax[0].set_ylabel("|dG(0)| / alpha  (= |v||m|)"); ax[0].set_yscale("log"); ax[0].legend(fontsize=8)
        ax[0].set_title("packet gradient amplification at the origin")
        dG = results[alphas[0]][1] - M_t
        pred = np.einsum("ti,tj->tij", v_rec, m_rec)
        align = np.sum(dG * pred, axis=(1, 2)) / (np.linalg.norm(dG, axis=(1, 2)) * np.linalg.norm(pred, axis=(1, 2)))
        sv = np.linalg.svd(dG, compute_uv=False)
        ax[1].plot(t0, align, label="alignment <dG, v(x)m>"); ax[1].plot(t0, sv[:, 1] / sv[:, 0], label="rank-one defect s2/s1")
        ax[1].set_xlabel("t"); ax[1].set_ylim(-0.05, 1.05); ax[1].legend(fontsize=8); ax[1].set_title("direction of the increment")
        for i in range(3):
            for jj in range(3):
                ax[2].plot(t0, M_t[:, i, jj], label=f"M{'xyz'[i]}{'xyz'[jj]}")
        ax[2].set_xlabel("t"); ax[2].set_title("parent gradient at the origin"); ax[2].legend(fontsize=7, ncol=3)
        ax[3].plot(closure[:, 0], closure[:, 1], "C0", label="|dH| measured")
        ax[3].plot(closure[:, 0], closure[:, 2], "k--", label="|dH_wkb| plane-wave closure")
        ax[3].plot(closure[:, 0], closure[:, 7], "C2:", label="|M dG + dG M| (local term)")
        ax[3].set_xlabel("t"); ax[3].set_yscale("log"); ax[3].legend(fontsize=8)
        ax[3].set_title("packet pressure Hessian at the origin")
        fig.tight_layout(); fig.savefig(f"packet_experiment{tag}.png", dpi=130)
        print(f"wrote packet_experiment{tag}.png")
    except ImportError:
        print("matplotlib not available, skipped the figure")


if __name__ == "__main__":
    main()

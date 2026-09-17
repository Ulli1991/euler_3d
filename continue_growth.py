"""Phase 3: continuation in the window T of the adjoint enstrophy-growth maximizers.

For each T in CONT_T (increasing), maximise J = Z(T) (or OPT_OBJ) over initial fields on
ONE fixed constraint manifold {K = K0, Z = Z0, |k| <= kmax} — the constants come from the
first seed and never change, so the branch is comparable across windows — warm-starting
each window from the previous window's optimum.

Branch diagnostics (the Ayala–Protas question, Euler version):
  * J*(T)/Z0: exponential in T (fit) or super-exponential (curvature of log J* vs T)?
  * (Z, dZ/dt) along every optimal trajectory, and the branch fit
    log max dZ/dt vs log Z(argmax) across windows: alpha > 1 is self-amplifying
    (blowup-consistent), alpha <= 1 saturates.  Only resolved points enter the fits
    (analyticity strip >= 2 dx).

Usage:  python continue_growth.py [N] [iters_per_T] [P]
        env: CONT_T="0.2,0.4,0.6,0.8" (required)   CONT_RESUME=1 (skip T with saved optimum)
             OPT_OBJ / OPT_ODD / OPT_CFL / OPT_INNER / OPT_ELL / OPT_KMAX / OPT_SEED / OPT_RNG
             as in optimize_growth.py
Outputs: opt_u0_N{N}_kmax{kmax:g}_T{T:.2f}.npy per window, continuation.npz, continuation.png, table on stdout.
"""
import os
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding

from euler3d import (setup, spmd, fft, project, init_distributed, local_slices, grid_points,
                     make_diagnostics, make_advance, analyticity_strip, state_spec, phys_spec, REAL)
from optimize_growth import AdaptiveObjective, optimize, save_field


def tag(N, kmax, T):
    return f"opt_u0_N{N}_kmax{kmax:g}_T{T:.2f}.npy"


def trajectory(g, mesh, diag, u_hat, nsteps, dt, n_inner, odd):
    """(t, Z, wmax, delta) along the optimum with the standard driver."""
    adv = make_advance(g, n_inner, mesh=mesh, dt_fixed=dt, odd=odd)
    d = diag(u_hat)
    t, bkm, wp, dp = 0.0, 0.0, 0.0, 0.0
    rows = [(0.0, float(d["enstrophy"]), float(d["wmax"]), analyticity_strip(d["spectrum"], g)[0])]
    for _ in range(nsteps // n_inner):
        u_hat, t, _, bkm, wp, dp = adv(u_hat, t, 1e9, bkm, wp, dp)
        d = diag(u_hat)
        rows.append((float(t), float(d["enstrophy"]), float(d["wmax"]), analyticity_strip(d["spectrum"], g)[0]))
    return np.array(rows), float(bkm)


def growth_stats(traj, two_dx):
    """max dZ/dt over the resolved part (centred differences), and Z there."""
    t, Z, delta = traj[:, 0], traj[:, 1], traj[:, 3]
    ok = delta >= two_dx
    if ok.sum() < 3:
        return None, None, float(ok.mean())
    dZ = np.gradient(Z, t)
    i = int(np.argmax(np.where(ok, dZ, -np.inf)))
    return float(dZ[i]), float(Z[i]), float(ok.mean())


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    P = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    Ts = [float(s) for s in os.environ["CONT_T"].split(",")]
    assert Ts == sorted(Ts), "CONT_T must be increasing (each window warm-starts the next)"
    resume = os.environ.get("CONT_RESUME", "0") == "1"
    objective = os.environ.get("OPT_OBJ", "enstrophy")
    odd = os.environ.get("OPT_ODD", "0") == "1"
    cfl = float(os.environ.get("OPT_CFL", "0.25"))
    tail_max = float(os.environ.get("OPT_TAIL", "0")) or None   # resolution guard; 0 disables
    n_inner = int(os.environ.get("OPT_INNER", "10"))
    levels = int(os.environ.get("OPT_LEVELS", "8"))    # step-count variants up to n_inner * 2^(levels-1)

    init_distributed()
    g, mesh = setup(N, P=P)
    main_proc = jax.process_index() == 0
    log = (lambda *a, **k: print(*a, **k, flush=True)) if main_proc else (lambda *a, **k: None)
    diag = make_diagnostics(g, mesh)

    def load_field(path):
        # Every rank loads the identical GLOBAL array; device_put shards it. (Passing per-rank
        # local blocks to device_put(NamedSharding) fails the "same on each process" check.)
        u = np.load(path)
        assert u.shape == (3, *g.shape), f"{path} has shape {u.shape}, expected {(3, *g.shape)} (wrong N?)"
        return jax.device_put(np.asarray(u), NamedSharding(mesh, phys_spec(g))) if g.P > 1 else jnp.asarray(u, REAL)

    # seed and the one constraint manifold for the whole branch (as optimize_growth.main)
    if os.environ.get("OPT_SEED"):
        u0 = load_field(os.environ["OPT_SEED"])
    else:
        X, Y, Z = grid_points(g, x_slice=slice(None), y_slice=slice(None))   # GLOBAL coords on every rank (device_put shards)
        u0 = np.stack([np.sin(X) * np.cos(Y) * np.cos(Z), -np.cos(X) * np.sin(Y) * np.cos(Z), np.zeros_like(X)])
        rng = np.random.default_rng(int(os.environ.get("OPT_RNG", "0")))
        for kx_, ky_, kz_ in rng.integers(1, 4, size=(6, 3)):
            ph = rng.uniform(0, 2 * np.pi, 3)
            u0 = u0 + 0.05 * np.stack([np.sin(kx_ * X + ph[0]) * np.cos(ky_ * Y) * np.cos(kz_ * Z),
                                       np.cos(kx_ * X) * np.sin(ky_ * Y + ph[1]) * np.cos(kz_ * Z),
                                       np.cos(kx_ * X) * np.cos(ky_ * Y) * np.sin(kz_ * Z + ph[2])])
        u0 = jax.device_put(np.asarray(u0), NamedSharding(mesh, phys_spec(g))) if g.P > 1 else jnp.asarray(u0, REAL)

    Z0 = 0.5 * g.volume
    d0 = diag(spmd(lambda u: project(fft(u, g.local()) * g.local().dealias(), g.local()), g, mesh,
                   in_specs=(phys_spec(g),), out_specs=state_spec(g))(u0))
    ell = float(os.environ.get("OPT_ELL", np.sqrt(float(d0["energy"]) / float(d0["enstrophy"]))))
    K0 = Z0 * ell ** 2
    kmax = float(os.environ.get("OPT_KMAX", (2 * np.pi / g.L) * N / 6.0))
    umax_fn = lambda u_hat: diag(u_hat)["umax"]
    two_dx = 2 * g.dx
    log(f"continuation: N={N} mesh={g.mesh_shape} objective={objective} odd={odd} iters/T={iters} "
        f"tail_guard={tail_max}\n"
        f"manifold (fixed for the branch): Z0={Z0:.3f} K0={K0:.3f} ell={ell:.4f} kmax={kmax:.1f}\n"
        f"windows T = {Ts}")

    def restore_feasible(u_warm, u_tame, J):
        """Blend an infeasible warm start toward the branch's original seed until the window's
        trajectory satisfies the resolution guard (bisection on forward evaluations only)."""
        tail = J.tail(u_warm)
        if tail_max is None or tail < tail_max:
            return u_warm, 0.0
        lo, hi = 0.0, 1.0                                   # theta: 0 = warm, 1 = tame seed
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            t_mid = J.tail((1 - mid) * u_warm + mid * u_tame)
            lo, hi = (mid, hi) if t_mid >= 0.9 * tail_max else (lo, mid)
        return (1 - hi) * u_warm + hi * u_tame, hi

    u_seed0 = u0
    branch = []
    trajs = {}
    for T in Ts:
        if resume and os.path.exists(tag(N, kmax, T)):
            u0 = load_field(tag(N, kmax, T))
            log(f"\n== T={T}: resumed from {tag(N, kmax, T)}")
            J = AdaptiveObjective(g, mesh, T, K0, Z0, objective, odd, n_inner, kmax, umax_fn, cfl=cfl, levels=levels)
            j = float(J.value(u0)[0])
            hist = [dict(it=0, J=j, gnorm=np.nan, step=np.nan, cfl=np.nan, nsteps=J.choose(u0))]
            u_opt = u0
        else:
            current = f"opt_u0_current_N{N}_kmax{kmax:g}_T{T:.2f}.npy"
            if resume and os.path.exists(current):       # a crashed attempt left mid-window progress
                u0 = load_field(current)
                log(f"\n== T={T}: warm-restarting from mid-window checkpoint {current}")
            else:
                log(f"\n== T={T}: optimising from the T={branch[-1]['T'] if branch else 'seed'} optimum")
            J = AdaptiveObjective(g, mesh, T, K0, Z0, objective, odd, n_inner, kmax, umax_fn, cfl=cfl, levels=levels)
            u0, theta = restore_feasible(u0, u_seed0, J)
            if theta > 0:
                log(f"T={T}: warm start violated the resolution guard; blended {theta:.3f} toward the branch seed")
            t0 = time.time()
            u_opt, hist = optimize(J, J.pp, u0, iters, tail_max=tail_max, log=log, checkpoint=current)
            log(f"T={T}: {len(hist) - 1} accepted steps in {time.time() - t0:.0f}s")
            save_field(tag(N, kmax, T), u_opt)     # all ranks: collective gather, rank 0 writes
        nsteps = J.choose(u_opt)
        traj, bkm = trajectory(g, mesh, diag, J.prep(u_opt), nsteps, T / nsteps, n_inner, odd)
        dZmax, Z_at, res_frac = growth_stats(traj, two_dx)
        trajs[T] = traj
        branch.append(dict(T=T, J=hist[-1]["J"], nsteps=nsteps, bkm=bkm, dZmax=dZmax, Z_at=Z_at,
                           res_frac=res_frac, res_end=traj[-1, 3] / two_dx))
        log(f"T={T}: J/Z0={hist[-1]['J'] / Z0:.4f}  max dZ/dt={dZmax if dZmax else float('nan'):.3f} "
            f"at Z/Z0={(Z_at / Z0) if Z_at else float('nan'):.3f}  BKM={bkm:.3f}  "
            f"resolved {res_frac * 100:.0f}% of the window (end delta/2dx={traj[-1, 3] / two_dx:.2f})")
        u0 = u_opt
        del J                                    # drop this window's compiled variants

    # ---- branch fits (resolved windows only)
    ok = [b for b in branch if b["dZmax"] and b["res_frac"] > 0.99]
    log("\n  T      J*/Z0     maxdZ/dt   Z@max/Z0   BKM    resolved")
    for b in branch:
        log(f"{b['T']:5.2f}  {b['J'] / Z0:8.4f}  {b['dZmax'] if b['dZmax'] else float('nan'):9.3f}  "
            f"{(b['Z_at'] / Z0) if b['Z_at'] else float('nan'):8.3f}  {b['bkm']:6.3f}   {b['res_frac'] * 100:3.0f}%")
    alpha = rate = None
    if len(ok) >= 3:
        lZ, ldZ = np.log([b["Z_at"] for b in ok]), np.log([b["dZmax"] for b in ok])
        alpha = np.polyfit(lZ, ldZ, 1)[0]
        Tv, lJ = np.array([b["T"] for b in ok]), np.log([b["J"] for b in ok])
        rate, curv = np.polyfit(Tv, lJ, 1)[0], (np.polyfit(Tv, lJ, 2)[0] if len(ok) >= 4 else np.nan)
        log(f"\nbranch fits over {len(ok)} resolved windows:  dZ/dt ~ Z^alpha with alpha = {alpha:.3f} "
            f"(>1 self-amplifying)\n  log J* vs T: rate {rate:.3f}, quadratic coefficient {curv:.3f} "
            f"(>0 super-exponential)")
    else:
        log(f"\nonly {len(ok)} fully resolved windows; branch fits need >= 3 (raise N or shorten T)")

    if main_proc:
        np.savez("continuation.npz",
                 branch=np.array([(b["T"], b["J"], b["dZmax"] or np.nan, b["Z_at"] or np.nan, b["bkm"],
                                   b["res_frac"]) for b in branch]),
                 params=np.array([N, K0, Z0, ell, kmax]), objective=objective, odd=odd,
                 **{f"traj_T{T:.2f}": trajs[T] for T in Ts})
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
            Tv = [b["T"] for b in branch]
            ax[0].semilogy(Tv, [b["J"] / Z0 for b in branch], "o-")
            ax[0].set_xlabel("T"); ax[0].set_ylabel("J*/Z0"); ax[0].set_title("optimal growth vs window")
            for T in Ts:
                tr = trajs[T]
                res = tr[:, 3] >= two_dx
                ax[1].plot(tr[:, 0], tr[:, 1] / Z0, alpha=0.8, label=f"T={T}")
                ax[1].plot(tr[~res, 0], tr[~res, 1] / Z0, "rx", ms=3)
            ax[1].set_xlabel("t"); ax[1].set_ylabel("Z(t)/Z0"); ax[1].legend(fontsize=7); ax[1].set_title("optimal trajectories (x = under-resolved)")
            for T in Ts:
                tr = trajs[T]
                res = tr[:, 3] >= two_dx
                dZ = np.gradient(tr[:, 1], tr[:, 0])
                ax[2].loglog(tr[res, 1] / Z0, np.maximum(dZ[res], 1e-12), ".", ms=3, alpha=0.6)
            if alpha is not None:
                zz = np.array([min(b["Z_at"] for b in ok), max(b["Z_at"] for b in ok)])
                cc = ok[-1]["dZmax"] / ok[-1]["Z_at"] ** alpha
                ax[2].loglog(zz / Z0, cc * zz ** alpha, "k--", label=f"alpha={alpha:.2f}")
                ax[2].legend()
            ax[2].set_xlabel("Z/Z0"); ax[2].set_ylabel("dZ/dt"); ax[2].set_title("growth-rate scaling")
            fig.tight_layout(); fig.savefig("continuation.png", dpi=130)
            log("wrote continuation.png")
        except ImportError:
            pass


if __name__ == "__main__":
    main()

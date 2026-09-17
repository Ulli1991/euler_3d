"""Adjoint search for extreme growth in 3D incompressible Euler (Ayala-Protas / Kang-Yun-Protas programme).

    maximise  J(u0) = Z(T)            (enstrophy at the end of the window)      [OPT_OBJ=enstrophy]
              or     ||omega(T)||_2p   (smooth surrogate of max|omega|)         [OPT_OBJ=vortmax]
    subject to  div u0 = 0,  K(u0) = K0,  Z(u0) = Z0,  (optionally u0 odd),  2/3-dealiased.

Why both energy K and enstrophy Z: under Euler's scaling u -> lambda^a u(lambda x, lambda^{a+1} t),
fixing Z alone (a = 1/2) leaves the length scale free and makes time run as
lambda^{3/2}, so a fixed window rewards ever smaller structures and the
discrete optimum sits at the grid scale (verified: it does). Fixing K as well
pins the scale, ell^2 = K0/Z0, and makes the finite-window problem well posed.

Gradient: reverse-mode JAX through the sharded solver (test_grad.py), wrt the
initial physical field. Objective = one jitted scan with three-level
rematerialisation (per step, per chunk of n_inner steps, outer scan), so the
backward pass holds about (n_outer + n_inner) states plus one step's work.

Optimiser: projected gradient ascent on the constraint manifold. The gradient
is H1-preconditioned (divide by 1 + ell^2 k^2, Protas' Sobolev gradient),
projected onto the tangent space of both constraints, and the retraction
solves for (a, b) in  u_hat -> a (1 + b k^2) u_hat  so that K = K0, Z = Z0
(b fixes the ratio Z/K monotonically, a the scale).

Usage:  python optimize_growth.py [N] [T] [iters] [P]
        env: OPT_OBJ=enstrophy|vortmax  OPT_ODD=0|1  OPT_SEED=file.npy  OPT_CFL=0.3  OPT_INNER=10
             OPT_TAIL=3e-4 (reject candidates whose trajectory puts this enstrophy fraction above 0.75 kcut; 0 = off)
             OPT_ELL=0.577 (length scale sqrt(K0/Z0); default: the seed's)  OPT_KMAX=N/6 (support of u0)
Outputs: opt_u0.npy (optimal initial field, physical, global), opt_history.npz, opt_trajectory.png
"""
import os
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as PS

from euler3d import (setup, spmd, fft, ifft, project, curl_hat, rhs, rhs_with_max, step_ck, enforce_odd, psum,
                     state_spec, phys_spec, grid_points, make_diagnostics, make_advance, analyticity_strip,
                     init_distributed, local_slices, REAL)


# ---------------------------------------------------------------- invariants of a spectral state

def energy_hat(u_hat, g):
    return 0.5 * psum(jnp.sum(jnp.sum(jnp.abs(u_hat) ** 2, axis=0) * g.hermitian_weight()), g) / g.npts ** 2 * g.volume


def enstrophy_hat(u_hat, g):
    w2 = jnp.sum(jnp.abs(curl_hat(u_hat, g)) ** 2, axis=0) * g.hermitian_weight()
    return 0.5 * psum(jnp.sum(w2), g) / g.npts ** 2 * g.volume


def constrain(u_hat, g, K0, Z0, nbisect=50, newton=4):
    """Retraction onto {K = K0, Z = Z0}:  u_hat -> a exp(-b (k^2 - kc^2)) u_hat.

    The energy-weighted mean of k^2, r(b) = sum k^2 e w / sum e w with w = exp(-2b(k^2 - kc^2)),
    is monotone decreasing in b and spans (kmin^2, kmax^2) as b runs over the reals, so every
    target Z0/K0 inside the field's spectral support is reachable exactly (unlike a clamped
    polynomial family). b is bracketed by bisection (stop_gradient) and polished by a few
    Newton steps with the analytic derivative, which carries the implicit dependence on u.
    """
    k2 = g.k2()
    e = jnp.sum(jnp.abs(u_hat) ** 2, axis=0) * g.hermitian_weight()
    target = Z0 / K0
    kmax2 = 3 * (2 * np.pi / g.L * max(g.shape) / 3.0) ** 2
    B = 300.0 / kmax2                                       # |2 b (k^2 - kc^2)| <= 600: no overflow
    x = k2 - target

    def moments(b):
        w = jnp.exp(-2 * b * x) * e
        S0, S1 = psum(jnp.sum(w), g), psum(jnp.sum(x * w), g)      # S1/S0 = r(b) - target
        dS0, dS1 = psum(jnp.sum(-2 * x * w), g), psum(jnp.sum(-2 * x ** 2 * w), g)
        return S0, S1, dS0, dS1

    e_sg = lax.stop_gradient(e)
    lo, hi = jnp.asarray(-B, REAL), jnp.asarray(B, REAL)
    for _ in range(nbisect):
        mid = 0.5 * (lo + hi)
        w = jnp.exp(-2 * mid * x) * e_sg
        f = psum(jnp.sum(x * w), g)                          # > 0: ratio too high -> need larger b
        lo = jnp.where(f > 0, mid, lo)
        hi = jnp.where(f > 0, hi, mid)
    b = lax.stop_gradient(0.5 * (lo + hi))
    for _ in range(newton):
        S0, S1, dS0, dS1 = moments(b)
        F, dF = S1 / S0, (dS1 * S0 - S1 * dS0) / S0 ** 2
        ok = jnp.abs(dF) > 1e-14 * (1 + jnp.abs(F))
        b = jnp.where(ok, b - F / jnp.where(ok, dF, 1.0), b)
        b = jnp.clip(b, -B, B)
    u_hat = jnp.exp(-b * x) * u_hat
    return u_hat * jnp.sqrt(K0 / energy_hat(u_hat, g))


def make_objective(g, mesh, nsteps, dt, K0, Z0, objective="enstrophy", odd=False, n_inner=10, p=8,
                   kmax=None):
    """J(u0_physical) with the constraints applied inside. nsteps must be a multiple of n_inner.

    kmax limits the spectral support of the initial field (|k| <= kmax); default N/6, i.e. half
    the dealiasing cutoff, so the search space is smooth by construction.
    Returns (J, Jtail, prep, pp); J's aux is the max CFL number, Jtail the max high-k enstrophy tail.
    """
    assert nsteps % n_inner == 0
    n_outer = nsteps // n_inner
    kmax = (2 * np.pi / g.L) * max(g.shape) / 6.0 if kmax is None else kmax

    def prepare(u0, gl):
        u_hat = project(fft(u0, gl) * gl.dealias() * (gl.k2() <= kmax ** 2), gl)
        if odd:
            u_hat = enforce_odd(u_hat)
        return constrain(u_hat, gl, K0, Z0)

    def fn(u0):
        gl = g.local()
        u_hat = prepare(u0, gl)

        @jax.checkpoint
        def step(carry, _):
            u, cfl = carry
            f0, umax, _ = rhs_with_max(u, gl)
            u = step_ck(u, dt, gl, f0)
            if odd:
                u = enforce_odd(u)
            return (u, jnp.maximum(cfl, lax.stop_gradient(umax) * dt / gl.dx)), None

        @jax.checkpoint
        def chunk(carry, _):
            carry, _ = lax.scan(step, carry, None, length=n_inner)
            return carry, None

        cfl0 = psum(jnp.asarray(0.0, REAL), gl)            # typed replicated for shard_map's checker
        (u_hat, cfl), _ = lax.scan(chunk, (u_hat, cfl0), None, length=n_outer)
        if objective == "enstrophy":
            return enstrophy_hat(u_hat, gl), cfl
        w = ifft(curl_hat(u_hat, gl), gl)
        return psum(jnp.sum(jnp.sum(w ** 2, axis=0) ** p), gl) ** (1.0 / (2 * p)), cfl

    def tail_fn(u0):
        """Max high-k enstrophy fraction (above 0.75 kcut) along the trajectory: the resolution
        proxy the optimiser guards on, calibrated to the analyticity-strip criterion. Forward-only
        and NEVER differentiated -- kept out of fn so the objective AD path stays byte-identical
        to the tested (value, cfl) contract (a collective in the differentiated shard_map body
        breaks the transpose)."""
        gl = g.local()
        u_hat = prepare(u0, gl)
        hik = gl.k2() > (0.75 * gl.kcut) ** 2

        def frac(u):
            w2 = jnp.sum(jnp.abs(curl_hat(u, gl)) ** 2, axis=0) * gl.hermitian_weight()
            return psum(jnp.sum(jnp.where(hik, w2, 0.0)), gl) / psum(jnp.sum(w2), gl)

        def step(u, _):
            f0, _, _ = rhs_with_max(u, gl)
            u = step_ck(u, dt, gl, f0)
            return (enforce_odd(u) if odd else u), None

        def chunk(carry, _):
            u, tail = carry
            u, _ = lax.scan(step, u, None, length=n_inner)
            return (u, jnp.maximum(tail, frac(u))), None

        (u_hat, tail), _ = lax.scan(chunk, (u_hat, frac(u_hat)), None, length=n_outer)
        return tail

    ell2 = K0 / Z0

    def precondition_and_project(u0, grad):
        """H1-preconditioned gradient, projected onto the tangent space of {K, Z}, returned as a physical field."""
        gl = g.local()
        u_hat = prepare(u0, gl)
        g_hat = fft(grad, gl) * gl.dealias() * (gl.k2() <= kmax ** 2) / (1 + ell2 * gl.k2())
        g_hat = project(g_hat, gl)
        cK = u_hat                                   # gradient of K wrt u (spectral)
        cZ = gl.k2() * u_hat                         # gradient of Z wrt u
        ip = lambda a, b: psum(jnp.sum(jnp.real(jnp.conj(a) * b) * gl.hermitian_weight()), gl)
        # analytic 2x2 solve (jnp.linalg.solve would pull in hipsolver, missing on some ROCm jaxlibs)
        a11, a12, a22 = ip(cK, cK), ip(cK, cZ), ip(cZ, cZ)
        b1, b2 = ip(cK, g_hat), ip(cZ, g_hat)
        det = a11 * a22 - a12 * a12
        lam1, lam2 = (a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det
        g_hat = g_hat - lam1 * cK - lam2 * cZ
        return ifft(g_hat, gl), ifft(u_hat, gl)

    J = spmd(fn, g, mesh, in_specs=(phys_spec(g),), out_specs=(PS(), PS()))
    Jtail = spmd(tail_fn, g, mesh, in_specs=(phys_spec(g),), out_specs=PS())
    prep = spmd(lambda u0: prepare(u0, g.local()), g, mesh, in_specs=(phys_spec(g),), out_specs=state_spec(g))
    pp = spmd(precondition_and_project, g, mesh, in_specs=(phys_spec(g), phys_spec(g)),
              out_specs=(phys_spec(g), phys_spec(g)))
    return J, Jtail, prep, pp


# ---------------------------------------------------------------- optimiser (ascent on the constraint manifold)

class AdaptiveObjective:
    """Picks, per candidate, the smallest compiled step count whose dt meets `cfl` on the candidate's
    own constrained initial field (max |u| grows along a trajectory, so `cfl` should sit well below
    the trajectory guard). Each variant is compiled once; dt is a constant inside each, so the
    gradient is exact. Also exposes prep (constrained spectral state) and the chosen (nsteps, dt).
    """

    def __init__(self, g, mesh, T, K0, Z0, objective, odd, n_inner, kmax, umax_fn, cfl=0.25,
                 base_steps=None, levels=6):
        self.g, self.mesh, self.T, self.cfl, self.umax_fn = g, mesh, T, cfl, umax_fn
        self.args = (K0, Z0, objective, odd, n_inner, 8, kmax)
        base = base_steps or n_inner
        self.variants = [base * 2 ** i for i in range(levels)]          # step counts available
        self.cache = {}
        self.last = None

    def _get(self, nsteps):
        if nsteps not in self.cache:
            K0, Z0, objective, odd, n_inner, p, kmax = self.args
            J, Jtail, prep, pp = make_objective(self.g, self.mesh, nsteps, self.T / nsteps, K0, Z0, objective, odd,
                                                n_inner, p, kmax)
            self.cache[nsteps] = (jax.jit(jax.value_and_grad(J, has_aux=True)), J, prep, pp, jax.jit(Jtail))
        return self.cache[nsteps]

    def choose(self, u):
        prep = self._get(self.variants[0])[2]
        umax = float(self.umax_fn(prep(u)))
        need = umax * self.T / (self.cfl * self.g.dx)                      # steps for cfl on the initial field
        for n in self.variants:
            if n >= need:
                return n
        raise RuntimeError(f"candidate needs {need:.0f} steps, more than the largest variant {self.variants[-1]}")

    def value_and_grad(self, u):
        n = self.choose(u)
        self.last = (n, self.T / n)
        (j, cfl), gr = self._get(n)[0](u)
        return (j, cfl), gr

    def value(self, u):
        n = self.choose(u)
        return self._get(n)[1](u)

    def tail(self, u):
        """Max high-k enstrophy fraction along the trajectory (forward-only resolution proxy)."""
        return float(self._get(self.choose(u))[4](u))

    def prep(self, u):
        return self._get(self.variants[0])[2](u)

    def pp(self, u, gr):
        return self._get(self.variants[0])[3](u, gr)


def save_field(path, u):
    """np.save a (possibly multi-process sharded) field. jax.device_get on an
    array spanning non-addressable devices raises; gather it across processes
    first, and let only rank 0 write (all ranks writing the same file races)."""
    if jax.process_count() > 1:
        from jax.experimental import multihost_utils
        host = np.asarray(multihost_utils.process_allgather(u, tiled=True))
    else:
        host = np.asarray(jax.device_get(u))
    if jax.process_index() == 0:
        np.save(path, host)


def optimize(J, pp, u0, iters, step0=0.1, grow=1.3, shrink=0.5, tol=1e-6, cfl_max=0.8, tail_max=None,
             log=print, checkpoint="opt_u0_current.npy"):
    """Projected gradient ascent with adaptive step and backtracking.

    J: an AdaptiveObjective (value_and_grad picks the step count per candidate). u is kept as the
    constrained physical field. Steps are relative: u + step * |u| * d with |d| = 1.
    """
    grad = J.value_and_grad
    tail_of = J.tail if tail_max is not None else (lambda _u: 0.0)   # forward-only guard, off when unused
    nrm = lambda a: float(jnp.sqrt(jnp.sum(a ** 2)))
    (j, cfl), gr = grad(u0)
    d, u = pp(u0, gr)
    j, cfl, tail = float(j), float(cfl), float(tail_of(u0))
    assert cfl < cfl_max, f"seed trajectory violates the CFL guard ({cfl:.2f} >= {cfl_max}); lower OPT_CFL"
    assert tail_max is None or tail < tail_max, \
        f"seed trajectory violates the resolution guard (tail {tail:.1e} >= {tail_max:.1e}); raise N or shorten T"
    step = step0
    hist = [dict(it=0, J=j, gnorm=nrm(d), step=step, cfl=cfl, tail=tail, nsteps=J.last[0])]
    log(f"it {0:4d}  J={j:.8e}  |grad_t|={hist[0]['gnorm']:.3e}  cfl={cfl:.2f}  tail={tail:.1e}  nsteps={J.last[0]}")
    for it in range(1, iters + 1):
        gn = nrm(d)
        if gn < tol * abs(j):
            log(f"converged: tangential gradient {gn:.2e} < tol"); break
        dn = d / gn
        un = nrm(u)
        while True:
            u_try = u + step * un * dn
            (j_try, cfl_try), gr_try = grad(u_try)
            j_try, cfl_try = float(j_try), float(cfl_try)
            tail_try = float(tail_of(u_try)) if (j_try > j and cfl_try < cfl_max) else 0.0
            if j_try > j and cfl_try < cfl_max and (tail_max is None or tail_try < tail_max):
                d, u = pp(u_try, gr_try)                       # reject unstable or under-resolved outright
                j, cfl, tail = j_try, cfl_try, tail_try
                step *= grow
                break
            step *= shrink
            if step < 1e-10:
                log("step underflow"); return u, hist
        hist.append(dict(it=it, J=j, gnorm=gn, step=step, cfl=cfl, tail=tail, nsteps=J.last[0]))
        log(f"it {it:4d}  J={j:.8e}  |grad_t|={gn:.3e}  step={step:.2e}  cfl={cfl:.2f}  tail={tail:.1e}  nsteps={J.last[0]}")
        if checkpoint:            # resumable: OPT_SEED=opt_u0_current.npy. ALL ranks must call:
            save_field(checkpoint, u)   # the gather is a collective; rank 0 alone here deadlocked 8 ranks
    return u, hist


# ---------------------------------------------------------------- driver

def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    T = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    P = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    objective = os.environ.get("OPT_OBJ", "enstrophy")
    odd = os.environ.get("OPT_ODD", "0") == "1"
    cfl = float(os.environ.get("OPT_CFL", "0.25"))
    tail_max = float(os.environ.get("OPT_TAIL", "0")) or None   # resolution guard; 0 disables
    n_inner = int(os.environ.get("OPT_INNER", "10"))
    init_distributed()
    g, mesh = setup(N, P=P)
    main_proc = jax.process_index() == 0
    log = (lambda *a, **k: print(*a, **k, flush=True)) if main_proc else (lambda *a, **k: None)
    diag = make_diagnostics(g, mesh)

    # seed: Taylor-Green or a saved field
    X, Y, Z = grid_points(g, mesh)
    if os.environ.get("OPT_SEED"):
        u0 = np.load(os.environ["OPT_SEED"])
        xs, ys = local_slices(g, mesh)
        u0 = u0[:, xs, ys]
    else:
        u0 = np.stack([np.sin(X) * np.cos(Y) * np.cos(Z), -np.cos(X) * np.sin(Y) * np.cos(Z), np.zeros_like(X)])
        # small smooth perturbation: a single-shell seed is a degenerate point of the (K, Z) retraction
        rng = np.random.default_rng(int(os.environ.get("OPT_RNG", "0")))
        for kx_, ky_, kz_ in rng.integers(1, 4, size=(6, 3)):
            ph = rng.uniform(0, 2 * np.pi, 3)
            u0 = u0 + 0.05 * np.stack([np.sin(kx_ * X + ph[0]) * np.cos(ky_ * Y) * np.cos(kz_ * Z),
                                       np.cos(kx_ * X) * np.sin(ky_ * Y + ph[1]) * np.cos(kz_ * Z),
                                       np.cos(kx_ * X) * np.cos(ky_ * Y) * np.sin(kz_ * Z + ph[2])])
    u0 = jnp.asarray(u0, REAL) if g.P == 1 else jax.device_put(np.asarray(u0), NamedSharding(mesh, phys_spec(g)))

    # constraints: rms vorticity 1 (Z0 = vol/2) and length scale ell = sqrt(K0/Z0) (default: the seed's)
    Z0 = 0.5 * g.volume
    d0 = diag(spmd(lambda u: project(fft(u, g.local()) * g.local().dealias(), g.local()), g, mesh,
                   in_specs=(phys_spec(g),), out_specs=state_spec(g))(u0))
    ell = float(os.environ.get("OPT_ELL", np.sqrt(float(d0["energy"]) / float(d0["enstrophy"]))))
    K0 = Z0 * ell ** 2

    kmax = float(os.environ.get("OPT_KMAX", (2 * np.pi / g.L) * N / 6.0))
    umax_fn = lambda u_hat: diag(u_hat)["umax"]
    J = AdaptiveObjective(g, mesh, T, K0, Z0, objective, odd, n_inner, kmax, umax_fn, cfl=cfl)
    d0 = diag(J.prep(u0))
    log(f"N={N} mesh={g.mesh_shape} T={T} objective={objective} odd={odd} step-count variants {J.variants} "
        f"(cfl {cfl} on each candidate's initial field, trajectory guard 0.8)")
    log(f"constraints: Z0={Z0:.3f} (rms vorticity 1)  K0={K0:.3f}  ell={ell:.4f}  kmax={kmax:.1f}  "
        f"seed check K={float(d0['energy']):.4f} Z={float(d0['enstrophy']):.4f}")
    t0 = time.time()
    j_seed = float(J.value(u0)[0])
    log(f"seed: J={j_seed:.6e}  (J/Z0 = {j_seed / Z0:.4f})  nsteps={J.last[0] if J.last else J.choose(u0)}  "
        f"forward {time.time() - t0:.1f}s")

    t0 = time.time()
    u_opt, hist = optimize(J, J.pp, u0, iters, tail_max=tail_max, log=log)
    log(f"optimisation: {len(hist) - 1} accepted steps in {time.time() - t0:.0f}s, J {j_seed:.6e} -> {hist[-1]['J']:.6e}")
    nsteps = J.choose(u_opt)
    dt = T / nsteps
    prep = J.prep

    # trajectory of the optimum with the standard driver diagnostics (resolution check!)
    u_hat = prep(u_opt)
    d = diag(u_hat)
    log(f"optimum: K={float(d['energy']):.4f} Z={float(d['enstrophy']):.4f} |w|max={float(d['wmax']):.3f} "
        f"delta/2dx={analyticity_strip(d['spectrum'], g)[0] / (2 * g.dx):.2f}")
    adv = make_advance(g, n_inner, mesh=mesh, dt_fixed=dt, odd=odd)
    t, bkm, wp, dp = 0.0, 0.0, 0.0, 0.0
    traj = [(0.0, float(d["enstrophy"]), float(d["wmax"]), float(d["umax"]), analyticity_strip(d["spectrum"], g)[0])]
    for _ in range(nsteps // n_inner):
        u_hat, t, _, bkm, wp, dp = adv(u_hat, t, 1e9, bkm, wp, dp)
        d = diag(u_hat)
        traj.append((float(t), float(d["enstrophy"]), float(d["wmax"]), float(d["umax"]), analyticity_strip(d["spectrum"], g)[0]))
    traj = np.array(traj)
    log("\n   t        Z(t)/Z0    |w|max    |u|max   delta/2dx   cfl")
    for row in traj[:: max(1, len(traj) // 10)]:
        log(f"{row[0]:6.3f}  {row[1] / Z0:10.4f}  {row[2]:8.3f}  {row[3]:8.3f}  {row[4] / (2 * g.dx):8.2f}   {row[3] * dt / g.dx:.2f}")
    log(f"final: Z(T)/Z0 = {traj[-1, 1] / Z0:.4f}, BKM integral = {bkm:.4f}, "
        f"resolution {'ok' if traj[-1, 4] >= 2 * g.dx else 'LOST'} (delta/2dx = {traj[-1, 4] / (2 * g.dx):.2f})")

    save_field("opt_u0.npy", u_opt)              # all ranks: collective gather, rank 0 writes
    if main_proc:
        np.savez("opt_history.npz", hist=np.array([(h["it"], h["J"], h["gnorm"], h["step"]) for h in hist]),
                 traj=traj, params=np.array([N, T, nsteps, dt, K0, Z0, ell]), objective=objective, odd=odd)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 3, figsize=(14, 4))
            ax[0].plot([h["it"] for h in hist], [h["J"] / Z0 for h in hist], "o-"); ax[0].set_xlabel("iteration"); ax[0].set_ylabel("J / Z0")
            ax[0].set_title(f"{objective}, T={T}, N={N}, ell={ell:.3f}")
            ax[1].plot(traj[:, 0], traj[:, 1] / Z0, label="Z(t)/Z0"); ax[1].plot(traj[:, 0], traj[:, 2] / traj[0, 2], label="|w|max/|w|max(0)")
            ax[1].set_xlabel("t"); ax[1].legend(); ax[1].set_title("optimal trajectory")
            ax[2].plot(traj[:, 0], traj[:, 4] / (2 * g.dx)); ax[2].axhline(1, color="k", ls="--"); ax[2].set_xlabel("t")
            ax[2].set_ylabel("analyticity strip / 2dx"); ax[2].set_title("resolution along the optimum")
            fig.tight_layout(); fig.savefig("opt_trajectory.png", dpi=130)
        except ImportError:
            pass


if __name__ == "__main__":
    main()

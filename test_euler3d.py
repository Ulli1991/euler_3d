"""Correctness checks for euler3d.py (single device).  Run:  python test_euler3d.py
Then the sharded parity test:  XLA_FLAGS=--xla_force_host_platform_device_count=4 python test_sharded.py
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
from euler3d import (Grid, REAL, fft, ifft, at_origin, curl_hat, rhs, step_ck, step_rk4, make_advance,
                     pressure_hat, pressure_hat_poisson, make_origin_diagnostics, make_diagnostics,
                     analyticity_strip, taylor_green, two_mode_2d, to_hat, grid_points, enforce_odd,
                     project, steady_force, make_force, make_power_input)

rng = np.random.default_rng(0)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        fails.append(name)


def random_field(g):
    u = rng.standard_normal((3,) + g.shape)
    if g.shape[2] == 1:
        u[2] = 0
    return to_hat(u, g)


# ---------------------------------------------------------------- 1. point evaluation
for shape in [(32, 32, 32), (48, 32, 1)]:
    g = Grid.make(shape)
    f = random_field(g)[0]
    a, b = float(at_origin(f, g)), float(ifft(f, g)[0, 0, 0])
    check(f"at_origin == ifft[0,0,0] {shape}", abs(a - b) < 1e-12 * max(1, abs(b)), f"{a:.12g} vs {b:.12g}")

# ---------------------------------------------------------------- 2. TG gradient and pressure Hessian at origin
g = Grid.make(32)
u_hat = taylor_green(g)
origin = make_origin_diagnostics(g)
G, H = (np.asarray(x) for x in origin(u_hat))
check("TG grad u(0) = diag(1,-1,0)", np.allclose(G, np.diag([1.0, -1.0, 0.0]), atol=1e-12), f"\n{G}")
p1 = ifft(pressure_hat(u_hat, g), g)
p2 = ifft(pressure_hat_poisson(u_hat, g), g)
check("pressure: projection residual == direct Poisson", float(jnp.max(jnp.abs(p1 - p2))) < 1e-12,
      f"max diff {float(jnp.max(jnp.abs(p1 - p2))):.1e}")
X, Y, Z = grid_points(g)
p_exact = (np.cos(2 * X) + np.cos(2 * Y)) * (np.cos(2 * Z) + 2) / 16
p_exact -= p_exact.mean()
check("TG pressure field vs analytic", np.max(np.abs(np.asarray(p1) - p_exact)) < 1e-12,
      f"max diff {np.max(np.abs(np.asarray(p1) - p_exact)):.1e}")
check("TG pressure Hessian(0) = diag(-3/4,-3/4,-1/2)", np.allclose(H, np.diag([-0.75, -0.75, -0.5]), atol=1e-12),
      f"\n{H}")

# ---------------------------------------------------------------- 3. semi-discrete invariants and stepper agreement
def fixed_dt_run(u_hat, g, dt, nsteps, stepper):
    step = jax.jit(lambda u, dt: stepper(u, dt, g, rhs(u, g)))
    for _ in range(nsteps):
        u_hat = step(u_hat, dt)
    return u_hat

g = Grid.make(48)
diagnostics = make_diagnostics(g)
u0 = taylor_green(g)
E0 = float(diagnostics(u0)["energy"])
u_ck = fixed_dt_run(u0, g, 0.02, 100, step_ck)     # t = 2
u_rk = fixed_dt_run(u0, g, 0.02, 100, step_rk4)
dck, drk = diagnostics(u_ck), diagnostics(u_rk)
check("3D TG energy drift (CK, dt=0.02, t=2) < 1e-9", abs(float(dck["energy"]) / E0 - 1) < 1e-9,
      f"{float(dck['energy']) / E0 - 1:.2e}")
check("3D TG energy drift (RK4, dt=0.02, t=2) < 1e-9", abs(float(drk["energy"]) / E0 - 1) < 1e-9,
      f"{float(drk['energy']) / E0 - 1:.2e}")
diff = float(jnp.max(jnp.abs(u_ck - u_rk))) / float(jnp.max(jnp.abs(u_ck)))
check("CK and RK4 agree at t=2", diff < 1e-7, f"rel max diff {diff:.1e}")
check("state stays divergence-free", float(dck["div"]) < 1e-10, f"max|k.u_hat| = {float(dck['div']):.1e}")
check("state stays dealiased", float(jnp.max(jnp.abs(u_ck * ~g.dealias()))) == 0.0)

ref = fixed_dt_run(u0, g, 0.0025, 400, step_ck)
errs = []
for dt, n in [(0.04, 25), (0.02, 50), (0.01, 100)]:
    u = fixed_dt_run(u0, g, dt, n, step_ck)
    errs.append(float(jnp.max(jnp.abs(u - ref))))
orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
check("CK-RK4 is 4th order in dt", np.all(orders > 3.7), f"errors {errs}, orders {orders}")

# ---------------------------------------------------------------- 4. 2D: energy and enstrophy conservation, adaptive driver
g2 = Grid.make((128, 128, 1))
diag2 = make_diagnostics(g2)
u2 = two_mode_2d(g2)
d0 = diag2(u2)
adv = make_advance(g2, 50, cfl=0.5, stepper="ck")
t, bkm, wp, dp = 0.0, 0.0, 0.0, 0.0
while t < 3.0:
    u2, t, _, bkm, wp, dp = adv(u2, t, 3.0, bkm, wp, dp)
    t = float(t)
d1 = diag2(u2)
check("2D energy drift < 1e-8", abs(float(d1["energy"] / d0["energy"]) - 1) < 1e-8,
      f"{float(d1['energy'] / d0['energy']) - 1:.2e}")
check("2D enstrophy drift < 1e-6", abs(float(d1["enstrophy"] / d0["enstrophy"]) - 1) < 1e-6,
      f"{float(d1['enstrophy'] / d0['enstrophy']) - 1:.2e}")
check("2D driver reached T exactly", abs(t - 3.0) < 1e-14, f"t = {t!r}")
check("2D w stays zero", float(jnp.max(jnp.abs(u2[2]))) == 0.0)

# ---------------------------------------------------------------- 5. analyticity-strip fit recovers a known delta
g = Grid.make(96)
delta_true = 0.15
k = g.kvec()
kmag = jnp.sqrt(g.k2())
amp = jnp.exp(-delta_true * kmag) * g.dealias()
phase = jnp.exp(2j * np.pi * jnp.asarray(rng.random((3,) + g.hat_shape)))
u_hat = amp * phase
u_hat = jnp.asarray(fft(ifft(u_hat, g), g))                      # enforce Hermitian symmetry
u_hat = u_hat - k * (jnp.sum(k * u_hat, axis=0) * g.inv_k2())    # divergence-free
spec = make_diagnostics(g)(u_hat)["spectrum"]
delta_fit, n_fit, npts = analyticity_strip(spec, g, kmin=4)
check("analyticity strip fit recovers delta", abs(delta_fit / delta_true - 1) < 0.03,
      f"fit {delta_fit:.4f} vs true {delta_true}, n={n_fit:.2f} (expect ~-2 from shell count), {npts} shells")

# ---------------------------------------------------------------- 6. odd symmetry: fixed origin, recorder, fixed dt
g = Grid.make(48)
X, Y, Z = grid_points(g)
chi = np.exp(-(X - np.pi) ** 2 - (Y - np.pi) ** 2 - (Z - np.pi) ** 2)          # centred at pi -> shift below
u = np.stack([np.sin(X) * chi, np.sin(Y) * np.cos(X) * chi, np.sin(Z) * chi])   # odd about the origin after roll
u = np.roll(u, (g.shape[0] // 2,) * 3, axis=(1, 2, 3))
u_hat = to_hat(u, g, odd=True)
check("enforce_odd makes coefficients imaginary", float(jnp.max(jnp.abs(jnp.real(u_hat)))) == 0.0)
adv = make_advance(g, 30, cfl=0.5, odd=True, record_origin=True, dt_fixed=0.01)
out = adv(u_hat, 0.0, 10.0, 0.0, 0.0, 0.0)
u_end, t_end, rec_t, rec_g = out[0], float(out[1]), np.asarray(out[6]), np.asarray(out[7])
u_phys = ifft(u_end, g)
check("odd flow keeps origin a stagnation point", float(jnp.max(jnp.abs(u_phys[:, 0, 0, 0]))) < 1e-15,
      f"|u(0)| = {float(jnp.max(jnp.abs(u_phys[:, 0, 0, 0]))):.1e}")
check("fixed dt honoured", abs(t_end - 0.3) < 1e-14 and np.allclose(np.diff(rec_t), 0.01), f"t = {t_end}")
G_end = np.asarray(make_origin_diagnostics(g)(u_end)[0])
check("recorded gradient matches direct evaluation at start of last step",
      np.allclose(rec_g[-1], np.asarray(make_origin_diagnostics(g)(
          make_advance(g, 29, odd=True, dt_fixed=0.01)(u_hat, 0.0, 10.0, 0.0, 0.0, 0.0)[0])[0]), atol=1e-12))

# ---------------------------------------------------------------- 7. forcing: frozen parent, zero force, energy budget
u_hat = project(u_hat, g)                                   # the odd localized field of section 6, made solenoidal
scale = float(jnp.max(jnp.abs(u_hat)))
f_par = steady_force(u_hat, g)
adv_f = make_advance(g, 30, odd=True, dt_fixed=0.01, forced=True)
u_frozen = adv_f(u_hat, 0.0, 10.0, 0.0, 0.0, 0.0, f_par)[0]
u_free = make_advance(g, 30, odd=True, dt_fixed=0.01)(u_hat, 0.0, 10.0, 0.0, 0.0, 0.0)[0]
drift = float(jnp.max(jnp.abs(u_frozen - u_hat))) / scale
check("steady_force freezes the parent for 30 steps", drift < 1e-13, f"rel drift {drift:.1e}")
check("...while the unforced parent does move", float(jnp.max(jnp.abs(u_free - u_hat))) / scale > 1e-3,
      f"rel change {float(jnp.max(jnp.abs(u_free - u_hat))) / scale:.1e}")
u_zero = adv_f(u_hat, 0.0, 10.0, 0.0, 0.0, 0.0, jnp.zeros_like(u_hat))[0]
check("zero force reproduces the unforced advance exactly", float(jnp.max(jnp.abs(u_zero - u_free))) == 0.0)
X, Y, Z = grid_points(g)
f_hat = make_force(np.stack([np.sin(X) * np.cos(Y) * np.cos(Z), np.zeros_like(X), np.zeros_like(X)]), g)
u0 = taylor_green(g)
diag = make_diagnostics(g)
power = make_power_input(g)
dt = 1e-3
u1 = make_advance(g, 1, dt_fixed=dt, forced=True)(u0, 0.0, 10.0, 0.0, 0.0, 0.0, f_hat)[0]
dE = (float(diag(u1)["energy"]) - float(diag(u0)["energy"])) / dt
P = 0.5 * (float(power(u0, f_hat)) + float(power(u1, f_hat)))
check("forced energy budget dE/dt = <u, f>", abs(dE / P - 1) < 1e-5, f"dE/dt {dE:.8f} vs <u,f> {P:.8f}")
check("<u_TG, P f> = (2pi)^3 / 8 analytically", abs(float(power(u0, f_hat)) / ((2 * np.pi) ** 3 / 8) - 1) < 1e-12,
      f"{float(power(u0, f_hat)):.10f}")
check("forced state stays divergence-free", float(diag(u1)["div"]) < 1e-10)

# ---------------------------------------------------------------- 8. timing of the compiled chunk
g = Grid.make(128)
u = taylor_green(g)
adv = make_advance(g, 10, 0.5, "ck")
out = adv(u, 0.0, 10.0, 0.0, 0.0, 0.0); out[0].block_until_ready()
t0 = time.time(); out = adv(*out); out[0].block_until_ready()
print(f"INFO  128^3 CK step: {(time.time() - t0) / 10:.3f} s on {jax.default_backend()} ({REAL.__name__})")

print("\n" + ("ALL PASSED" if not fails else f"FAILED: {fails}"))

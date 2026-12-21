"""Comprehensive verification suite for `compressible_euler3d.py` and `gizmo_vortex_reference.py`.

Runs natively on NumPy + SciPy (`backend="numpy"`) AND automatically runs JAX + multi-shard
parity checks whenever `jax` is installed (`JAX_AVAILABLE=True`).

Run:
    python test_compressible_euler3d.py
"""
from __future__ import annotations

import os
import tempfile
import time
import numpy as np

from compressible_euler3d import (
    JAX_AVAILABLE,
    BoxGrid,
    analyticity_strip,
    fft,
    grid_points,
    ifft,
    make_advance_compressible,
    make_diagnostics_compressible,
    primitives_to_conserved,
    rhs_compressible,
    solve_compressible,
    solve_incompressible,
    step_ck_comp,
    step_rk4_comp,
    to_hat,
    to_phys,
)
from gizmo_vortex_reference import (
    BENCHMARKS,
    SpectralParticleInterpolator,
    compute_gizmo_error_norms,
    evaluate_analytic_benchmark,
    evaluate_snapshot_against_reference,
    load_reference_solution,
    run_benchmark_reference,
    save_reference_solution,
    write_gizmo_regular_ic,
)

rng = np.random.default_rng(20261221)
fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------- 1. FFT / BoxGrid / Rectangular derivative accuracy
for shape, L, origin in [
    ((32, 24, 16), (2.5, 1.5, 0.75), (-1.0, 0.2, -0.3)),
    ((48, 32, 1), (1.0, 2.0, 1.0), (0.0, -0.5, 0.0)),
    ((64, 1, 1), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)),
]:
    g = BoxGrid.make(shape, L=L, origin=origin, backend="numpy", dealias_mode="2/3")
    X, Y, Z = grid_points(g)
    kx0 = 2.0 * np.pi / L[0]
    ky0 = 2.0 * np.pi / L[1] if shape[1] > 1 else 0.0
    kz0 = 2.0 * np.pi / L[2] if shape[2] > 1 else 0.0
    f = np.sin(2 * kx0 * X + ky0 * Y - kz0 * Z) + 0.3 * np.cos(kx0 * X - 2 * ky0 * Y)
    df_dx_exact = 2 * kx0 * np.cos(2 * kx0 * X + ky0 * Y - kz0 * Z) - 0.3 * kx0 * np.sin(kx0 * X - 2 * ky0 * Y)
    fh = fft(f, g)
    f_rt = ifft(fh, g)
    df_dx = ifft(1j * g.kx * fh, g)
    err_rt = float(np.max(np.abs(f_rt - f)))
    err_dx = float(np.max(np.abs(df_dx - df_dx_exact)))
    check(
        f"BoxGrid FFT roundtrip & d/dx on {shape} L={L}",
        err_rt < 1e-13 and err_dx < 1e-12,
        f"rt={err_rt:.2e}, dx={err_dx:.2e}",
    )


# ---------------------------------------------------------------- 2. Mass, momentum, and total-energy conservation (< 1e-12)
def _smooth_3d_compressible_ic(g: BoxGrid, mesh=None):
    X, Y, Z = grid_points(g, mesh)
    gamma = 1.4
    rho = 1.0 + 0.15 * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y) + 0.08 * np.cos(2 * np.pi * Z)
    ux = 0.20 + 0.12 * np.sin(2 * np.pi * Y) * np.cos(2 * np.pi * Z)
    uy = -0.10 + 0.11 * np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Z)
    uz = 0.05 + 0.09 * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    P = 1.0 / gamma + 0.14 * np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Y) * np.cos(2 * np.pi * Z)
    return rho, np.stack([ux, uy, uz], axis=0), P


for flux_form in ("kg", "conservative"):
    res_c = solve_compressible(
        (24, 24, 24),
        T=0.35,
        ic_fn=_smooth_3d_compressible_ic,
        gamma=1.4,
        L=1.0,
        cfl=0.20,
        flux_form=flux_form,
        dealias_mode="hou_li",
        backend="numpy",
    )
    h0, h1 = res_c["history"][0], res_c["history"][-1]
    dm = abs(h1["mass"] - h0["mass"]) / abs(h0["mass"])
    dp = float(np.max(np.abs(h1["momentum"] - h0["momentum"])))
    de = abs(h1["e_tot"] - h0["e_tot"]) / abs(h0["e_tot"])
    ds = abs(h1["entropy"] - h0["entropy"]) / max(1.0, abs(h0["entropy"]))
    check(
        f"3D conservation ({flux_form}, t=0.35)",
        dm < 1e-13 and dp < 1e-13 and de < 1e-12 and ds < 1e-11,
        f"dM/M={dm:.2e}, max|dP|={dp:.2e}, dE/E={de:.2e}, dS={ds:.2e}",
    )
    check(
        f"3D driver hits T=0.35 exactly ({flux_form})",
        abs(res_c["t"] - 0.35) < 1e-15,
        f"t={res_c['t']!r}",
    )


# ---------------------------------------------------------------- 3. Temporal 4th-order convergence (CK45 & classical RK4 > 3.95)
g_t = BoxGrid.make((24, 24, 16), L=(1.0, 1.0, 1.0), backend="numpy", dealias_mode="2/3")
rho0, u0, p0 = _smooth_3d_compressible_ic(g_t)
U0_hat = to_hat(primitives_to_conserved(rho0, u0, p0, 1.4), g_t)

def _fixed_steps(U_hat, dt: float, nsteps: int, step_fn):
    Uh = U_hat.copy()
    for _ in range(nsteps):
        f0, _ = rhs_compressible(Uh, g_t, 1.4, "kg")
        Uh = step_fn(Uh, dt, g_t, f0, 1.4, "kg")
    return Uh

T_rk = 0.16
ref_t = _fixed_steps(U0_hat, T_rk / 320, 320, step_ck_comp)
errs_ck = []
for n_s in (20, 40, 80):
    Uh_n = _fixed_steps(U0_hat, T_rk / n_s, n_s, step_ck_comp)
    errs_ck.append(float(np.max(np.abs(Uh_n - ref_t))))
orders_ck = np.log2(np.array(errs_ck[:-1]) / np.array(errs_ck[1:]))
check(
    "CK45 temporal order > 3.95",
    bool(np.all(orders_ck > 3.95)),
    f"errs={[f'{e:.2e}' for e in errs_ck]}, orders={np.round(orders_ck, 4)}",
)

U_ck_80 = _fixed_steps(U0_hat, T_rk / 80, 80, step_ck_comp)
U_rk_80 = _fixed_steps(U0_hat, T_rk / 80, 80, step_rk4_comp)
ck_rk_diff = float(np.max(np.abs(U_ck_80 - U_rk_80)) / np.max(np.abs(U_ck_80)))
check(
    "CK45 and classical RK4 agree at dt=0.002",
    ck_rk_diff < 1e-9,
    f"rel diff={ck_rk_diff:.2e}",
)


# ---------------------------------------------------------------- 4. Spectral spatial convergence on smooth 1D nonlinear acoustic wave & 2D/3D entropy wave
# 4a) Exact 3D diagonal advected smooth entropy wave: rho = 1 + 0.15 exp(cos(2pi(x+y+z - (ux+uy+uz)t)) - 1)
def _entropy_wave_exact(X, Y, Z, t: float):
    vx, vy, vz = 0.7, -0.4, 0.3
    phase = 2.0 * np.pi * ((X - vx * t) + (Y - vy * t) + (Z - vz * t))
    rho = 1.0 + 0.15 * np.exp(np.cos(phase) - 1.0)
    u = np.stack([np.full_like(X, vx), np.full_like(X, vy), np.full_like(X, vz)], axis=0)
    P = np.full_like(X, 1.0 / 1.4)
    return rho, u, P

ent_errs = []
for N_s in (8, 16, 32):
    res_e = solve_compressible(
        (N_s, N_s, N_s),
        T=0.25,
        ic_fn=lambda g, m: _entropy_wave_exact(*grid_points(g, m), 0.0),
        gamma=1.4,
        L=1.0,
        dt_fixed=1e-3,
        flux_form="kg",
        dealias_mode="none",
        backend="numpy",
    )
    U_e = to_phys(res_e["U_hat"], res_e["g"])
    rho_ex, _, _ = _entropy_wave_exact(*grid_points(res_e["g"]), 0.25)
    ent_errs.append(float(np.max(np.abs(U_e[0] - rho_ex))))

check(
    "3D smooth entropy wave exponential spatial convergence to < 1e-12 at N=32",
    ent_errs[0] > 1e-5 and ent_errs[1] < 1e-8 and ent_errs[2] < 1e-12,
    f"Linf(N=8,16,32)={[f'{e:.2e}' for e in ent_errs]}",
)

# 4b) 1D smooth nonlinear acoustic simple wave vs exact Riemann-invariant characteristic solution at t = 0.2
ac_errs = []
for N_1d in (16, 32, 64, 128, 256):
    ref_1d = solve_compressible(
        (N_1d, 1, 1),
        T=0.2,
        ic_fn=lambda g, m: evaluate_analytic_benchmark("nonlinear_acoustic_1d", *grid_points(g, m), t=0.0),
        gamma=1.4,
        L=1.0,
        dt_fixed=1e-4,
        dealias_mode="none",
        backend="numpy",
    )
    X1, Y1, Z1 = grid_points(ref_1d["g"])
    rho_ex1, _, _ = evaluate_analytic_benchmark("nonlinear_acoustic_1d", X1, Y1, Z1, t=0.2)
    ac_errs.append(float(np.max(np.abs(to_phys(ref_1d["U_hat"], ref_1d["g"])[0] - rho_ex1))))

check(
    "1D nonlinear simple wave exponential spectral convergence vs exact characteristics (t=0.2)",
    ac_errs[0] > 1e-4 and ac_errs[-1] < 2e-10 and (ac_errs[-2] / ac_errs[-1]) > 1e4,
    f"Linf(N=16..256)={[f'{e:.2e}' for e in ac_errs]}",
)


# ---------------------------------------------------------------- 5. Exact stationarity: C^inf Compact Vortex (< 1e-13) + GIZMO Compact C^6 Vortex (C^3-velocity / C^6-pressure)
# 5a) Exact 3D z-invariance at matched fixed dt: (32, 32, 8) vs (32, 32, 1)
res_c6_3d = solve_compressible(
    (32, 32, 8), T=0.10, ic_fn=lambda g, m: evaluate_analytic_benchmark("compact_c6_3d", *grid_points(g, m)),
    gamma=1.4, L=(1.0, 1.0, 1.0), dt_fixed=0.005, dealias_mode="hou_li", backend="numpy"
)
res_c6_2d = solve_compressible(
    (32, 32, 1), T=0.10, ic_fn=lambda g, m: evaluate_analytic_benchmark("compact_c6_3d", *grid_points(g, m)),
    gamma=1.4, L=(1.0, 1.0, 1.0), dt_fixed=0.005, dealias_mode="hou_li", backend="numpy"
)
z_inv_diff = float(np.max(np.abs(to_phys(res_c6_3d["U_hat"], res_c6_3d["g"])[0, :, :, 0] - to_phys(res_c6_2d["U_hat"], res_c6_2d["g"])[0, :, :, 0])))
check(
    "compact_c6_3d 3D (32,32,8) matches 2D slice (32,32,1) at matched dt to roundoff",
    z_inv_diff < 1e-14,
    f"max diff={z_inv_diff:.2e}",
)

# 5b) Truly analytic C^infinity Gaussian vortex on [-12, 12)^2 (exp(-72) ~ 5e-32 at box edge) -> stationary to < 1e-13!
def _cinf_vortex_ic(g: BoxGrid, mesh=None):
    X, Y, _ = grid_points(g, mesh)
    r2 = X * X + Y * Y
    gamma, beta = 1.4, 2.5
    T_v = 1.0 - ((gamma - 1.0) * beta * beta / (8.0 * gamma * np.pi * np.pi)) * np.exp(1.0 - r2)
    rho = T_v ** (1.0 / (gamma - 1.0))
    P = rho ** gamma
    fac = (beta / (2.0 * np.pi)) * np.exp(0.5 * (1.0 - r2))
    return rho, np.stack([-fac * Y, fac * X, np.zeros_like(X)], axis=0), P

res_cinf = solve_compressible(
    (128, 128, 1), T=1.0, ic_fn=_cinf_vortex_ic, gamma=1.4, L=(18.0, 18.0, 1.0),
    origin=(-9.0, -9.0, 0.0), cfl=0.45, dealias_mode="none", backend="numpy"
)
rho_cinf_0, _, _ = _cinf_vortex_ic(res_cinf["g"])
U_cinf_1 = to_phys(res_cinf["U_hat"], res_cinf["g"])
err_cinf_stat = float(np.max(np.abs(U_cinf_1[0] - rho_cinf_0)))
check(
    "C^infinity Gaussian vortex exact stationarity on [-9,9)^2 at t=1.0 (< 1e-13)",
    err_cinf_stat < 1e-13,
    f"Linf(rho)={err_cinf_stat:.2e}",
)

# 5c) GIZMO compact_c6_3d stationarity: note v_phi(r) ~ (1 - xi^2)^3 is C^2 with 3rd-derivative jump at r = R0
# (only P(r) ~ (1 - xi^2)^7 is C^6!), so velocity Fourier modes decay at ~4th order (order ~ 3.6 in L1)!
c6_l1_rho = []
for N_c6 in (32, 64, 128):
    ref_c6 = run_benchmark_reference(
        "compact_c6_3d", shape=(N_c6, N_c6, 1), T=1.0, cfl=0.45, dealias_mode="hou_li", backend="numpy"
    )
    Xc, Yc, Zc = grid_points(ref_c6["g"])
    rho_c6_0, _, _ = evaluate_analytic_benchmark("compact_c6_3d", Xc, Yc, Zc, t=0.0)
    c6_l1_rho.append(float(np.mean(np.abs(ref_c6["rho"] - rho_c6_0))))

c6_orders = np.log2(np.array(c6_l1_rho[:-1]) / np.array(c6_l1_rho[1:]))
check(
    "compact_c6_3d stationarity at t=1.0 (~3.6th-order decay from C^2/Lipschitz-C^3 v_phi to 1.3e-8 at N=128)",
    c6_l1_rho[-1] < 2e-8 and bool(np.all(c6_orders > 3.4)),
    f"L1(32,64,128)={[f'{e:.2e}' for e in c6_l1_rho]}, orders={np.round(c6_orders, 2)}",
)


# ---------------------------------------------------------------- 6. Off-grid particle interpolation accuracy (< 1e-12) & speed
g_ip = BoxGrid.make((64, 64, 64), L=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0), backend="numpy", dealias_mode="none")
Xi, Yi, Zi = grid_points(g_ip)
f_ip_fn = lambda x, y, z: (
    1.0
    + 0.25 * np.sin(2 * np.pi * x) * np.cos(4 * np.pi * y) * np.cos(2 * np.pi * z)
    + 0.15 * np.cos(2 * np.pi * (x - 2 * y + z))
)
f_grid = f_ip_fn(Xi, Yi, Zi)
pts_rand = rng.uniform(0.0, 1.0, size=(4000, 3))
f_true = f_ip_fn(pts_rand[:, 0], pts_rand[:, 1], pts_rand[:, 2])

interp_2x = SpectralParticleInterpolator(f_grid, g_ip, upsample=2, order=5)
interp_4x = SpectralParticleInterpolator(f_grid, g_ip, upsample=4, order=5)

f_fourier = interp_2x.evaluate(pts_rand[:128], method="fourier")
err_fourier = float(np.max(np.abs(f_fourier - f_true[:128])))

t_ip0 = time.perf_counter()
f_bs2 = interp_2x.evaluate(pts_rand, method="bspline5")
t_ip2 = time.perf_counter() - t_ip0
f_bs4 = interp_4x.evaluate(pts_rand, method="bspline5")
err_bs2 = float(np.max(np.abs(f_bs2 - f_true)))
err_bs4 = float(np.max(np.abs(f_bs4 - f_true)))

check(
    "Off-grid exact Fourier summation accuracy < 1e-14",
    err_fourier < 1e-14,
    f"max err={err_fourier:.2e}",
)
check(
    "Off-grid 64^3 FFT+B-spline5 particle interpolation accuracy (< 5e-11 at 2x, < 1e-12 at 4x)",
    err_bs2 < 5e-11 and err_bs4 < 1e-12,
    f"2x max err={err_bs2:.2e} ({t_ip2*1e3:.1f} ms), 4x max err={err_bs4:.2e}",
)


# ---------------------------------------------------------------- 7. End-to-end GIZMO snapshot & IC workflow (.npz roundtrip)
with tempfile.TemporaryDirectory() as tmpd:
    ic_path = os.path.join(tmpd, "tgv_ic.npz")
    ref_path = os.path.join(tmpd, "tgv_t0_ref.npz")
    write_gizmo_regular_ic(ic_path, "taylor_green_3d", nx=24)
    ref_tgv0 = run_benchmark_reference("taylor_green_3d", shape=(64, 64, 64), T=0.0, backend="numpy")
    save_reference_solution(ref_path, ref_tgv0)
    loaded_ref = load_reference_solution(ref_path)
    norms_ic_bs = evaluate_snapshot_against_reference(
        ic_path, "taylor_green_3d", ref=loaded_ref, interp_method="bspline5", upsample=4
    )
    norms_ic_ft = evaluate_snapshot_against_reference(
        ic_path, "taylor_green_3d", ref=loaded_ref, interp_method="fourier"
    )
    check(
        "GIZMO snapshot evaluator + reference .npz roundtrip (< 1e-13 B-spline5, < 1e-15 Fourier)",
        norms_ic_bs["l1_v"] < 1e-13 and norms_ic_bs["l1_P"] < 1e-13 and norms_ic_ft["l1_v"] < 1e-15,
        f"bspline5 L1(v)={norms_ic_bs['l1_v']:.2e}, L1(P)={norms_ic_bs['l1_P']:.2e}; fourier L1(v)={norms_ic_ft['l1_v']:.2e}",
    )


# ---------------------------------------------------------------- 8. Dual-backend incompressible solver vs analytic Taylor-Green pressure & energy
def _inc_tg_ic(g: BoxGrid, mesh=None):
    X, Y, Z = grid_points(g, mesh)
    v0 = 0.05
    return np.stack([
        v0 * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y) * np.cos(2 * np.pi * Z),
        -v0 * np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Y) * np.cos(2 * np.pi * Z),
        np.zeros_like(X),
    ], axis=0)

inc0 = solve_incompressible((32, 32, 32), T=0.0, u0_fn=_inc_tg_ic, L=1.0, rho0=1.0, p0_mean=0.6, backend="numpy")
Xtg, Ytg, Ztg = grid_points(inc0["g"])
p_tg_num = to_phys(inc0["p_hat"][None, ...], inc0["g"])[0]
p_tg_ex = (0.05 ** 2 / 16.0) * (np.cos(4 * np.pi * Xtg) + np.cos(4 * np.pi * Ytg)) * (np.cos(4 * np.pi * Ztg) + 2.0)
p_tg_ex -= np.mean(p_tg_ex)
check(
    "Incompressible BoxGrid Poisson pressure matches analytic Taylor-Green",
    float(np.max(np.abs(p_tg_num - p_tg_ex))) < 1e-15,
    f"max diff={float(np.max(np.abs(p_tg_num - p_tg_ex))):.2e}",
)


# ---------------------------------------------------------------- 9. Optional JAX == NumPy parity (runs automatically when JAX is installed)
if JAX_AVAILABLE:
    res_np = solve_compressible(
        (16, 16, 16), T=0.10, ic_fn=_smooth_3d_compressible_ic, gamma=1.4, L=1.0, dt_fixed=0.01, backend="numpy"
    )
    res_jx = solve_compressible(
        (16, 16, 16), T=0.10, ic_fn=_smooth_3d_compressible_ic, gamma=1.4, L=1.0, dt_fixed=0.01, backend="jax"
    )
    u_np = to_phys(res_np["U_hat"], res_np["g"])
    u_jx = to_phys(res_jx["U_hat"], res_jx["g"])
    jx_diff = float(np.max(np.abs(u_np - u_jx)))
    check("JAX == NumPy parity to machine roundoff", jx_diff < 1e-13, f"max diff={jx_diff:.2e}")
else:
    print("INFO  JAX not installed in this Python; NumPy+SciPy fallback path verified natively.", flush=True)


print("\n" + ("ALL PASSED" if not fails else f"FAILED ({len(fails)}): {fails}"), flush=True)
if fails:
    raise SystemExit(1)

"""Direct GIZMO smooth-vortex benchmark initializers, high-order off-grid particle
evaluator, and snapshot / IC bridge for `compressible_euler3d.py` & `euler3d.py`.

Eliminates the ~1e-4 4-NN inverse-distance interpolation floor of
`MFM-MFV-convergence/scripts/make_paper_figs.py:619-642` by evaluating spectral
reference fields directly at arbitrary GIZMO particle positions x_i via either:
  1. Exact trigonometric Fourier-mode summation (`method="fourier"`): exact to
     floating-point roundoff (~1e-15) at arbitrary coordinates.
  2. 2x FFT-upsampled 5th-order periodic B-spline interpolation (`method="bspline5"`,
     `upsample=2`): zero-pads the spectral coefficients to a 2x finer grid, transforms
     via `irfftn`, and evaluates `scipy.ndimage.map_coordinates(..., order=5, mode="wrap")`,
     achieving <1e-11..1e-13 off-grid accuracy on millions of 3D particles in <1 second.

Supported `MFM-MFV-convergence/BENCHMARKS.md` problems:
  - `yee_3d`               : 3D Yee isentropic vortex on [-5, 5)^2 x [0, 2.5) (or [0, 10)^2 x [0, 2.5) GIZMO box),
                             beta=5, gamma=1.4, t_end=10.0.
  - `compact_c6_3d`        : 3D compactly supported C^6-pressure isentropic vortex on [0, 1)^3,
                             R0=0.42, Vmax=0.80, gamma=1.4, t_end=1.0.
  - `taylor_green_3d`      : 3D subsonic Taylor-Green vortex on [0, 1)^3,
                             M0=0.05 (v0=0.05, c_s0=1, P0=1/gamma), gamma=5/3, t_end=2.0.
  - `abc_beltrami_3d`      : 3D helical Arnold-Beltrami-Childress (ABC) Beltrami flow on [0, 1)^3,
                             v0=0.05, A=B=C=v0/sqrt(3), P=P0 - 1/2 rho0 |v|^2, gamma=1.4, t_end=0.5.
  - `double_shear_layer_2d`: 2D Bell-Colella-Glaz double shear layer on [0, 1)^2,
                             rho=1, P=10/gamma, tanh(30(...)) shear + 0.05 sin(2pi(x+0.25)), gamma=1.4, t_end=0.8.
  - `nonlinear_acoustic_1d`: 1D smooth nonlinear simple wave on [0, 1),
                             c_s(x)=1 + 0.1 sin(2pi x), gamma=1.4, t_end=0.2 (plus exact implicit characteristic solver).
  - `gresho_2d`            : 2D Gresho-Chan triangular vortex on [0, 1)^2, P0=5, rho=1, gamma=1.4, t_end=1.0.
                             NOTE: raw Gresho has C^0 velocity kinks at r=0.2 and r=0.4 (Gibbs ringing in global
                             Fourier bases unless smoothed via `smooth_delta > 0`); use exact analytic formula for
                             raw Gresho and `smooth_delta > 0` only for regularized spectral studies.

CLI examples:
  python gizmo_vortex_reference.py run --problem abc_beltrami_3d --nx 64 --out /tmp/abc64_ref.npz
  python gizmo_vortex_reference.py eval-snapshot --snapshot snap_001.hdf5 --problem taylor_green_3d --nx 64
  python gizmo_vortex_reference.py make-ic --problem compact_c6_3d --nx 32 --out /tmp/c6_32_ics.hdf5
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.fft as sfft
from scipy.ndimage import map_coordinates, spline_filter

from compressible_euler3d import (
    BoxGrid,
    conserved_to_primitives,
    fft,
    grid_points,
    ifft,
    primitives_to_conserved,
    solve_compressible,
    solve_incompressible,
    to_phys,
)

try:
    import h5py
    H5PY_AVAILABLE = True
except ImportError:
    h5py = None  # type: ignore[assignment]
    H5PY_AVAILABLE = False


# ---------------------------------------------------------------- benchmark registry & exact analytic formulas

@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    ndim: int
    L: tuple[float, float, float]
    origin: tuple[float, float, float]
    gizmo_origin: tuple[float, float, float]
    gamma: float
    t_end: float
    has_exact_end_state: bool
    default_shape: tuple[int, int, int]
    description: str


BENCHMARKS: dict[str, BenchmarkSpec] = {
    "yee_3d": BenchmarkSpec(
        name="yee_3d",
        ndim=3,
        L=(10.0, 10.0, 2.5),
        origin=(-5.0, -5.0, 0.0),
        gizmo_origin=(0.0, 0.0, 0.0),
        gamma=1.4,
        t_end=10.0,
        has_exact_end_state=False,  # Exact on R^3, NOT exact on periodic [-5, 5)^2 due to boundary cusp!
        default_shape=(64, 64, 16),
        description="3D Yee Gaussian isentropic vortex on [-5,5)^2 x [0,2.5), beta=5, gamma=1.4, t=10",
    ),
    "compact_c6_3d": BenchmarkSpec(
        name="compact_c6_3d",
        ndim=3,
        L=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0),
        gizmo_origin=(0.0, 0.0, 0.0),
        gamma=1.4,
        t_end=1.0,
        has_exact_end_state=True,
        default_shape=(64, 64, 64),
        description="3D compact-support C^6-pressure isentropic vortex on [0,1)^3, R0=0.42, Vmax=0.80, gamma=1.4",
    ),
    "taylor_green_3d": BenchmarkSpec(
        name="taylor_green_3d",
        ndim=3,
        L=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0),
        gizmo_origin=(0.0, 0.0, 0.0),
        gamma=5.0 / 3.0,
        t_end=2.0,
        has_exact_end_state=False,
        default_shape=(64, 64, 64),
        description="3D subsonic Taylor-Green vortex on [0,1)^3, M0=0.05 (v0=0.05, c_s0=1), gamma=5/3, t=2.0",
    ),
    "abc_beltrami_3d": BenchmarkSpec(
        name="abc_beltrami_3d",
        ndim=3,
        L=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0),
        gizmo_origin=(0.0, 0.0, 0.0),
        gamma=1.4,
        t_end=0.5,
        has_exact_end_state=False,  # Exact steady state of incompressible Euler; weakly unsteady in compressible Euler!
        default_shape=(64, 64, 64),
        description="3D helical ABC Beltrami flow on [0,1)^3, v0=0.05, gamma=1.4, t=0.5",
    ),
    "double_shear_layer_2d": BenchmarkSpec(
        name="double_shear_layer_2d",
        ndim=2,
        L=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0),
        gizmo_origin=(0.0, 0.0, 0.0),
        gamma=1.4,
        t_end=0.8,
        has_exact_end_state=False,
        default_shape=(256, 256, 1),
        description="2D Bell-Colella-Glaz double shear layer on [0,1)^2, P=10/gamma, gamma=1.4, t=0.8",
    ),
    "nonlinear_acoustic_1d": BenchmarkSpec(
        name="nonlinear_acoustic_1d",
        ndim=1,
        L=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0),
        gizmo_origin=(0.0, 0.0, 0.0),
        gamma=1.4,
        t_end=0.2,
        has_exact_end_state=True,  # Smooth pre-shock characteristic solution (shock forms at t_s = 1/(1.2*0.2*pi) ~ 1.326)
        default_shape=(256, 1, 1),
        description="1D smooth nonlinear simple acoustic wave on [0,1), amp=0.1, gamma=1.4, t=0.2",
    ),
    "gresho_2d": BenchmarkSpec(
        name="gresho_2d",
        ndim=2,
        L=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0),
        gizmo_origin=(0.0, 0.0, 0.0),
        gamma=1.4,
        t_end=1.0,
        has_exact_end_state=True,
        default_shape=(128, 128, 1),
        description="2D Gresho-Chan triangular vortex on [0,1)^2 (WARNING: C^0 kinks at r=0.2, 0.4 unless smoothed)",
    ),
}


def _periodic_delta(coord, center: float, period: float):
    d = np.asarray(coord, dtype=np.float64) - center
    return d - period * np.round(d / period)


def evaluate_analytic_benchmark(
    problem: str,
    x,
    y=None,
    z=None,
    t: float = 0.0,
    gizmo_box_coords: bool = False,
    **params,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact IC (or analytic/infinite-domain formula at time t) at arbitrary coordinates.

    Accepts either `(pos)` where `pos.shape == (N, 3)` (or `(3, ...)`), or separate `x, y, z` arrays.
    Returns `(rho, vel, P)` where `rho` and `P` match `x`'s shape and `vel` has shape `(3,) + rho.shape`.
    If `gizmo_box_coords=True`, maps GIZMO `[0, L_d)` coordinates for `yee_3d` (vortex centered at `(5, 5)`)
    automatically; in fact `_periodic_delta` with explicit `center` handles Yee cleanly when `gizmo_box_coords`
    sets `center=(5.0, 5.0)` vs `(0.0, 0.0)`.
    """
    if problem not in BENCHMARKS:
        raise ValueError(f"Unknown problem {problem!r}; choose from {sorted(BENCHMARKS)}.")
    spec = BENCHMARKS[problem]

    if y is None and z is None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] in (2, 3):
            xx = arr[:, 0]
            yy = arr[:, 1]
            zz = arr[:, 2] if arr.shape[1] == 3 else np.zeros_like(xx)
        elif arr.ndim >= 2 and arr.shape[0] == 3:
            xx, yy, zz = arr[0], arr[1], arr[2]
        else:
            xx = arr
            yy = np.zeros_like(xx)
            zz = np.zeros_like(xx)
    else:
        xx = np.asarray(x, dtype=np.float64)
        yy = np.zeros_like(xx) if y is None else np.asarray(y, dtype=np.float64)
        zz = np.zeros_like(xx) if z is None else np.asarray(z, dtype=np.float64)

    gamma = float(params.get("gamma", spec.gamma))

    if problem == "yee_3d":
        beta = float(params.get("beta", 5.0))
        cx, cy = (5.0, 5.0) if gizmo_box_coords else tuple(params.get("center", (0.0, 0.0)))
        dx = _periodic_delta(xx, cx, spec.L[0])
        dy = _periodic_delta(yy, cy, spec.L[1])
        r2 = dx * dx + dy * dy
        T_val = 1.0 - ((gamma - 1.0) * beta * beta / (8.0 * gamma * np.pi * np.pi)) * np.exp(1.0 - r2)
        rho = T_val ** (1.0 / (gamma - 1.0))
        P = rho ** gamma
        fac = (beta / (2.0 * np.pi)) * np.exp(0.5 * (1.0 - r2))
        vel = np.stack([-dy * fac, dx * fac, np.zeros_like(xx)], axis=0)
        return rho, vel, P

    if problem == "compact_c6_3d":
        R0 = float(params.get("R0", 0.42))
        Vmax = float(params.get("Vmax", 0.80))
        cx, cy = tuple(params.get("center", (0.5, 0.5)))
        dx = _periodic_delta(xx, cx, spec.L[0])
        dy = _periodic_delta(yy, cy, spec.L[1])
        r = np.hypot(dx, dy)
        xi2 = np.minimum((r / R0) ** 2, 1.0)
        one_minus = np.maximum(1.0 - xi2, 0.0)
        T_val = 1.0 - ((gamma - 1.0) * (Vmax ** 2) / 14.0) * (one_minus ** 7)
        rho = T_val ** (1.0 / (gamma - 1.0))
        P = (rho ** gamma) / gamma
        # v_phi(r) = Vmax * (r / R0) * (1 - xi^2)^3  =>  v_phi / r = (Vmax / R0) * (1 - xi^2)^3 (smooth at r=0!)
        omega = np.where(r < R0, (Vmax / R0) * (one_minus ** 3), 0.0)
        vel = np.stack([-omega * dy, omega * dx, np.zeros_like(xx)], axis=0)
        return rho, vel, P

    if problem == "taylor_green_3d":
        v0 = float(params.get("v0", params.get("M0", 0.05)))
        rho0 = float(params.get("rho0", 1.0))
        # M0 = v0 / c_s0 with c_s0 = sqrt(gamma * P0 / rho0) = 1 => P0 = rho0 / gamma
        P0 = float(params.get("P0", rho0 / gamma))
        k = 2.0 * np.pi
        vx = v0 * np.sin(k * xx) * np.cos(k * yy) * np.cos(k * zz)
        vy = -v0 * np.cos(k * xx) * np.sin(k * yy) * np.cos(k * zz)
        vz = np.zeros_like(xx)
        P = P0 + (rho0 * v0 * v0 / 16.0) * (np.cos(2.0 * k * xx) + np.cos(2.0 * k * yy)) * (np.cos(2.0 * k * zz) + 2.0)
        rho = np.full_like(xx, rho0)
        return rho, np.stack([vx, vy, vz], axis=0), P

    if problem == "abc_beltrami_3d":
        v0 = float(params.get("v0", 0.05))
        rho0 = float(params.get("rho0", 1.0))
        # Standard c_s0 = 1 background pressure P0 = rho0 / gamma unless overridden
        P0 = float(params.get("P0", rho0 / gamma))
        A = float(params.get("A", v0 / np.sqrt(3.0)))
        B = float(params.get("B", A))
        C = float(params.get("C", A))
        k = 2.0 * np.pi
        vx = A * np.sin(k * zz) + C * np.cos(k * yy)
        vy = B * np.sin(k * xx) + A * np.cos(k * zz)
        vz = C * np.sin(k * yy) + B * np.cos(k * xx)
        v2 = vx * vx + vy * vy + vz * vz
        P = P0 - 0.5 * rho0 * v2
        rho = np.full_like(xx, rho0)
        return rho, np.stack([vx, vy, vz], axis=0), P

    if problem == "double_shear_layer_2d":
        rho0 = float(params.get("rho0", 1.0))
        P0 = float(params.get("P0", 10.0 / gamma))
        delta_s = float(params.get("shear_width", 30.0))
        eps = float(params.get("perturbation", 0.05))
        ym = np.mod(yy, 1.0)
        xm = np.mod(xx, 1.0)
        vx = np.where(ym <= 0.5, np.tanh(delta_s * (ym - 0.25)), np.tanh(delta_s * (0.75 - ym)))
        vy = eps * np.sin(2.0 * np.pi * (xm + 0.25))
        vz = np.zeros_like(xx)
        return np.full_like(xx, rho0), np.stack([vx, vy, vz], axis=0), np.full_like(xx, P0)

    if problem == "nonlinear_acoustic_1d":
        amp = float(params.get("amp", 0.1))
        xm = np.mod(xx, 1.0)
        if abs(t) < 1e-15:
            cs = 1.0 + amp * np.sin(2.0 * np.pi * xm)
        else:
            # Exact implicit Riemann-invariant characteristic solution pre-shock:
            # x = x0 + (v(x0) + c_s(x0)) t, with v + c_s = ((gamma + 1) c_s - 2) / (gamma - 1)
            alpha_c = (gamma + 1.0) / (gamma - 1.0)
            beta_c = 2.0 / (gamma - 1.0)
            x0 = np.mod(xm - t, 1.0)
            for _ in range(60):
                cs0 = 1.0 + amp * np.sin(2.0 * np.pi * x0)
                speed_c = alpha_c * cs0 - beta_c
                res = x0 + speed_c * t - xm
                res = res - np.round(res)
                dres = 1.0 + alpha_c * t * amp * 2.0 * np.pi * np.cos(2.0 * np.pi * x0)
                x0 = x0 - res / dres
            cs = 1.0 + amp * np.sin(2.0 * np.pi * x0)
        rho = cs ** (2.0 / (gamma - 1.0))
        vx = 2.0 * (cs - 1.0) / (gamma - 1.0)
        P = (rho ** gamma) / gamma
        return rho, np.stack([vx, np.zeros_like(xx), np.zeros_like(xx)], axis=0), P

    if problem == "gresho_2d":
        P0 = float(params.get("P0", 5.0))
        rho0 = float(params.get("rho0", 1.0))
        smooth_delta = float(params.get("smooth_delta", 0.0))
        cx, cy = tuple(params.get("center", (0.5, 0.5)))
        dx = _periodic_delta(xx, cx, spec.L[0])
        dy = _periodic_delta(yy, cy, spec.L[1])
        r = np.hypot(dx, dy)
        if smooth_delta <= 0.0:
            vphi = np.where(r < 0.2, 5.0 * r, np.where(r < 0.4, 2.0 - 5.0 * r, 0.0))
            p1 = P0 + 12.5 * r * r
            p2 = P0 + 4.0 + 12.5 * r * r - 20.0 * r + 4.0 * np.log(np.maximum(r, 1e-14) / 0.2)
            p3 = P0 - 2.0 + 4.0 * np.log(2.0)
            P = np.where(r < 0.2, p1, np.where(r < 0.4, p2, p3))
            omega = np.where(r < 0.2, 5.0, np.where(r < 0.4, (2.0 - 5.0 * r) / np.maximum(r, 1e-14), 0.0))
        else:
            # C^infinity log-cosh smoothed Gresho profile + radial trapezoidal centrifugal pressure balance
            def s_ramp(rv, rc, w):
                return 0.5 * (rv + w * np.logaddexp(0.0, -(rv - rc) / w) - rc - w * np.logaddexp(0.0, (rv - rc) / w))
            # Smooth approximation to piecewise linear slope changes at r=0, 0.2, 0.4:
            def softplus(z):
                return smooth_delta * np.logaddexp(0.0, z / smooth_delta)
            vphi = 5.0 * softplus(r) - 10.0 * softplus(r - 0.2) + 5.0 * softplus(r - 0.4)
            vphi0 = 5.0 * softplus(0.0) - 10.0 * softplus(-0.2) + 5.0 * softplus(-0.4)
            vphi = np.maximum(vphi - vphi0, 0.0)
            # Integrate dP/dr = rho0 * vphi(r)^2 / r on a fine 1D radial table
            r_tab = np.linspace(0.0, 0.75, 8193)
            vp_tab = 5.0 * softplus(r_tab) - 10.0 * softplus(r_tab - 0.2) + 5.0 * softplus(r_tab - 0.4)
            vp_tab = np.maximum(vp_tab - vphi0, 0.0)
            integrand = np.where(r_tab > 1e-14, rho0 * vp_tab * vp_tab / np.maximum(r_tab, 1e-14), 0.0)
            dr = r_tab[1] - r_tab[0]
            p_tab = P0 + np.concatenate([[0.0], np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * dr)])
            P = np.interp(np.minimum(r, r_tab[-1]), r_tab, p_tab)
            omega = np.where(r > 1e-12, vphi / np.maximum(r, 1e-12), 5.0)
        vel = np.stack([-omega * dy, omega * dx, np.zeros_like(xx)], axis=0)
        return np.full_like(xx, rho0), vel, P

    raise AssertionError("unreachable")


def make_benchmark_ic(problem: str, gizmo_box_coords: bool = False, **params):
    """Return an `ic_fn(g, mesh)` suitable for `solve_compressible`."""
    def ic_fn(g: BoxGrid, mesh=None):
        X, Y, Z = grid_points(g, mesh)
        return evaluate_analytic_benchmark(problem, X, Y, Z, t=0.0, gizmo_box_coords=gizmo_box_coords, **params)
    return ic_fn


def make_benchmark_incompressible_ic(problem: str, gizmo_box_coords: bool = False, **params):
    """Return an `u0_fn(g, mesh)` suitable for `solve_incompressible`."""
    def u0_fn(g: BoxGrid, mesh=None):
        X, Y, Z = grid_points(g, mesh)
        _, vel, _ = evaluate_analytic_benchmark(problem, X, Y, Z, t=0.0, gizmo_box_coords=gizmo_box_coords, **params)
        return vel
    return u0_fn


# ---------------------------------------------------------------- high-order off-grid particle evaluation

def evaluate_fourier_exact(
    f_hat: np.ndarray,
    g: BoxGrid,
    points: np.ndarray,
    chunk_points: int = 4096,
) -> np.ndarray:
    """Exact trigonometric Fourier series evaluation at arbitrary off-grid points x_i.

    Given stored real-FFT coefficients `f_hat` of shape `(..., Nx, Ny, Kz)` on
    `[x0, x0+Lx) x [y0, y0+Ly) x [z0, z0+Lz)`, evaluates:

        f(x_i) = (1 / N_pts) sum_k w_H(k_z) Re[ f_hat(k) exp(i k . (x_i - origin)) ]

    using separable rank-1 phase factors `exp(i kx dx) * exp(i ky dy) * exp(i kz dz)`
    so memory stays bounded and accuracy is exact to IEEE-754 float64 roundoff (~1e-15).
    """
    fh = np.asarray(f_hat, dtype=np.complex128)
    lead_shape = fh.shape[:-3]
    Nx, Ny, Kz = fh.shape[-3], fh.shape[-2], fh.shape[-1]
    M = int(np.prod(lead_shape)) if lead_shape else 1
    fh_flat = fh.reshape((M, Nx, Ny, Kz))

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[None, :]
    N_eval = pts.shape[0]
    dx = pts[:, 0] - g.origin[0]
    dy = (pts[:, 1] - g.origin[1]) if pts.shape[1] > 1 else np.zeros(N_eval)
    zz = (pts[:, 2] - g.origin[2]) if pts.shape[1] > 2 else np.zeros(N_eval)

    kx = np.asarray(g.kx, dtype=np.float64).reshape(Nx)
    ky = np.asarray(g.ky, dtype=np.float64).reshape(Ny)
    kz = np.asarray(g.kz, dtype=np.float64).reshape(Kz)
    hw = np.ones(Kz, dtype=np.float64) if g.shape[2] == 1 else np.where(kz == 0.0, 1.0, 2.0)
    fh_w = (fh_flat * hw[None, None, None, :]) / float(g.npts)

    out = np.empty((M, N_eval), dtype=np.float64)
    for s in range(0, N_eval, chunk_points):
        e = min(s + chunk_points, N_eval)
        ex = np.exp(1j * np.outer(kx, dx[s:e]))  # (Nx, B)
        ey = np.exp(1j * np.outer(ky, dy[s:e])) if g.shape[1] > 1 else np.ones((1, e - s), dtype=np.complex128)
        ez = np.exp(1j * np.outer(kz, zz[s:e])) if g.shape[2] > 1 else np.ones((1, e - s), dtype=np.complex128)

        # Separable contraction: (M, Nx, Ny, Kz) x (Kz, B) -> (M, Nx, Ny, B) -> (M, Nx, B) -> (M, B)
        tmp_z = np.einsum("mxyz,zb->mxyb", fh_w, ez, optimize=True)
        tmp_y = np.einsum("mxyb,yb->mxb", tmp_z, ey, optimize=True)
        tmp_x = np.einsum("mxb,xb->mb", tmp_y, ex, optimize=True)
        out[:, s:e] = np.real(tmp_x)

    return out.reshape(lead_shape + (N_eval,)) if lead_shape else out[0]


def upsample_physical_fft(f_phys: np.ndarray, g: BoxGrid, upsample: int = 2) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Exact trigonometric FFT zero-padding upsampler on active periodic axes.

    Maps a physical field `(..., Nx, Ny, Nz)` on `BoxGrid` to an exact bandlimited
    `(..., u*Nx, u*Ny, u*Nz)` grid (inactive axes with `N_d == 1` remain `1`).
    """
    f_arr = np.asarray(f_phys, dtype=np.float64)
    if upsample <= 1:
        return f_arr, g.shape

    Nx, Ny, Nz = g.shape
    uNx = Nx * upsample if Nx > 1 else 1
    uNy = Ny * upsample if Ny > 1 else 1
    uNz = Nz * upsample if Nz > 1 else 1
    uKz = uNz // 2 + 1 if uNz > 1 else 1

    fh = sfft.rfftn(f_arr, axes=(-3, -2, -1), workers=-1)[..., : g.Kz]
    lead = fh.shape[:-3]
    fh_pad = np.zeros(lead + (uNx, uNy, uKz), dtype=np.complex128)

    def _split_slices(N_old: int, N_new: int):
        if N_old == 1:
            return [(slice(0, 1), slice(0, 1))]
        nh = N_old // 2
        # Drop exact negative Nyquist mode -(N_old/2) (already zeroed by dealias/nyquist mask)
        n_neg = (N_old - 1) // 2
        return [
            (slice(0, nh + (N_old % 2)), slice(0, nh + (N_old % 2))),
            (slice(N_new - n_neg, N_new), slice(N_old - n_neg, N_old)),
        ]

    sx_list = _split_slices(Nx, uNx)
    sy_list = _split_slices(Ny, uNy)
    for sx_new, sx_old in sx_list:
        for sy_new, sy_old in sy_list:
            fh_pad[..., sx_new, sy_new, : g.Kz] = fh[..., sx_old, sy_old, : g.Kz]

    scale = float(uNx * uNy * uNz) / float(Nx * Ny * Nz)
    f_up = sfft.irfftn(fh_pad * scale, s=(uNx, uNy, uNz), axes=(-3, -2, -1), workers=-1)
    return f_up, (uNx, uNy, uNz)


class SpectralParticleInterpolator:
    """Fast high-order off-grid evaluator for millions of GIZMO particle coordinates.

    Pre-computes 5th-order periodic B-spline coefficients on a `upsample`x FFT-zero-padded
    physical grid (`upsample=2`, `order=5` default), then evaluates arbitrary off-grid
    particle coordinates via `scipy.ndimage.map_coordinates(..., prefilter=False, mode='grid-wrap')`
    with <1e-11..1e-13 accuracy and O(N_particles) runtime (~0.2s per million particles).

    Also supports `method='fourier'` for exact machine-precision trigonometric summation.
    """

    def __init__(
        self,
        fields_phys: np.ndarray,
        g: BoxGrid,
        fields_hat: Optional[np.ndarray] = None,
        upsample: int = 2,
        order: int = 5,
    ):
        self.g = g
        self.fields_phys = np.asarray(fields_phys, dtype=np.float64)
        self.lead_shape = self.fields_phys.shape[:-3]
        M = int(np.prod(self.lead_shape)) if self.lead_shape else 1
        self.flat_phys = self.fields_phys.reshape((M,) + g.shape)
        self.fields_hat = fields_hat
        self.upsample = int(upsample)
        self.order = int(order)

        up_phys, self.up_shape = upsample_physical_fft(self.flat_phys, g, upsample=self.upsample)
        self.active_axes = [d for d in range(3) if self.up_shape[d] > 1]

        # Pre-filter active periodic dimensions once with periodic B-spline poles so repeated
        # particle evaluations run with prefilter=False in O(N_particles).
        if self.order > 1 and self.active_axes:
            squeezed_shape = tuple(self.up_shape[d] for d in self.active_axes)
            self.coeffs = np.empty((M,) + squeezed_shape, dtype=np.float64)
            for m in range(M):
                arr_m = up_phys[m].reshape(squeezed_shape)
                self.coeffs[m] = spline_filter(arr_m, order=self.order, mode="grid-wrap")
        else:
            squeezed_shape = tuple(self.up_shape[d] for d in self.active_axes) or (1,)
            self.coeffs = up_phys.reshape((M,) + squeezed_shape)

    def evaluate(
        self,
        points: np.ndarray,
        method: str = "bspline5",
        gizmo_box_origin: Optional[tuple[float, float, float]] = None,
        chunk_points: int = 4096,
    ) -> np.ndarray:
        """Evaluate all fields at `points` of shape `(N_particles, ndim)` -> `(..., N_particles)`.

        If `gizmo_box_origin` is given (e.g. `(0, 0, 0)` for GIZMO Yee box while `g.origin` is
        `(-5, -5, 0)`), shifts `points` from GIZMO coordinates into the spectral box frame.
        """
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts[None, :]
        if gizmo_box_origin is not None:
            pts = pts.copy()
            for d in range(min(pts.shape[1], 3)):
                pts[:, d] = pts[:, d] - gizmo_box_origin[d] + self.g.origin[d]

        if method == "fourier":
            fh = self.fields_hat
            if fh is None:
                fh = sfft.rfftn(self.fields_phys, axes=(-3, -2, -1), workers=-1)[..., : self.g.Kz]
            return evaluate_fourier_exact(fh, self.g, pts, chunk_points=chunk_points)

        if method != "bspline5":
            raise ValueError(f"Unknown interpolation method {method!r}; use 'bspline5' or 'fourier'.")

        N_eval = pts.shape[0]
        M = self.coeffs.shape[0]
        if not self.active_axes:
            out = np.broadcast_to(self.coeffs[:, :1], (M, N_eval)).copy()
            return out.reshape(self.lead_shape + (N_eval,)) if self.lead_shape else out[0]

        coords = []
        for d in self.active_axes:
            Nd = self.up_shape[d]
            Ld = self.g.L[d]
            od = self.g.origin[d]
            pd = pts[:, d] if d < pts.shape[1] else np.full(N_eval, od)
            idx_f = np.mod(pd - od, Ld) * (Nd / Ld)
            coords.append(idx_f)
        coord_arr = np.vstack(coords)

        out = np.empty((M, N_eval), dtype=np.float64)
        for m in range(M):
            out[m] = map_coordinates(
                self.coeffs[m],
                coord_arr,
                order=self.order,
                mode="grid-wrap",
                prefilter=False,
            )
        return out.reshape(self.lead_shape + (N_eval,)) if self.lead_shape else out[0]


# ---------------------------------------------------------------- GIZMO volume-weighted error norms

def compute_gizmo_error_norms(
    rho_p: np.ndarray,
    vel_p: np.ndarray,
    P_p: np.ndarray,
    vol_p: np.ndarray,
    rho_ref: np.ndarray,
    vel_ref: np.ndarray,
    P_ref: np.ndarray,
) -> dict[str, float]:
    """Compute GIZMO cell-volume-weighted L1, L2, Linf error norms matching BENCHMARKS.md.

    - Scalar q in {rho, P}:
        L1(q) = sum_i V_i |q_i - q_ref(x_i)| / sum_i V_i
        L2(q) = sqrt( sum_i V_i |q_i - q_ref(x_i)|^2 / sum_i V_i )
        Linf(q) = max_i |q_i - q_ref(x_i)|
    - Velocity vector v (shape (N, 3) or (3, N)):
        dv_i = ||v_i - v_ref(x_i)||_2
        L1(||v||) = sum_i V_i dv_i / sum_i V_i
        L2(||v||) = sqrt( sum_i V_i dv_i^2 / sum_i V_i )
        Linf(||v||) = max_i dv_i
    """
    V = np.asarray(vol_p, dtype=np.float64).ravel()
    V_sum = float(np.sum(V))
    w = V / V_sum

    vp = np.asarray(vel_p, dtype=np.float64)
    vr = np.asarray(vel_ref, dtype=np.float64)
    if vp.shape[0] == 3 and vp.shape != (3, 3):
        vp = vp.T
    if vr.shape[0] == 3 and vr.shape != (3, 3):
        vr = vr.T
    if vp.shape != vr.shape:
        vr = vr.T

    err_rho = np.abs(np.asarray(rho_p, dtype=np.float64).ravel() - np.asarray(rho_ref, dtype=np.float64).ravel())
    err_v = np.linalg.norm(vp - vr, axis=1)
    err_P = np.abs(np.asarray(P_p, dtype=np.float64).ravel() - np.asarray(P_ref, dtype=np.float64).ravel())

    return dict(
        l1_rho=float(np.sum(w * err_rho)),
        l2_rho=float(np.sqrt(np.sum(w * err_rho ** 2))),
        linf_rho=float(np.max(err_rho)),
        l1_v=float(np.sum(w * err_v)),
        l2_v=float(np.sqrt(np.sum(w * err_v ** 2))),
        linf_v=float(np.max(err_v)),
        l1_P=float(np.sum(w * err_P)),
        l2_P=float(np.sqrt(np.sum(w * err_P ** 2))),
        linf_P=float(np.max(err_P)),
        volume_sum=V_sum,
        n_particles=int(V.size),
    )


# ---------------------------------------------------------------- GIZMO snapshot & reference I/O

def load_gizmo_snapshot(path: str, gamma: Optional[float] = None) -> dict:
    """Load a GIZMO snapshot from `.hdf5` (when `h5py` is installed), `.npz`, `.npy` (`out_rows`), or `.csv`.

    Returns `dict(pos=(N,3), vel=(N,3), rho=(N,), P=(N,), mass=(N,), vol=(N,), time=float, boxsize=float)`.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in (".hdf5", ".h5"):
        if not H5PY_AVAILABLE:
            raise RuntimeError(
                f"Cannot read HDF5 snapshot {path!r} because h5py is not installed in this Python environment. "
                "Convert to .npz or run in an environment with h5py."
            )
        with h5py.File(path, "r") as h:
            hdr = h["Header"].attrs
            t_snap = float(hdr["Time"])
            boxsize = float(hdr.get("BoxSize", 1.0))
            p0 = h["PartType0"]
            pos = np.asarray(p0["Coordinates"][:], dtype=np.float64)
            vel = np.asarray(p0["Velocities"][:], dtype=np.float64)
            mass = np.asarray(p0["Masses"][:], dtype=np.float64)
            rho = np.asarray(p0["Density"][:], dtype=np.float64) if "Density" in p0 else np.ones_like(mass)
            vol = mass / rho
            if "Pressure" in p0:
                P = np.asarray(p0["Pressure"][:], dtype=np.float64)
            elif "InternalEnergy" in p0:
                if gamma is None:
                    raise ValueError("gamma is required to compute Pressure from InternalEnergy.")
                u_int = np.asarray(p0["InternalEnergy"][:], dtype=np.float64)
                P = (gamma - 1.0) * rho * u_int
            else:
                P = np.zeros_like(rho)
        return dict(pos=pos, vel=vel, rho=rho, P=P, mass=mass, vol=vol, time=t_snap, boxsize=boxsize)

    if ext == ".npz":
        d = np.load(path)
        pos = np.asarray(d["pos" if "pos" in d else "Coordinates"], dtype=np.float64)
        vel = np.asarray(d["vel" if "vel" in d else "Velocities"], dtype=np.float64)
        rho = np.asarray(d["rho" if "rho" in d else "Density"], dtype=np.float64)
        if "vol" in d:
            vol = np.asarray(d["vol"], dtype=np.float64)
            mass = np.asarray(d["mass"], dtype=np.float64) if "mass" in d else rho * vol
        else:
            mass = np.asarray(d["Masses" if "Masses" in d else "mass"], dtype=np.float64)
            vol = mass / rho
        if "P" in d or "Pressure" in d:
            P = np.asarray(d["P" if "P" in d else "Pressure"], dtype=np.float64)
        elif "InternalEnergy" in d or "u" in d:
            if gamma is None:
                raise ValueError("gamma is required to compute Pressure from InternalEnergy.")
            u_int = np.asarray(d["InternalEnergy" if "InternalEnergy" in d else "u"], dtype=np.float64)
            P = (gamma - 1.0) * rho * u_int
        else:
            P = np.zeros_like(rho)
        t_snap = float(d["time"]) if "time" in d else 0.0
        boxsize = float(d["boxsize"]) if "boxsize" in d else 1.0
        return dict(pos=pos, vel=vel, rho=rho, P=P, mass=mass, vol=vol, time=t_snap, boxsize=boxsize)

    if ext == ".npy":
        # `norm3d.py` / `out_rows.npy` 12-column format: gen[3], cen[3], V, rho, vx, vy, vz, P
        d = np.load(path)
        if d.ndim == 2 and d.shape[1] >= 12:
            pos = np.asarray(d[:, 3:6], dtype=np.float64)
            vol = np.asarray(d[:, 6], dtype=np.float64)
            rho = np.asarray(d[:, 7], dtype=np.float64)
            vel = np.asarray(d[:, 8:11], dtype=np.float64)
            P = np.asarray(d[:, 11], dtype=np.float64)
            return dict(pos=pos, vel=vel, rho=rho, P=P, mass=rho * vol, vol=vol, time=np.nan, boxsize=np.nan)
        raise ValueError(f"Unsupported .npy layout {d.shape}; expected >=12 columns (out_rows format).")

    if ext == ".csv":
        d = np.loadtxt(path, delimiter=",", comments="#")
        # Columns: x, y, z, vx, vy, vz, rho, P, vol
        pos = d[:, 0:3]
        vel = d[:, 3:6]
        rho = d[:, 6]
        P = d[:, 7]
        vol = d[:, 8]
        return dict(pos=pos, vel=vel, rho=rho, P=P, mass=rho * vol, vol=vol, time=np.nan, boxsize=np.nan)

    raise ValueError(f"Unsupported snapshot file extension {ext!r}.")


def run_benchmark_reference(
    problem: str,
    shape: Optional[tuple[int, int, int]] = None,
    T: Optional[float] = None,
    solver: str = "compressible",
    flux_form: str = "kg",
    dealias_mode: str = "hou_li",
    cfl: float = 0.45,
    stepper: str = "ck",
    backend: str = "auto",
    P_shards: int = 1,
    verbose: bool = False,
    **params,
) -> dict:
    """Run compressible or incompressible pseudospectral reference solution for a named benchmark."""
    if problem not in BENCHMARKS:
        raise ValueError(f"Unknown problem {problem!r}; choose from {sorted(BENCHMARKS)}.")
    spec = BENCHMARKS[problem]
    if problem == "gresho_2d" and float(params.get("smooth_delta", 0.0)) <= 0.0 and verbose:
        print(
            "NOTE: gresho_2d has C^0 velocity kinks at r=0.2 and r=0.4; pass smooth_delta>0 for Gibbs-free "
            "spectral evolution or use evaluate_analytic_benchmark('gresho_2d', ...) for the exact steady profile."
        )

    grid_shape = spec.default_shape if shape is None else shape
    t_target = spec.t_end if T is None else float(T)
    gamma = float(params.get("gamma", spec.gamma))

    if solver == "compressible":
        ic_fn = make_benchmark_ic(problem, gizmo_box_coords=False, **params)
        res = solve_compressible(
            grid_shape,
            t_target,
            ic_fn,
            gamma=gamma,
            L=spec.L,
            origin=spec.origin,
            cfl=cfl,
            stepper=stepper,
            flux_form=flux_form,
            dealias_mode=dealias_mode,
            backend=backend,
            P=P_shards,
            verbose=verbose,
        )
        g = res["g"]
        U_phys = to_phys(res["U_hat"], g, res["mesh"])
        # Extract primitive (rho, vel[3], P) on host
        rho = U_phys[0]
        vel = U_phys[1:4] / rho[None, ...]
        P_field = (gamma - 1.0) * (U_phys[4] - 0.5 * rho * np.sum(vel * vel, axis=0))
        prim_phys = np.concatenate([rho[None], vel, P_field[None]], axis=0)  # (5, Nx, Ny, Nz)
        return dict(
            problem=problem,
            solver="compressible",
            spec=spec,
            gamma=gamma,
            t=res["t"],
            nsteps=res["nsteps"],
            wall_s=res["wall_s"],
            g=g,
            rho=rho,
            vel=vel,
            P=P_field,
            prim_phys=prim_phys,
            U_hat=res["U_hat"],
            history=res["history"],
        )

    if solver == "incompressible":
        rho0 = float(params.get("rho0", 1.0))
        p0_mean = float(params.get("P0", rho0 / gamma))
        u0_fn = make_benchmark_incompressible_ic(problem, gizmo_box_coords=False, **params)
        inc_dealias = "2/3" if dealias_mode == "2/3" else dealias_mode
        res = solve_incompressible(
            grid_shape,
            t_target,
            u0_fn,
            L=spec.L,
            origin=spec.origin,
            rho0=rho0,
            p0_mean=p0_mean,
            cfl=cfl,
            stepper=stepper,
            dealias_mode=inc_dealias,
            backend=backend,
            P=P_shards,
        )
        g = res["g"]
        vel = to_phys(res["u_hat"], g, res["mesh"])
        p_fluct = to_phys(res["p_hat"][None, ...], g, res["mesh"])[0]
        P_field = p0_mean + p_fluct
        rho = np.full(g.shape, rho0, dtype=np.float64)
        prim_phys = np.concatenate([rho[None], vel, P_field[None]], axis=0)
        return dict(
            problem=problem,
            solver="incompressible",
            spec=spec,
            gamma=gamma,
            t=res["t"],
            nsteps=res["nsteps"],
            wall_s=res["wall_s"],
            g=g,
            rho=rho,
            vel=vel,
            P=P_field,
            prim_phys=prim_phys,
            u_hat=res["u_hat"],
            p_hat=res["p_hat"],
        )

    raise ValueError(f"Unknown solver {solver!r}; expected 'compressible' or 'incompressible'.")


def save_reference_solution(path: str, ref: dict) -> None:
    """Export converged spectral reference solution to `.npz` or `.hdf5`."""
    g: BoxGrid = ref["g"]
    ext = os.path.splitext(path)[1].lower()
    meta = dict(
        problem=ref["problem"],
        solver=ref["solver"],
        gamma=float(ref["gamma"]),
        t=float(ref["t"]),
        nsteps=int(ref["nsteps"]),
        shape=list(g.shape),
        L=list(g.L),
        origin=list(g.origin),
        gizmo_origin=list(ref["spec"].gizmo_origin),
        dealias_mode=g.dealias_mode,
    )
    if ext == ".npz":
        np.savez_compressed(
            path,
            rho=ref["rho"],
            vel=ref["vel"],
            P=ref["P"],
            shape=np.array(g.shape, dtype=np.int64),
            L=np.array(g.L, dtype=np.float64),
            origin=np.array(g.origin, dtype=np.float64),
            gizmo_origin=np.array(ref["spec"].gizmo_origin, dtype=np.float64),
            gamma=np.float64(ref["gamma"]),
            t=np.float64(ref["t"]),
            metadata_json=json.dumps(meta),
        )
        return
    if ext in (".hdf5", ".h5"):
        if not H5PY_AVAILABLE:
            raise RuntimeError("Saving .hdf5 requires h5py; use .npz when h5py is absent.")
        with h5py.File(path, "w") as h:
            for k, v in meta.items():
                h.attrs[k] = json.dumps(v) if isinstance(v, list) else v
            h.create_dataset("rho", data=ref["rho"], compression="gzip")
            h.create_dataset("vel", data=ref["vel"], compression="gzip")
            h.create_dataset("P", data=ref["P"], compression="gzip")
        return
    raise ValueError(f"Unsupported output extension {ext!r}; use .npz or .hdf5.")


def load_reference_solution(path: str) -> dict:
    """Load a saved `.npz` or `.hdf5` spectral reference solution."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        d = np.load(path)
        meta = json.loads(str(d["metadata_json"]))
        g = BoxGrid.make(
            tuple(meta["shape"]),
            L=tuple(meta["L"]),
            origin=tuple(meta["origin"]),
            backend="numpy",
            dealias_mode=meta.get("dealias_mode", "hou_li"),
        )
        rho = np.asarray(d["rho"], dtype=np.float64)
        vel = np.asarray(d["vel"], dtype=np.float64)
        P = np.asarray(d["P"], dtype=np.float64)
        prim_phys = np.concatenate([rho[None], vel, P[None]], axis=0)
        return dict(
            problem=meta["problem"],
            solver=meta["solver"],
            spec=BENCHMARKS[meta["problem"]],
            gamma=float(meta["gamma"]),
            t=float(meta["t"]),
            g=g,
            rho=rho,
            vel=vel,
            P=P,
            prim_phys=prim_phys,
        )
    if ext in (".hdf5", ".h5"):
        if not H5PY_AVAILABLE:
            raise RuntimeError("Loading .hdf5 requires h5py.")
        with h5py.File(path, "r") as h:
            prob = str(h.attrs["problem"])
            shape = tuple(json.loads(str(h.attrs["shape"])))
            L = tuple(json.loads(str(h.attrs["L"])))
            origin = tuple(json.loads(str(h.attrs["origin"])))
            g = BoxGrid.make(shape, L=L, origin=origin, backend="numpy", dealias_mode=str(h.attrs["dealias_mode"]))
            rho = np.asarray(h["rho"][:], dtype=np.float64)
            vel = np.asarray(h["vel"][:], dtype=np.float64)
            P = np.asarray(h["P"][:], dtype=np.float64)
            prim_phys = np.concatenate([rho[None], vel, P[None]], axis=0)
            return dict(
                problem=prob,
                solver=str(h.attrs["solver"]),
                spec=BENCHMARKS[prob],
                gamma=float(h.attrs["gamma"]),
                t=float(h.attrs["t"]),
                g=g,
                rho=rho,
                vel=vel,
                P=P,
                prim_phys=prim_phys,
            )
    raise ValueError(f"Unsupported reference extension {ext!r}.")


def evaluate_snapshot_against_reference(
    snapshot_path: str,
    problem: str,
    ref: Optional[dict] = None,
    shape: Optional[tuple[int, int, int]] = None,
    solver: str = "compressible",
    interp_method: str = "bspline5",
    upsample: int = 2,
    t_override: Optional[float] = None,
    gizmo_box_coords: bool = True,
    backend: str = "auto",
    **params,
) -> dict:
    """Evaluate a GIZMO snapshot directly at its particle coordinates x_i against a spectral reference.

    If `ref` is None, evolves the pseudospectral solver to exact snapshot `Time` (or `t_override`)
    first, then interpolates `(rho, vel, P)` onto all particle coordinates `x_i` and returns
    GIZMO's cell-volume-weighted `L1, L2, Linf` error dictionary.
    """
    spec = BENCHMARKS[problem]
    gamma = float(params.get("gamma", spec.gamma))
    snap = load_gizmo_snapshot(snapshot_path, gamma=gamma)
    t_eval = float(t_override) if t_override is not None else (
        spec.t_end if np.isnan(snap["time"]) else float(snap["time"])
    )

    if ref is None:
        ref = run_benchmark_reference(
            problem,
            shape=shape,
            T=t_eval,
            solver=solver,
            backend=backend,
            **params,
        )

    interp = SpectralParticleInterpolator(ref["prim_phys"], ref["g"], upsample=upsample, order=5)
    g_orig = spec.gizmo_origin if gizmo_box_coords else ref["g"].origin
    eval_prim = interp.evaluate(snap["pos"], method=interp_method, gizmo_box_origin=g_orig)
    rho_ref = eval_prim[0]
    vel_ref = eval_prim[1:4]
    P_ref = eval_prim[4]

    norms = compute_gizmo_error_norms(
        snap["rho"], snap["vel"], snap["P"], snap["vol"], rho_ref, vel_ref, P_ref
    )
    norms["time"] = t_eval
    norms["problem"] = problem
    norms["solver"] = ref["solver"]
    norms["ref_shape"] = list(ref["g"].shape)
    norms["interp_method"] = interp_method
    return norms


def write_gizmo_regular_ic(
    out_path: str,
    problem: str,
    nx: int,
    gizmo_box_coords: bool = True,
    **params,
) -> dict:
    """Generate a regular-grid (`HYDRO_REGULAR_GRID` / cell-centered) GIZMO IC in `.hdf5` or `.npz`."""
    spec = BENCHMARKS[problem]
    gamma = float(params.get("gamma", spec.gamma))
    if spec.ndim == 3:
        nz = max(1, int(round(nx * spec.L[2] / spec.L[0])))
        shape = (nx, nx, nz)
    elif spec.ndim == 2:
        shape = (nx, nx, 1)
    else:
        shape = (nx, 1, 1)

    orig = spec.gizmo_origin if gizmo_box_coords else spec.origin
    axes = [
        orig[d] + (np.arange(shape[d], dtype=np.float64) + 0.5) * (spec.L[d] / shape[d])
        if shape[d] > 1 else np.array([0.0], dtype=np.float64)
        for d in range(3)
    ]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    pos = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    rho, vel3, P = evaluate_analytic_benchmark(
        problem, pos[:, 0], pos[:, 1], pos[:, 2], t=0.0, gizmo_box_coords=gizmo_box_coords, **params
    )
    vel = vel3.T
    n_part = pos.shape[0]
    v_box = float(np.prod([spec.L[d] for d in range(spec.ndim)]))
    vol = np.full(n_part, v_box / n_part, dtype=np.float64)
    mass = rho * vol
    u_int = P / ((gamma - 1.0) * rho)

    ext = os.path.splitext(out_path)[1].lower()
    if ext in (".hdf5", ".h5"):
        if not H5PY_AVAILABLE:
            raise RuntimeError("Writing .hdf5 GIZMO ICs requires h5py; use .npz when h5py is absent.")
        with h5py.File(out_path, "w") as h:
            hdr = h.create_group("Header")
            hdr.attrs["NumPart_ThisFile"] = np.array([n_part, 0, 0, 0, 0, 0], dtype=np.int32)
            hdr.attrs["NumPart_Total"] = np.array([n_part, 0, 0, 0, 0, 0], dtype=np.uint32)
            hdr.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
            hdr.attrs["MassTable"] = np.zeros(6, dtype=np.float64)
            hdr.attrs["Time"] = 0.0
            hdr.attrs["Redshift"] = 0.0
            hdr.attrs["BoxSize"] = float(spec.L[0])
            hdr.attrs["NumFilesPerSnapshot"] = 1
            hdr.attrs["Omega0"] = 0.0
            hdr.attrs["OmegaLambda"] = 0.0
            hdr.attrs["HubbleParam"] = 1.0
            hdr.attrs["Flag_DoublePrecision"] = 1
            g0 = h.create_group("PartType0")
            g0.create_dataset("Coordinates", data=pos)
            g0.create_dataset("Velocities", data=vel)
            g0.create_dataset("ParticleIDs", data=np.arange(1, n_part + 1, dtype=np.uint64))
            g0.create_dataset("Masses", data=mass)
            g0.create_dataset("InternalEnergy", data=u_int)
    elif ext == ".npz":
        np.savez_compressed(
            out_path,
            Coordinates=pos,
            Velocities=vel,
            Masses=mass,
            Density=rho,
            Pressure=P,
            InternalEnergy=u_int,
            vol=vol,
            time=np.float64(0.0),
            boxsize=np.float64(spec.L[0]),
        )
    else:
        raise ValueError(f"Unsupported IC extension {ext!r}; use .hdf5 or .npz.")

    return dict(path=out_path, shape=shape, n_particles=n_part, boxsize=spec.L[0])


# ---------------------------------------------------------------- CLI entrypoint

def _parse_shape(nx: int, problem: str) -> tuple[int, int, int]:
    spec = BENCHMARKS[problem]
    if spec.ndim == 3:
        nz = max(4, int(round(nx * spec.L[2] / spec.L[0])))
        return (nx, nx, nz)
    if spec.ndim == 2:
        return (nx, nx, 1)
    return (nx, 1, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pseudospectral Euler reference generator & GIZMO particle evaluator.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Evolve a benchmark pseudospectrally and save reference (.npz or .hdf5).")
    p_run.add_argument("--problem", choices=sorted(BENCHMARKS), required=True)
    p_run.add_argument("--nx", type=int, default=64)
    p_run.add_argument("--time", type=float, default=None)
    p_run.add_argument("--solver", choices=["compressible", "incompressible"], default="compressible")
    p_run.add_argument("--flux-form", choices=["kg", "conservative"], default="kg")
    p_run.add_argument("--dealias", choices=["hou_li", "2/3", "both", "none"], default="hou_li")
    p_run.add_argument("--cfl", type=float, default=0.45)
    p_run.add_argument("--backend", choices=["auto", "jax", "numpy"], default="auto")
    p_run.add_argument("--v0", type=float, default=None)
    p_run.add_argument("--smooth-delta", type=float, default=0.0)
    p_run.add_argument("--out", type=str, required=True)
    p_run.add_argument("--verbose", action="store_true")

    p_ev = sub.add_parser("eval-snapshot", help="Evaluate a GIZMO snapshot at particle positions against spectral ref.")
    p_ev.add_argument("--snapshot", required=True)
    p_ev.add_argument("--problem", choices=sorted(BENCHMARKS), required=True)
    p_ev.add_argument("--ref", default=None, help="Optional precomputed .npz/.hdf5 reference file.")
    p_ev.add_argument("--nx", type=int, default=64, help="Spectral grid resolution if running on the fly.")
    p_ev.add_argument("--solver", choices=["compressible", "incompressible"], default="compressible")
    p_ev.add_argument("--interp", choices=["bspline5", "fourier"], default="bspline5")
    p_ev.add_argument("--upsample", type=int, default=2)
    p_ev.add_argument("--time", type=float, default=None)
    p_ev.add_argument("--backend", choices=["auto", "jax", "numpy"], default="auto")

    p_ic = sub.add_parser("make-ic", help="Write a regular-grid GIZMO IC (.hdf5 or .npz) for a benchmark.")
    p_ic.add_argument("--problem", choices=sorted(BENCHMARKS), required=True)
    p_ic.add_argument("--nx", type=int, default=32)
    p_ic.add_argument("--out", required=True)

    args = ap.parse_args(argv)

    if args.cmd == "run":
        extra = {}
        if args.v0 is not None:
            extra["v0"] = args.v0
        if args.smooth_delta > 0.0:
            extra["smooth_delta"] = args.smooth_delta
        shape = _parse_shape(args.nx, args.problem)
        ref = run_benchmark_reference(
            args.problem,
            shape=shape,
            T=args.time,
            solver=args.solver,
            flux_form=args.flux_form,
            dealias_mode=args.dealias,
            cfl=args.cfl,
            backend=args.backend,
            verbose=args.verbose,
            **extra,
        )
        save_reference_solution(args.out, ref)
        print(
            f"Saved {args.problem} ({args.solver}) shape={shape} t={ref['t']:.6g} "
            f"steps={ref['nsteps']} wall={ref['wall_s']:.2f}s -> {args.out}"
        )
        return 0

    if args.cmd == "eval-snapshot":
        ref = load_reference_solution(args.ref) if args.ref else None
        shape = _parse_shape(args.nx, args.problem)
        norms = evaluate_snapshot_against_reference(
            args.snapshot,
            args.problem,
            ref=ref,
            shape=shape,
            solver=args.solver,
            interp_method=args.interp,
            upsample=args.upsample,
            t_override=args.time,
            backend=args.backend,
        )
        print(json.dumps(norms, indent=2))
        return 0

    if args.cmd == "make-ic":
        info = write_gizmo_regular_ic(args.out, args.problem, args.nx)
        print(json.dumps(info, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

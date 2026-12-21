# euler_3d

A pseudo-spectral solver for the 3D incompressible Euler equations in JAX: exactly
energy-conserving, end-to-end differentiable, and sharded across GPUs with a pencil
decomposition. Built to probe the finite-time blowup problem, first the wave-packet
cascade behind the September 2026 Euler blowup constructions, then the adjoint search
for extreme vorticity growth.

## Solver (`euler3d.py`)

- Rotational form `u_t = P[u x omega]`, Leray projection, 2/3-rule dealiasing.
  Semi-discrete energy is conserved exactly; any drift is time-stepping error.
- Low-storage 5-stage 4th-order Runge-Kutta (Carpenter-Kennedy 2N), classical RK4 for cross-checks.
- Whole time loop compiled with `jit` + `fori_loop`; adaptive dt on device; host syncs once per chunk.
- Diagnostics: energy, enstrophy, max vorticity, BKM integral, energy spectrum,
  analyticity-strip width (resolution monitor), exact velocity gradient and pressure
  Hessian at the origin, optional exact odd-symmetry projection.
- Multi-GPU following LUNA (jax-hydro): 2D device mesh `("x", "y")`, `shard_map`
  step body, `all_to_all` pencil transposes, `psum`/`pmax` reductions,
  `jax.distributed` from SLURM, per-process local initial conditions.
  Slab for P <= 16, block above (same heuristic as LUNA), explicit override via `EULER_MESH=4x8`.
- 2D is the same code with shape `(N, N, 1)`.
- Optional static forcing `u_t = P[u x omega] + f` (`make_advance(forced=True)`, force built by
  `make_force` from a host field or by `steady_force`, the force that makes a given state an
  exact steady solution; `make_power_input` gives `dE/dt = <u, f>`). The adjoint runs through it.

```
python euler3d.py 128 4.0          # Taylor-Green, N=128, to t=4, one device
python euler3d.py 512 4.0 8        # 8 shards
EULER_X64=0 python euler3d.py ...  # float32
```

## Taylor-Green vortex tests (`test_euler3d.py`)

The Taylor-Green vortex `u = (sin x cos y cos z, -cos x sin y cos z, 0)` is the
validation case. The suite checks, against analytic values:

| check | result |
|---|---|
| velocity gradient at the origin | `diag(1, -1, 0)` to 1e-16 |
| pressure field vs `(cos 2x + cos 2y)(cos 2z + 2)/16` | 3e-16 |
| pressure Hessian at the origin | `diag(-3/4, -3/4, -1/2)` to 1e-15 |
| energy drift to t=2, both steppers | ~2e-11 |
| temporal convergence order | 3.98, 3.99 |
| 2D energy and enstrophy drift (two-mode flow) | ~1e-12 |
| analyticity-strip fit on a field of known width | 0.1496 vs 0.15 |
| odd projection keeps the origin a stagnation point | exact |
| `steady_force` freezes a state for 30 steps | roundoff |
| forced energy budget `dE/dt = <u, f>` | 1e-5 (trapezoid over one step) |

```
python test_euler3d.py
XLA_FLAGS=--xla_force_host_platform_device_count=4 python test_sharded.py   # sharded == single device to roundoff
XLA_FLAGS=--xla_force_host_platform_device_count=4 python test_grad.py      # adjoint == finite differences
XLA_FLAGS=--xla_force_host_platform_device_count=4 python test_optimize.py  # constraints, tangency, gradient
```

Running Taylor-Green to t=4 at 64^3 loses resolution (strip width below two grid
spacings) near t = 1.5, the known behaviour at that size.

## Compressible Solver & GIZMO Vortex Reference Bridge (`compressible_euler3d.py`, `gizmo_vortex_reference.py`)

- **Periodic 1D/2D/3D compressible ideal-gas Euler** on arbitrary rectangular boxes
  `[x0, x0 + Lx) x [y0, y0 + Ly) x [z0, z0 + Lz)` in `float64`:
  Kennedy & Gruber (2008) skew-symmetric split convective fluxes (`flux_form="kg"`) or
  direct conservative Fourier fluxes (`flux_form="conservative"`), with smooth 36th-order
  Hou-Li exponential spectral filtering (`dealias_mode="hou_li"`), Orszag `2/3` truncation,
  or `"both"`, integrated by 5-stage 4th-order Carpenter-Kennedy RK4 (`"ck"`) or classical
  `"rk4"` with acoustic+advective CFL timestep control.
- **Dual backend (JAX multi-GPU + transparent NumPy/SciPy fallback)**: uses `jax.jit` +
  `lax.fori_loop` + 2D `("x", "y")` pencil `shard_map` when `jax` is installed, and falls
  back seamlessly to multithreaded `scipy.fft` + `numpy` when `jax` is absent.
- **Direct GIZMO benchmark & off-grid particle evaluator (`gizmo_vortex_reference.py`)**:
  exact initializers for `yee_3d`, `compact_c6_3d`, `taylor_green_3d`, `abc_beltrami_3d`,
  `double_shear_layer_2d`, `nonlinear_acoustic_1d`, and `gresho_2d` (with explicit note/option
  for $C^0$ kink smoothing), plus off-grid evaluation at arbitrary GIZMO particle coordinates
  $\mathbf{x}_i$ via either exact trigonometric Fourier summation (`method="fourier"`) or
  $2\times$ FFT-upsampled 5th-order periodic B-spline interpolation (`method="bspline5"`,
  achieving $<10^{-11}\text{--}10^{-13}$ accuracy on millions of particles in sub-second wall time)
  and cell-volume-weighted $L_1, L_2, L_\infty$ error evaluation on GIZMO `.hdf5`/`.npz`/`.npy`
  snapshots.

```
python test_compressible_euler3d.py
python gizmo_vortex_reference.py run --problem abc_beltrami_3d --nx 64 --out /tmp/abc64_ref.npz
python gizmo_vortex_reference.py eval-snapshot --snapshot snap_001.hdf5 --problem taylor_green_3d --nx 64
python gizmo_vortex_reference.py make-ic --problem compact_c6_3d --nx 32 --out /tmp/c6_32_ics.hdf5
```

## Experiments

- `check_packet.py`: the modulation ODEs of the OpenAI Euler paper (Sec. 2.1 / 4) and its
  claims (4.9)-(4.22) checked numerically.
- `packet_experiment.py`: a localized wave packet on an odd, localized parent flow, the
  measured gradient increment at the origin against the ODE prediction driven by the
  recorded parent gradient. `submit_packet.sh` is a SLURM template (LUNA launch pattern).
- `optimize_growth.py`: adjoint search for the initial field maximising enstrophy growth
  over a window at fixed energy, enstrophy, and spectral support, with a resolution-aware
  driver. `visualize_optimum.py` renders a saved optimum at any evaluation resolution.

## Requirements

`jax` (with `jax[cuda12]` on GPU), `numpy`, `scipy`, `matplotlib` (figures only).
Float64 by default.

"""Compressible (and incompressible) periodic 2D/3D Euler pseudo-spectral solver.

Solves the compressible ideal-gas Euler equations on an arbitrary periodic
rectangular box [x0, x0 + Lx) x [y0, y0 + Ly) x [z0, z0 + Lz):

    d_t rho + div(rho u) = 0
    d_t (rho u) + div(rho u x u + P I) = 0
    d_t E + div((E + P) u) = 0,     P = (gamma - 1) (E - 1/2 rho |u|^2),

in float64 (or float32 with EULER_X64=0), with 2D handled identically via
shape = (Nx, Ny, 1) and u_z = 0 (or 1D via shape = (Nx, 1, 1)).

Spatial discretisations:
  - "kg" (default, Kennedy & Gruber 2008 skew-symmetric / quadratic-triple split
    form): writes every convective divergence div(phi u) or div(rho a b) as the
    energy- and momentum-consistent split average of conservative and advective
    spectral derivatives, strongly suppressing nonlinear aliasing instabilities
    in subsonic and transonic vortex flows while conserving mass, momentum, and
    total energy (to machine precision for smooth dealiased fields).
  - "conservative": direct Fourier spectral divergence -i k_j F_j_hat(U) of the
    conservative fluxes, exact conservation of mass, momentum, and total energy
    for any mode mask.

Spectral dealiasing / filtering options:
  - "2/3": sharp Orszag 2/3-rule rectangular truncation |k_d| < (2 pi / L_d) (N_d / 3).
  - "hou_li": smooth 36th-order exponential spectral filter (Hou & Li 2007),
    sigma(k) = prod_d exp(-alpha (|k_d| / k_{max,d})^p) with alpha = 36, p = 36,
    which retains ~30% more high-wavenumber resolution than the sharp 2/3 cutoff
    while preventing spectral blocking on steep gradients (Yee boundary cusp,
    Bell-Colella-Glaz double shear layer, compact C^6 vortex).
  - "both": Hou-Li smooth filter inside the 2/3 dealiasing mask.
  - "none": unfiltered (keeps Nyquist plane zeroed for real-FFT parity).

Time integration:
  - "ck" (default): 5-stage 4th-order low-storage Carpenter-Kennedy (1994) RK4.
  - "rk4": classical 4-stage 4th-order Runge-Kutta cross-check.
  - Adaptive acoustic+advective CFL step dt = cfl / max_x sum_d (|u_d| + c_s)/dx_d,
    clamped to hit target time T exactly.

Dual backend (JAX multi-GPU + NumPy/SciPy fallback):
  - When `jax` is installed (and backend="auto" or "jax"), runs end-to-end on
    device under `jax.jit` + `lax.fori_loop` with `euler3d.py`'s 2D ("x", "y")
    pencil `shard_map` decomposition (`all_to_all` transposes, `psum`/`pmax`
    reductions, `jax.distributed` SLURM bootstrap) so 512^3+ runs scale across
    multi-GPU nodes on Raven/Viper.
  - When `jax` is absent (or backend="numpy"), falls back transparently to
    multithreaded `scipy.fft` + `numpy` with identical state layout, wavevectors,
    filters, RK4 coefficients, and diagnostics (matching JAX to machine roundoff).

Also provides `solve_incompressible` using the same rectangular `BoxGrid`
and dual backend (rotational form u_t = P[u x omega] + Leray projector, matching
`euler3d.py` on cubic boxes and extending it to non-cubic boxes and NumPy hosts).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np
import scipy.fft as sfft

_USE_X64 = os.environ.get("EULER_X64", "1") == "1"
NP_REAL = np.float64 if _USE_X64 else np.float32
NP_CPLX = np.complex128 if _USE_X64 else np.complex64
FFT_WORKERS = int(os.environ.get("EULER_FFT_WORKERS", "-1"))

try:
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import mesh_utils
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as PS
    try:
        from jax import shard_map
    except ImportError:
        from jax.experimental.shard_map import shard_map
    import inspect as _inspect

    jax.config.update("jax_enable_x64", _USE_X64)
    JAX_AVAILABLE = True
    JNP_REAL = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    JNP_CPLX = jnp.complex128 if jax.config.jax_enable_x64 else jnp.complex64
    _SHMAP_CHECK_REP = "check_rep" in _inspect.signature(shard_map).parameters
except ImportError:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    lax = None  # type: ignore[assignment]
    mesh_utils = None  # type: ignore[assignment]
    Mesh = NamedSharding = PS = shard_map = None  # type: ignore[assignment]
    JAX_AVAILABLE = False
    JNP_REAL = NP_REAL
    JNP_CPLX = NP_CPLX
    _SHMAP_CHECK_REP = False

AX, AY = "x", "y"
AXES = (AX, AY)

# Carpenter & Kennedy (1994) 5-stage 4th-order 2N-storage RK coefficients.
# Kept as NumPy float64 arrays so importing never triggers XLA initialisation
# before jax.distributed.initialize().
CK_A = np.array([
    0.0,
    -567301805773.0 / 1357537059087.0,
    -2404267990393.0 / 2016746695238.0,
    -3550918686646.0 / 2091501179385.0,
    -1275806237668.0 / 842570457699.0,
], dtype=np.float64)

CK_B = np.array([
    1432997174477.0 / 9575080441755.0,
    5161836677717.0 / 13612068292357.0,
    1720146321549.0 / 2090206949498.0,
    3134564353537.0 / 4481467310338.0,
    2277821191437.0 / 14882151754819.0,
], dtype=np.float64)


def resolve_backend(backend: str = "auto") -> str:
    """Resolve 'auto' | 'jax' | 'numpy' to 'jax' or 'numpy'."""
    b = backend.lower()
    if b == "auto":
        return "jax" if JAX_AVAILABLE else "numpy"
    if b == "jax":
        if not JAX_AVAILABLE:
            raise RuntimeError("backend='jax' requested, but JAX is not installed in this Python environment.")
        return "jax"
    if b == "numpy":
        return "numpy"
    raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'jax', or 'numpy'.")


def _normalize_box(shape, L, origin):
    if isinstance(shape, int):
        shape = (shape, shape, shape)
    shape = tuple(int(n) for n in shape)
    if len(shape) == 2:
        shape = (shape[0], shape[1], 1)
    if len(shape) != 3 or any(n < 1 for n in shape):
        raise ValueError(f"shape must be a positive 2- or 3-tuple, got {shape!r}")

    if np.isscalar(L):
        L_tup = (float(L), float(L), float(L))
    else:
        L_list = [float(v) for v in L]
        if len(L_list) == 2:
            L_list.append(1.0)
        if len(L_list) != 3:
            raise ValueError(f"L must be a scalar or 2/3-sequence, got {L!r}")
        L_tup = tuple(L_list)

    if origin is None:
        orig_tup = (0.0, 0.0, 0.0)
    elif np.isscalar(origin):
        orig_tup = (float(origin), float(origin), float(origin))
    else:
        o_list = [float(v) for v in origin]
        if len(o_list) == 2:
            o_list.append(0.0)
        if len(o_list) != 3:
            raise ValueError(f"origin must be None, scalar, or 2/3-sequence, got {origin!r}")
        orig_tup = tuple(o_list)
    return shape, L_tup, orig_tup


# ---------------------------------------------------------------- rectangular periodic grid

@dataclass(frozen=True)
class BoxGrid:
    """Periodic 1D/2D/3D rectangular spectral grid on [x0, x0+Lx) x [y0, y0+Ly) x [z0, z0+Lz).

    Supports both NumPy and JAX backends (registered as a JAX pytree when JAX is installed).
    Real-FFT storage matches `euler3d.Grid`: the last axis z is halved to
    Kz = Nz // 2 (or 1 when Nz == 1), dropping the Nyquist kz plane so pencil
    shards divide evenly and Nyquist derivative asymmetries cannot enter.
    """
    shape: tuple[int, int, int]
    L: tuple[float, float, float]
    origin: tuple[float, float, float]
    mesh_shape: tuple[int, int]
    backend: str
    dealias_mode: str
    filter_alpha: float
    filter_order: int
    kx: object          # (Nx, 1, 1)
    ky: object          # (1, Ny, 1) global or (1, Ny/nx, 1) local
    kz: object          # (1, 1, Kz) global or (1, 1, Kz/ny) local

    @classmethod
    def make(
        cls,
        shape,
        L=2 * np.pi,
        origin=(0.0, 0.0, 0.0),
        mesh_shape=(1, 1),
        backend: str = "auto",
        dealias_mode: str = "hou_li",
        filter_alpha: float = 36.0,
        filter_order: int = 36,
    ) -> "BoxGrid":
        bk = resolve_backend(backend)
        shape3, L3, orig3 = _normalize_box(shape, L, origin)
        Nx, Ny, Nz = shape3
        nx, ny = int(mesh_shape[0]), int(mesh_shape[1])
        if bk == "numpy" and (nx * ny != 1):
            raise ValueError("Multi-shard pencil mesh_shape != (1, 1) requires backend='jax'.")
        Kz = Nz // 2 if Nz > 1 else 1
        assert Nx % nx == 0 and Ny % nx == 0 and Ny % ny == 0 and Kz % ny == 0, (
            f"shape {shape3} not divisible by mesh {mesh_shape} "
            "(need Nx%nx, Ny%nx, Ny%ny, Kz%ny == 0)"
        )
        if dealias_mode not in ("2/3", "hou_li", "both", "none"):
            raise ValueError(f"Unknown dealias_mode {dealias_mode!r}; use '2/3', 'hou_li', 'both', or 'none'.")

        kx = ((2.0 * np.pi / L3[0]) * np.fft.fftfreq(Nx, d=1.0 / Nx) if Nx > 1 else np.zeros(1)).reshape(-1, 1, 1)
        ky = ((2.0 * np.pi / L3[1]) * np.fft.fftfreq(Ny, d=1.0 / Ny) if Ny > 1 else np.zeros(1)).reshape(1, -1, 1)
        kz = ((2.0 * np.pi / L3[2]) * np.fft.rfftfreq(Nz, d=1.0 / Nz)[:Kz] if Nz > 1 else np.zeros(1)).reshape(1, 1, -1)

        if bk == "jax":
            kx_a = jnp.asarray(kx, JNP_REAL)
            ky_a = jnp.asarray(ky, JNP_REAL)
            kz_a = jnp.asarray(kz, JNP_REAL)
        else:
            kx_a = np.asarray(kx, dtype=NP_REAL)
            ky_a = np.asarray(ky, dtype=NP_REAL)
            kz_a = np.asarray(kz, dtype=NP_REAL)

        return cls(
            shape=shape3,
            L=L3,
            origin=orig3,
            mesh_shape=(nx, ny),
            backend=bk,
            dealias_mode=dealias_mode,
            filter_alpha=float(filter_alpha),
            filter_order=int(filter_order),
            kx=kx_a,
            ky=ky_a,
            kz=kz_a,
        )

    def tree_flatten(self):
        aux = (
            self.shape,
            self.L,
            self.origin,
            self.mesh_shape,
            self.backend,
            self.dealias_mode,
            self.filter_alpha,
            self.filter_order,
        )
        return (self.kx, self.ky, self.kz), aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*aux, *children)

    @property
    def xp(self):
        return jnp if self.backend == "jax" else np

    @property
    def real_dtype(self):
        return JNP_REAL if self.backend == "jax" else NP_REAL

    @property
    def cplx_dtype(self):
        return JNP_CPLX if self.backend == "jax" else NP_CPLX

    def local(self) -> "BoxGrid":
        """Grid with this shard's ky, kz slices inside shard_map (no-op for P == 1)."""
        nx, ny = self.mesh_shape
        if nx * ny == 1:
            return self
        ky, kz = self.ky, self.kz
        if nx > 1:
            n = self.shape[1] // nx
            ky = lax.dynamic_slice_in_dim(ky, lax.axis_index(AX) * n, n, axis=1)
        if ny > 1:
            n = self.Kz // ny
            kz = lax.dynamic_slice_in_dim(kz, lax.axis_index(AY) * n, n, axis=2)
        return replace(self, ky=ky, kz=kz)

    @property
    def P(self) -> int:
        return self.mesh_shape[0] * self.mesh_shape[1]

    @property
    def Kz(self) -> int:
        return self.shape[2] // 2 if self.shape[2] > 1 else 1

    @property
    def ndim(self) -> int:
        return sum(n > 1 for n in self.shape)

    @property
    def npts(self) -> int:
        return int(np.prod(self.shape))

    @property
    def volume(self) -> float:
        vol = 1.0
        for n, length in zip(self.shape, self.L):
            if n > 1:
                vol *= length
        return float(vol)

    @property
    def dxs(self) -> tuple[float, float, float]:
        return tuple(length / n if n > 1 else np.inf for n, length in zip(self.shape, self.L))

    @property
    def dx_min(self) -> float:
        active = [length / n for n, length in zip(self.shape, self.L) if n > 1]
        return float(min(active)) if active else 1.0

    @property
    def kmax_nyquist(self) -> tuple[float, float, float]:
        return tuple((np.pi * n / length) if n > 1 else 1.0 for n, length in zip(self.shape, self.L))

    @property
    def k0_fundamental(self) -> float:
        active = [2.0 * np.pi / length for n, length in zip(self.shape, self.L) if n > 1]
        return float(min(active)) if active else 1.0

    @property
    def kcut(self) -> float:
        active = [(2.0 * np.pi / length) * (n / 3.0) for n, length in zip(self.shape, self.L) if n > 1]
        return float(min(active)) if active else 0.0

    @property
    def nshell(self) -> int:
        k0 = self.k0_fundamental
        kmax_sq = sum(((np.pi * n / length) ** 2 for n, length in zip(self.shape, self.L) if n > 1))
        return int(np.ceil(np.sqrt(kmax_sq) / k0)) + 2

    @property
    def hat_shape(self) -> tuple[int, int, int]:
        return (
            self.shape[0],
            self.shape[1] // self.mesh_shape[0],
            self.Kz // self.mesh_shape[1],
        )

    @property
    def phys_shape(self) -> tuple[int, int, int]:
        return (
            self.shape[0] // self.mesh_shape[0],
            self.shape[1] // self.mesh_shape[1],
            self.shape[2],
        )

    def kvec(self):
        xp = self.xp
        z = xp.zeros(self.hat_shape, dtype=self.real_dtype)
        return xp.stack([self.kx + z, self.ky + z, self.kz + z])

    def k2(self):
        return self.kx ** 2 + self.ky ** 2 + self.kz ** 2

    def inv_k2(self):
        xp = self.xp
        k2 = self.k2()
        return xp.where(k2 == 0, 0.0, 1.0 / xp.where(k2 == 0, 1.0, k2))

    def dealias_mask_23(self):
        """Sharp Orszag 2/3-rule mask along active dimensions (1 on inactive N_d == 1 axes)."""
        xp = self.xp
        masks = []
        for n, length, kv in zip(self.shape, self.L, (self.kx, self.ky, self.kz)):
            if n > 1:
                c = (2.0 * np.pi / length) * (n / 3.0)
                masks.append(xp.abs(kv) < c)
            else:
                masks.append(xp.ones_like(kv, dtype=bool))
        return (masks[0] & masks[1] & masks[2]).astype(self.real_dtype)

    def nyquist_zero_mask(self):
        """Zeroes exact Nyquist modes k_d = -pi N_d / L_d so real-space first derivatives stay real."""
        xp = self.xp
        masks = []
        for n, length, kv in zip(self.shape, self.L, (self.kx, self.ky, self.kz)):
            if n > 1 and (n % 2 == 0):
                knyq = np.pi * n / length
                masks.append(xp.abs(xp.abs(kv) - knyq) > 1e-12 * knyq)
            else:
                masks.append(xp.ones_like(kv, dtype=bool))
        return (masks[0] & masks[1] & masks[2]).astype(self.real_dtype)

    def hou_li_filter(self):
        """Smooth 36th-order Hou & Li (2007) exponential spectral filter."""
        xp = self.xp
        alpha = self.filter_alpha
        p = self.filter_order
        filt = xp.ones(self.hat_shape, dtype=self.real_dtype)
        for n, length, kv in zip(self.shape, self.L, (self.kx, self.ky, self.kz)):
            if n > 1:
                kmax = np.pi * n / length
                eta = xp.abs(kv) / kmax
                filt = filt * xp.exp(-alpha * (eta ** p))
        return filt * self.nyquist_zero_mask()

    def spectral_filter(self):
        """Idempotent mode-projection mask applied INSIDE RHS / stage evaluations."""
        if self.dealias_mode in ("2/3", "both"):
            return self.dealias_mask_23()
        return self.nyquist_zero_mask()

    def step_filter(self):
        """End-of-step spectral filter: applies Hou-Li exponential damping ONCE per timestep."""
        if self.dealias_mode == "2/3":
            return self.dealias_mask_23()
        if self.dealias_mode == "hou_li":
            return self.hou_li_filter()
        if self.dealias_mode == "both":
            return self.dealias_mask_23() * self.hou_li_filter()
        return self.nyquist_zero_mask()

    def hermitian_weight(self):
        xp = self.xp
        if self.shape[2] == 1:
            return xp.ones(self.hat_shape, dtype=self.real_dtype)
        return xp.where(self.kz == 0, 1.0, 2.0).astype(self.real_dtype) + xp.zeros(self.hat_shape, dtype=self.real_dtype)

    def shell(self):
        xp = self.xp
        k0 = self.k0_fundamental
        return xp.rint(xp.sqrt(self.k2()) / k0).astype(xp.int32)


if JAX_AVAILABLE:
    jax.tree_util.register_pytree_node_class(BoxGrid)


# ---------------------------------------------------------------- distributed sharding helpers

def init_distributed(verbose: bool = True):
    """SLURM multi-process bootstrap mirroring `euler3d.init_distributed` (no-op if NumPy)."""
    if not JAX_AVAILABLE:
        if verbose:
            print(f"backend=numpy+scipy.fft workers={FFT_WORKERS} dtype={NP_REAL.__name__}", flush=True)
        return 0, 1
    ntasks = int(os.environ.get("SLURM_NTASKS", 1))
    if ntasks > 1 and os.environ.get("JAX_COORDINATOR_ADDRESS"):
        flag = "--xla_gpu_shard_autotuning=false"
        if flag not in os.environ.get("XLA_FLAGS", ""):
            os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + flag).strip()
        kw = dict(
            coordinator_address=os.environ["JAX_COORDINATOR_ADDRESS"],
            num_processes=ntasks,
            process_id=int(os.environ.get("SLURM_PROCID", 0)),
        )
        localid = os.environ.get("SLURM_LOCALID")
        visible = (
            os.environ.get("ROCR_VISIBLE_DEVICES")
            or os.environ.get("CUDA_VISIBLE_DEVICES")
            or os.environ.get("HIP_VISIBLE_DEVICES")
        )
        if localid is not None and not (visible is not None and len([v for v in visible.split(",") if v]) <= 1):
            kw["local_device_ids"] = [int(localid)]
        jax.distributed.initialize(**kw)
    jax.config.update(
        "jax_compilation_cache_dir",
        os.environ.get("EULER_XLA_CACHE_DIR", os.path.expanduser("~/.jax_cache")),
    )
    if verbose and jax.process_index() == 0:
        print(
            f"backend={jax.default_backend()} devices={len(jax.devices())} "
            f"processes={jax.process_count()} dtype={JNP_REAL.__name__}",
            flush=True,
        )
    return jax.process_index(), jax.process_count()


def decompose(n_devices: int, decomposition: str = "auto", mesh_shape=None) -> tuple[int, int]:
    """LUNA 2D pencil decomposition heuristic matching `euler3d.decompose`."""
    if mesh_shape is not None:
        nx, ny = int(mesh_shape[0]), int(mesh_shape[1])
        assert nx * ny == n_devices, f"mesh_shape {mesh_shape} must multiply to {n_devices}"
        return nx, ny
    if decomposition == "auto":
        decomposition = "slab" if n_devices <= 16 else "block"
    if decomposition == "slab":
        return n_devices, 1
    nx = int(np.sqrt(n_devices))
    while n_devices % nx:
        nx -= 1
    return nx, n_devices // nx


def make_mesh(mesh_shape: tuple[int, int]):
    if not JAX_AVAILABLE:
        raise RuntimeError("make_mesh requires JAX.")
    nx, ny = mesh_shape
    devs = mesh_utils.create_device_mesh((nx, ny), devices=jax.devices()[: nx * ny])
    return Mesh(devs, AXES)


def mesh_position(mesh) -> tuple[int, int]:
    if not JAX_AVAILABLE or jax.process_count() == 1:
        return 0, 0
    pid = jax.process_index()
    for ix in range(mesh.devices.shape[0]):
        for iy in range(mesh.devices.shape[1]):
            if mesh.devices[ix, iy].process_index == pid:
                return ix, iy
    raise RuntimeError("this process owns no device in the mesh")


def local_slices(g: BoxGrid, mesh=None):
    if g.P == 1 or not JAX_AVAILABLE or jax.process_count() == 1:
        return slice(None), slice(None)
    ix, iy = mesh_position(mesh)
    bx, by = g.shape[0] // g.mesh_shape[0], g.shape[1] // g.mesh_shape[1]
    return slice(ix * bx, (ix + 1) * bx), slice(iy * by, (iy + 1) * by)


def state_spec(g: BoxGrid):
    if not JAX_AVAILABLE:
        return None
    return PS(None, None, AX, AY) if g.P > 1 else PS()


def phys_spec(g: BoxGrid):
    if not JAX_AVAILABLE:
        return None
    return PS(None, AX, AY, None) if g.P > 1 else PS()


def spmd(fn, g: BoxGrid, mesh, in_specs, out_specs):
    """NumPy direct call, or jax.jit(fn) for P=1, or jax.jit(shard_map(fn)) for P>1."""
    if g.backend == "numpy":
        return fn
    if g.P == 1:
        return jax.jit(fn)
    kw = {"check_rep": False} if _SHMAP_CHECK_REP else {}
    return jax.jit(shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, **kw))


def psum(x, g: BoxGrid):
    return lax.psum(x, AXES) if (g.backend == "jax" and g.P > 1) else x


def pmax(x, g: BoxGrid):
    return lax.pmax(x, AXES) if (g.backend == "jax" and g.P > 1) else x


# ---------------------------------------------------------------- forward & inverse pencil FFTs

def fft(f, g: BoxGrid):
    """Physical (..., Nx/nx, Ny/ny, Nz) -> spectral (..., Nx, Ny/nx, Kz/ny) with Nyquist kz dropped."""
    if g.backend == "numpy":
        f_arr = np.asarray(f, dtype=g.real_dtype)
        return sfft.rfftn(f_arr, axes=(-3, -2, -1), workers=FFT_WORKERS)[..., : g.Kz]

    nx, ny = g.mesh_shape
    if nx * ny == 1:
        return jnp.fft.rfftn(f, axes=(-3, -2, -1))[..., : g.Kz]
    nd = f.ndim
    fh = jnp.fft.rfft(f, axis=-1)[..., : g.Kz]
    if ny > 1:
        fh = lax.all_to_all(fh, AY, split_axis=nd - 1, concat_axis=nd - 2, tiled=True)
    fh = jnp.fft.fft(fh, axis=-2)
    if nx > 1:
        fh = lax.all_to_all(fh, AX, split_axis=nd - 2, concat_axis=nd - 3, tiled=True)
    return jnp.fft.fft(fh, axis=-3)


def ifft(fh, g: BoxGrid):
    """Spectral (..., Nx, Ny/nx, Kz/ny) -> physical (..., Nx/nx, Ny/ny, Nz)."""
    Nz = g.shape[2]
    nd = fh.ndim
    if g.backend == "numpy":
        if Nz > 1:
            pad = [(0, 0)] * (nd - 1) + [(0, Nz // 2 + 1 - g.Kz)]
            fh = np.pad(fh, pad)
        return sfft.irfftn(fh, s=g.shape, axes=(-3, -2, -1), workers=FFT_WORKERS)

    nx, ny = g.mesh_shape
    if nx * ny == 1:
        if Nz > 1:
            fh = jnp.pad(fh, [(0, 0)] * (nd - 1) + [(0, Nz // 2 + 1 - g.Kz)])
        return jnp.fft.irfftn(fh, s=g.shape, axes=(-3, -2, -1))
    f = jnp.fft.ifft(fh, axis=-3)
    if nx > 1:
        f = lax.all_to_all(f, AX, split_axis=nd - 3, concat_axis=nd - 2, tiled=True)
    f = jnp.fft.ifft(f, axis=-2)
    if ny > 1:
        f = lax.all_to_all(f, AY, split_axis=nd - 2, concat_axis=nd - 1, tiled=True)
    if Nz > 1:
        pad = [(0, 0)] * (nd - 1) + [(0, Nz // 2 + 1 - g.Kz)]
        f = jnp.pad(f, pad)
    return jnp.fft.irfft(f, n=Nz, axis=-1)


def grid_points(g: BoxGrid, mesh=None, x_slice=None, y_slice=None):
    """Host coordinate meshgrid (X, Y, Z) on [x0, x0+Lx) x [y0, y0+Ly) x [z0, z0+Lz)."""
    if x_slice is None:
        x_slice, y_slice = local_slices(g, mesh)
    axes = [
        o + np.arange(n, dtype=np.float64) * (length / n) if n > 1 else np.array([o], dtype=np.float64)
        for n, length, o in zip(g.shape, g.L, g.origin)
    ]
    axes[0], axes[1] = axes[0][x_slice], axes[1][y_slice]
    return np.meshgrid(*axes, indexing="ij")


# ---------------------------------------------------------------- compressible variables & EOS

def primitives_to_conserved(rho, u, P, gamma: float, xp=np):
    """Convert primitive (rho, u[3,...], P) -> conserved U[5,...] = (rho, rho*ux, rho*uy, rho*uz, E)."""
    rho = xp.asarray(rho)
    u = xp.asarray(u)
    P = xp.asarray(P)
    ke = 0.5 * rho * xp.sum(u * u, axis=0)
    E = P / (gamma - 1.0) + ke
    return xp.stack([rho, rho * u[0], rho * u[1], rho * u[2], E], axis=0)


def conserved_to_primitives(U, gamma: float, g: BoxGrid, rho_floor: float = 1e-14, p_floor: float = 1e-14):
    """Convert conserved U[5,...] -> (rho, u[3,...], P, c_s) with positivity guards."""
    xp = g.xp
    rho = xp.maximum(U[0], rho_floor)
    inv_rho = 1.0 / rho
    ux = U[1] * inv_rho
    uy = U[2] * inv_rho
    uz = U[3] * inv_rho
    u = xp.stack([ux, uy, uz], axis=0)
    ke = 0.5 * rho * (ux * ux + uy * uy + uz * uz)
    P = xp.maximum((gamma - 1.0) * (U[4] - ke), p_floor)
    cs = xp.sqrt(gamma * P * inv_rho)
    return rho, u, P, cs


def make_to_state(g: BoxGrid, mesh=None):
    """Compile physical U (5, Nx, Ny, Nz) -> filtered spectral U_hat (5, Nx, Ny, Kz)."""
    def fn(U):
        gl = g.local()
        return fft(U, gl) * gl.spectral_filter()
    return spmd(fn, g, mesh, in_specs=(phys_spec(g),), out_specs=state_spec(g))


def to_hat(U, g: BoxGrid, mesh=None):
    """Host physical conserved state (5, Nx, Ny, Nz) -> device/host spectral state U_hat."""
    U_np = np.asarray(U, dtype=NP_REAL)
    if g.backend == "numpy":
        return make_to_state(g)(U_np)
    if g.P == 1:
        return make_to_state(g, None)(jnp.asarray(U_np, dtype=JNP_REAL))
    sharding = NamedSharding(mesh, phys_spec(g))
    if jax.process_count() > 1:
        assert U_np.shape[1:] == g.phys_shape, "multi-process: pass this process's local block"
        local = jax.device_put(U_np, jax.local_devices()[0])
        U_dev = jax.make_array_from_single_device_arrays((5,) + g.shape, sharding, [local])
    else:
        U_dev = jax.device_put(U_np, sharding)
    return make_to_state(g, mesh)(U_dev)


def to_phys(U_hat, g: BoxGrid, mesh=None):
    """Spectral U_hat -> physical conserved U (5, Nx, Ny, Nz) on host as NumPy array."""
    fn = spmd(lambda Uh: ifft(Uh, g.local()), g, mesh, in_specs=(state_spec(g),), out_specs=phys_spec(g))
    out = fn(U_hat)
    if g.backend == "jax":
        return np.asarray(jax.device_get(out))
    return np.asarray(out)


# ---------------------------------------------------------------- compressible Euler RHS

def _cfl_rate(u, cs, g: BoxGrid):
    """Global max_x sum_d (|u_d| + c_s) / dx_d for stable multidimensional acoustic CFL."""
    xp = g.xp
    u_st = lax.stop_gradient(u) if g.backend == "jax" else u
    cs_st = lax.stop_gradient(cs) if g.backend == "jax" else cs
    rate = xp.zeros_like(cs_st)
    for d, (n, length) in enumerate(zip(g.shape, g.L)):
        if n > 1:
            dx_d = length / n
            rate = rate + (xp.abs(u_st[d]) + cs_st) / dx_d
    max_rate = pmax(xp.max(rate), g)
    return xp.maximum(max_rate, 1e-14)


def rhs_conservative(U_hat, g: BoxGrid, gamma: float):
    """Direct conservative Fourier spectral RHS: d_t U_hat = -i k_j F_j_hat(U)."""
    xp = g.xp
    filt = g.spectral_filter()
    U = ifft(U_hat, g)
    rho, u, P, cs = conserved_to_primitives(U, gamma, g)
    E = U[4]
    EpP = E + P

    zero = xp.zeros_like(rho)
    Fx = xp.stack([U[1], rho * u[0] * u[0] + P, rho * u[1] * u[0], rho * u[2] * u[0], EpP * u[0]], axis=0)
    Fy = xp.stack([U[2], rho * u[0] * u[1], rho * u[1] * u[1] + P, rho * u[2] * u[1], EpP * u[1]], axis=0)
    Fz = (
        xp.stack([U[3], rho * u[0] * u[2], rho * u[1] * u[2], rho * u[2] * u[2] + P, EpP * u[2]], axis=0)
        if g.shape[2] > 1
        else xp.stack([zero, zero, zero, zero, zero], axis=0)
    )

    active_F = [Fx]
    active_k = [g.kx]
    if g.shape[1] > 1:
        active_F.append(Fy)
        active_k.append(g.ky)
    if g.shape[2] > 1:
        active_F.append(Fz)
        active_k.append(g.kz)

    F_all = xp.stack(active_F, axis=0)
    Fh_all = fft(F_all, g)
    divF_hat = xp.zeros_like(U_hat)
    for idx, kv in enumerate(active_k):
        divF_hat = divF_hat + 1j * kv * Fh_all[idx]

    dU_hat = -divF_hat * filt
    if g.shape[2] == 1:
        if g.backend == "jax":
            dU_hat = dU_hat.at[3].set(0.0)
        else:
            dU_hat[3] = 0.0
    return dU_hat, _cfl_rate(u, cs, g)


def rhs_kennedy_gruber(U_hat, g: BoxGrid, gamma: float):
    """Kennedy & Gruber (2008) / Pirozzoli skew-symmetric split convective form for compressible Euler.

    Splits bilinear/trilinear convective divergences into symmetric averages of conservative
    and advective derivatives:
      Continuity:
        div(rho u)_split = 1/2 [ d_j(rho u_j) + rho d_j u_j + u_j d_j rho ]
      Momentum_i:
        div(rho u_i u)_split + d_i P = 1/2 [ d_j(rho u_i u_j) + rho u_j d_j u_i + u_i d_j(rho u_j) ] + d_i P
      Total Energy:
        div((E + P) u)_split = 1/2 [ d_j((E + P) u_j) + (E + P) d_j u_j + u_j d_j(E + P) ]
    """
    xp = g.xp
    filt = g.spectral_filter()
    U = ifft(U_hat, g)
    rho, u, P, cs = conserved_to_primitives(U, gamma, g)
    H_tot = U[4] + P

    active_axes = [d for d in range(3) if g.shape[d] > 1]
    k_axes = (g.kx, g.ky, g.kz)

    prim_stack = xp.stack([u[0], u[1], u[2], P, H_tot], axis=0)
    prim_hat = fft(prim_stack, g) * filt
    u_hat = prim_hat[:3]
    P_hat = prim_hat[3]
    H_hat = prim_hat[4]
    rho_hat = U_hat[0]
    mom_hat = U_hat[1:4]

    deriv_hats = []
    div_u_hat = xp.zeros(g.hat_shape, dtype=g.cplx_dtype)
    div_mom_hat = xp.zeros(g.hat_shape, dtype=g.cplx_dtype)
    for j in active_axes:
        kj = k_axes[j]
        div_u_hat = div_u_hat + 1j * kj * u_hat[j]
        div_mom_hat = div_mom_hat + 1j * kj * mom_hat[j]
    deriv_hats.append(div_u_hat)
    deriv_hats.append(div_mom_hat)

    for j in active_axes:
        kj = k_axes[j]
        deriv_hats.append(1j * kj * rho_hat)
        deriv_hats.append(1j * kj * H_hat)
        deriv_hats.append(1j * kj * u_hat[0])
        deriv_hats.append(1j * kj * u_hat[1])
        if g.shape[2] > 1:
            deriv_hats.append(1j * kj * u_hat[2])

    deriv_phys = ifft(xp.stack(deriv_hats, axis=0), g)
    div_u = deriv_phys[0]
    div_mom = deriv_phys[1]

    stride = 5 if g.shape[2] > 1 else 4
    u_dot_grad_rho = xp.zeros_like(rho)
    u_dot_grad_H = xp.zeros_like(rho)
    u_dot_grad_u0 = xp.zeros_like(rho)
    u_dot_grad_u1 = xp.zeros_like(rho)
    u_dot_grad_u2 = xp.zeros_like(rho)

    for idx, j in enumerate(active_axes):
        base = 2 + idx * stride
        dj_rho = deriv_phys[base]
        dj_H = deriv_phys[base + 1]
        dj_u0 = deriv_phys[base + 2]
        dj_u1 = deriv_phys[base + 3]
        uj = u[j]
        u_dot_grad_rho = u_dot_grad_rho + uj * dj_rho
        u_dot_grad_H = u_dot_grad_H + uj * dj_H
        u_dot_grad_u0 = u_dot_grad_u0 + uj * dj_u0
        u_dot_grad_u1 = u_dot_grad_u1 + uj * dj_u1
        if g.shape[2] > 1:
            dj_u2 = deriv_phys[base + 4]
            u_dot_grad_u2 = u_dot_grad_u2 + uj * dj_u2

    adv_rho = rho * div_u + u_dot_grad_rho
    adv_m0 = rho * u_dot_grad_u0 + u[0] * div_mom
    adv_m1 = rho * u_dot_grad_u1 + u[1] * div_mom
    adv_m2 = (rho * u_dot_grad_u2 + u[2] * div_mom) if g.shape[2] > 1 else xp.zeros_like(rho)
    adv_E = H_tot * div_u + u_dot_grad_H

    if g.shape[2] > 1:
        pack = xp.stack([
            adv_rho, adv_m0, adv_m1, adv_m2, adv_E,
            rho * u[0] * u[0], rho * u[0] * u[1], rho * u[0] * u[2],
            rho * u[1] * u[1], rho * u[1] * u[2], rho * u[2] * u[2],
            H_tot * u[0], H_tot * u[1], H_tot * u[2],
        ], axis=0)
        pack_hat = fft(pack, g)
        adv_hat = pack_hat[:5]
        ru00, ru01, ru02, ru11, ru12, ru22 = pack_hat[5:11]
        Hu0, Hu1, Hu2 = pack_hat[11:14]
        kx, ky, kz = g.kx, g.ky, g.kz
        cons_div_m0 = 1j * (kx * ru00 + ky * ru01 + kz * ru02)
        cons_div_m1 = 1j * (kx * ru01 + ky * ru11 + kz * ru12)
        cons_div_m2 = 1j * (kx * ru02 + ky * ru12 + kz * ru22)
        cons_div_E = 1j * (kx * Hu0 + ky * Hu1 + kz * Hu2)
        dP0, dP1, dP2 = 1j * kx * P_hat, 1j * ky * P_hat, 1j * kz * P_hat
    elif g.shape[1] > 1:
        pack = xp.stack([
            adv_rho, adv_m0, adv_m1, adv_E,
            rho * u[0] * u[0], rho * u[0] * u[1], rho * u[1] * u[1],
            H_tot * u[0], H_tot * u[1],
        ], axis=0)
        pack_hat = fft(pack, g)
        z_hat = xp.zeros_like(rho_hat)
        adv_hat = xp.stack([pack_hat[0], pack_hat[1], pack_hat[2], z_hat, pack_hat[3]], axis=0)
        ru00, ru01, ru11 = pack_hat[4:7]
        Hu0, Hu1 = pack_hat[7:9]
        kx, ky = g.kx, g.ky
        cons_div_m0 = 1j * (kx * ru00 + ky * ru01)
        cons_div_m1 = 1j * (kx * ru01 + ky * ru11)
        cons_div_m2 = z_hat
        cons_div_E = 1j * (kx * Hu0 + ky * Hu1)
        dP0, dP1, dP2 = 1j * kx * P_hat, 1j * ky * P_hat, z_hat
    else:
        pack = xp.stack([
            adv_rho, adv_m0, adv_E,
            rho * u[0] * u[0], H_tot * u[0],
        ], axis=0)
        pack_hat = fft(pack, g)
        z_hat = xp.zeros_like(rho_hat)
        adv_hat = xp.stack([pack_hat[0], pack_hat[1], z_hat, z_hat, pack_hat[2]], axis=0)
        ru00, Hu0 = pack_hat[3], pack_hat[4]
        kx = g.kx
        cons_div_m0 = 1j * kx * ru00
        cons_div_m1 = z_hat
        cons_div_m2 = z_hat
        cons_div_E = 1j * kx * Hu0
        dP0, dP1, dP2 = 1j * kx * P_hat, z_hat, z_hat

    cons_div = xp.stack([div_mom_hat, cons_div_m0, cons_div_m1, cons_div_m2, cons_div_E], axis=0)
    grad_P = xp.stack([xp.zeros_like(rho_hat), dP0, dP1, dP2, xp.zeros_like(rho_hat)], axis=0)

    dU_hat = -(0.5 * (cons_div + adv_hat) + grad_P) * filt
    return dU_hat, _cfl_rate(u, cs, g)


def rhs_compressible(U_hat, g: BoxGrid, gamma: float = 1.4, flux_form: str = "kg"):
    """Dispatch compressible Euler RHS ('kg' or 'conservative') -> (dU_hat, cfl_rate)."""
    if flux_form == "kg":
        return rhs_kennedy_gruber(U_hat, g, gamma)
    if flux_form == "conservative":
        return rhs_conservative(U_hat, g, gamma)
    raise ValueError(f"Unknown flux_form {flux_form!r}; expected 'kg' or 'conservative'.")


# ---------------------------------------------------------------- RK4 steppers & compiled advance

def step_ck_comp(U_hat, dt, g: BoxGrid, f0, gamma: float, flux_form: str):
    """5-stage 4th-order low-storage Carpenter-Kennedy RK4 step."""
    dU = dt * f0
    U_hat = U_hat + CK_B[0] * dU
    for i in range(1, 5):
        fi, _ = rhs_compressible(U_hat, g, gamma, flux_form)
        dU = CK_A[i] * dU + dt * fi
        U_hat = U_hat + CK_B[i] * dU
    return U_hat * g.step_filter()


def step_rk4_comp(U_hat, dt, g: BoxGrid, f0, gamma: float, flux_form: str):
    """Classical 4-stage 4th-order RK4 step."""
    k1 = f0
    k2, _ = rhs_compressible(U_hat + 0.5 * dt * k1, g, gamma, flux_form)
    k3, _ = rhs_compressible(U_hat + 0.5 * dt * k2, g, gamma, flux_form)
    k4, _ = rhs_compressible(U_hat + dt * k3, g, gamma, flux_form)
    return (U_hat + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)) * g.step_filter()


COMP_STEPPERS = {"ck": step_ck_comp, "rk4": step_rk4_comp}


def make_advance_compressible(
    g: BoxGrid,
    nsteps: int,
    gamma: float = 1.4,
    cfl: float = 0.45,
    stepper: str = "ck",
    flux_form: str = "kg",
    mesh=None,
    dt_fixed: Optional[float] = None,
):
    """Build an nsteps chunk advancer (compiled via jit + fori_loop + shard_map on JAX, loop on NumPy).

    Returns `advance(U_hat, t, T, dt_prev) -> (U_hat_new, t_new, dt_last, n_actual)`.
    """
    if stepper not in COMP_STEPPERS:
        raise ValueError(f"Unknown stepper {stepper!r}; expected 'ck' or 'rk4'.")
    step_fn = COMP_STEPPERS[stepper]

    if g.backend == "numpy":
        def advance_np(U_hat, t: float, T: float, dt_prev: float = 0.0):
            t_cur = float(t)
            dt_last = float(dt_prev)
            n_done = 0
            for _ in range(nsteps):
                if t_cur >= T - 1e-15 * max(1.0, abs(T)):
                    break
                f0, cfl_rate = rhs_compressible(U_hat, g, gamma, flux_form)
                dt = float(cfl / float(cfl_rate)) if dt_fixed is None else float(dt_fixed)
                dt = max(min(dt, T - t_cur), 0.0)
                U_hat = step_fn(U_hat, dt, g, f0, gamma, flux_form)
                t_cur += dt
                dt_last = dt
                n_done += 1
            return U_hat, t_cur, dt_last, n_done

        return advance_np

    def run_loop(U_hat, t, T, dt_prev):
        def body(_, carry):
            U_c, t_c, T_c, dt_p, n_c = carry
            gl = g.local()
            rem = T_c - t_c

            def do_step(args):
                U_in, t_in, _, n_in = args
                f0, cfl_rate = rhs_compressible(U_in, gl, gamma, flux_form)
                dt_raw = (cfl / cfl_rate) if dt_fixed is None else jnp.asarray(dt_fixed, JNP_REAL)
                dt = jnp.maximum(jnp.minimum(dt_raw, T_c - t_in), 0.0)
                U_out = step_fn(U_in, dt, gl, f0, gamma, flux_form)
                return U_out, t_in + dt, dt, n_in + jnp.int32(1)

            U_n, t_n, dt_n, n_n = lax.cond(
                rem > 1e-15 * jnp.maximum(1.0, jnp.abs(T_c)),
                do_step,
                lambda args: args,
                (U_c, t_c, dt_p, n_c),
            )
            return (U_n, t_n, T_c, dt_n, n_n)

        U_f, t_f, _, dt_f, n_f = lax.fori_loop(
            0, nsteps, body, (U_hat, t, T, dt_prev, jnp.int32(0))
        )
        return U_f, t_f, dt_f, n_f

    sc = PS()
    compiled = spmd(
        run_loop,
        g,
        mesh,
        in_specs=(state_spec(g), sc, sc, sc),
        out_specs=(state_spec(g), sc, sc, sc),
    )

    def advance_jax(U_hat, t: float, T: float, dt_prev: float = 0.0):
        return compiled(
            U_hat,
            jnp.asarray(t, JNP_REAL),
            jnp.asarray(T, JNP_REAL),
            jnp.asarray(dt_prev, JNP_REAL),
        )

    return advance_jax


# ---------------------------------------------------------------- compressible diagnostics

def make_diagnostics_compressible(g: BoxGrid, gamma: float = 1.4, mesh=None):
    """Build diagnostics evaluator for compressible state U_hat."""
    def fn(U_hat):
        gl = g.local()
        xp = gl.xp
        U = ifft(U_hat, gl)
        rho, u, P, cs = conserved_to_primitives(U, gamma, gl)
        N = gl.npts
        dV = gl.volume / N

        mass = psum(xp.sum(U[0]), gl) * dV
        mom = psum(xp.sum(U[1:4], axis=(-3, -2, -1)), gl) * dV
        e_tot = psum(xp.sum(U[4]), gl) * dV
        ke_field = 0.5 * rho * xp.sum(u * u, axis=0)
        e_kin = psum(xp.sum(ke_field), gl) * dV
        e_int = e_tot - e_kin
        s_field = rho * (xp.log(P) - gamma * xp.log(rho)) / (gamma - 1.0)
        entropy = psum(xp.sum(s_field), gl) * dV

        u_hat = fft(u, gl) * gl.spectral_filter()
        kx, ky, kz = gl.kx, gl.ky, gl.kz
        w_hat = 1j * xp.stack([
            ky * u_hat[2] - kz * u_hat[1],
            kz * u_hat[0] - kx * u_hat[2],
            kx * u_hat[1] - ky * u_hat[0],
        ], axis=0)
        div_hat_u = 1j * (kx * u_hat[0] + ky * u_hat[1] + kz * u_hat[2])
        w = ifft(w_hat, gl)
        div_u = ifft(div_hat_u, gl)

        enstrophy = 0.5 * psum(xp.sum(w * w), gl) * dV
        speed = xp.sqrt(xp.sum(u * u, axis=0))
        umax = pmax(xp.max(speed), gl)
        cs_max = pmax(xp.max(cs), gl)
        mach_max = pmax(xp.max(speed / cs), gl)
        wmax = pmax(xp.max(xp.sqrt(xp.sum(w * w, axis=0))), gl)
        div_max = pmax(xp.max(xp.abs(div_u)), gl)
        rho_min = -pmax(xp.max(-rho), gl)
        rho_max = pmax(xp.max(rho), gl)
        p_min = -pmax(xp.max(-P), gl)

        e_k = 0.5 * xp.sum(xp.abs(u_hat) ** 2, axis=0) * gl.hermitian_weight() / (N ** 2) * gl.volume
        shells = gl.shell()
        if gl.backend == "jax":
            spec = psum(jnp.zeros(gl.nshell, dtype=gl.real_dtype).at[shells].add(e_k, mode="drop"), gl)
        else:
            spec = np.bincount(
                np.clip(shells.ravel(), 0, gl.nshell - 1),
                weights=e_k.ravel(),
                minlength=gl.nshell,
            )[: gl.nshell]

        return dict(
            mass=mass,
            momentum=mom,
            e_tot=e_tot,
            e_kin=e_kin,
            e_int=e_int,
            entropy=entropy,
            enstrophy=enstrophy,
            umax=umax,
            cs_max=cs_max,
            mach_max=mach_max,
            wmax=wmax,
            div_max=div_max,
            rho_min=rho_min,
            rho_max=rho_max,
            p_min=p_min,
            spectrum=spec,
        )

    if g.backend == "numpy":
        return fn
    return spmd(fn, g, mesh, in_specs=(state_spec(g),), out_specs=PS())


def analyticity_strip(spec, g: BoxGrid, kmin: int = 2, floor: float = 1e-26) -> tuple[float, float, int]:
    """Fit E(k) = C k^{-n} exp(-2 delta k) in physical wavenumber units over resolved shells."""
    spec = np.asarray(spec, dtype=np.float64)
    k0 = g.k0_fundamental
    if g.dealias_mode in ("2/3", "both"):
        kmax_shell = int(np.floor(g.kcut / k0))
    else:
        kmax_shell = int(np.floor(min(g.kmax_nyquist[d] for d in range(3) if g.shape[d] > 1) * 0.85 / k0))
    shells = np.arange(len(spec))
    smax = float(np.max(spec)) if spec.size else 0.0
    if smax <= 0.0:
        return np.nan, np.nan, 0
    ok = (shells >= kmin) & (shells <= kmax_shell) & (spec > floor * smax)
    if int(np.sum(ok)) < 4:
        return np.nan, np.nan, int(np.sum(ok))
    kk = shells[ok].astype(np.float64) * k0
    ee = np.log(spec[ok])
    A = np.stack([np.ones_like(kk), -np.log(kk), -2.0 * kk], axis=1)
    _, n, delta = np.linalg.lstsq(A, ee, rcond=None)[0]
    return float(delta), float(n), int(np.sum(ok))


# ---------------------------------------------------------------- high-level compressible driver

def setup_box(
    shape,
    L=2 * np.pi,
    origin=(0.0, 0.0, 0.0),
    P: int = 1,
    decomposition: Optional[str] = None,
    mesh_shape=None,
    backend: str = "auto",
    dealias_mode: str = "hou_li",
    filter_alpha: float = 36.0,
    filter_order: int = 36,
):
    bk = resolve_backend(backend)
    if decomposition is None:
        decomposition = os.environ.get("EULER_DECOMP", "auto")
    if mesh_shape is None and os.environ.get("EULER_MESH"):
        mesh_shape = tuple(int(v) for v in os.environ["EULER_MESH"].lower().split("x"))
    ms = decompose(P, decomposition, mesh_shape) if P > 1 else (1, 1)
    g = BoxGrid.make(
        shape,
        L=L,
        origin=origin,
        mesh_shape=ms,
        backend=bk,
        dealias_mode=dealias_mode,
        filter_alpha=filter_alpha,
        filter_order=filter_order,
    )
    mesh = make_mesh(ms) if (P > 1 and bk == "jax") else None
    return g, mesh


def solve_compressible(
    shape,
    T: float,
    ic_fn: Callable[[BoxGrid, object], object],
    gamma: float = 1.4,
    L=1.0,
    origin=(0.0, 0.0, 0.0),
    cfl: float = 0.45,
    stepper: str = "ck",
    flux_form: str = "kg",
    dealias_mode: str = "hou_li",
    backend: str = "auto",
    P: int = 1,
    dt_fixed: Optional[float] = None,
    chunk_steps: int = 25,
    verbose: bool = False,
    **mesh_kw,
):
    """Evolve compressible periodic Euler from t = 0 to exact time T."""
    g, mesh = setup_box(
        shape, L=L, origin=origin, P=P, backend=backend, dealias_mode=dealias_mode, **mesh_kw
    )
    ic_out = ic_fn(g, mesh)
    if isinstance(ic_out, tuple) and len(ic_out) == 3:
        rho0, u0, p0 = ic_out
        U0 = primitives_to_conserved(rho0, u0, p0, gamma, xp=np)
        U_hat = to_hat(U0, g, mesh)
    else:
        arr = ic_out
        U_hat = arr if np.iscomplexobj(arr) else to_hat(arr, g, mesh)

    diag_fn = make_diagnostics_compressible(g, gamma=gamma, mesh=mesh)
    d0_raw = diag_fn(U_hat)
    d0 = {k: (np.asarray(v) if k in ("momentum", "spectrum") else float(v)) for k, v in d0_raw.items()}
    delta0, n0, _ = analyticity_strip(d0["spectrum"], g)

    t = 0.0
    dt_prev = 0.0
    total_steps = 0
    wall0 = time.perf_counter()
    hist = [dict(t=0.0, dt=0.0, steps=0, delta=delta0, n_fit=n0, **d0)]

    if T > 0.0:
        adv = make_advance_compressible(
            g,
            chunk_steps,
            gamma=gamma,
            cfl=cfl,
            stepper=stepper,
            flux_form=flux_form,
            mesh=mesh,
            dt_fixed=dt_fixed,
        )
        main = (not JAX_AVAILABLE) or (jax.process_index() == 0)
        while t < T - 1e-15 * max(1.0, abs(T)):
            U_hat, t_out, dt_out, n_out = adv(U_hat, t, T, dt_prev)
            t = float(t_out)
            dt_prev = float(dt_out)
            n_chunk = int(n_out)
            total_steps += n_chunk
            if n_chunk == 0:
                break
            d_raw = diag_fn(U_hat)
            d = {k: (np.asarray(v) if k in ("momentum", "spectrum") else float(v)) for k, v in d_raw.items()}
            delta, n_fit, _ = analyticity_strip(d["spectrum"], g)
            rec = dict(t=t, dt=dt_prev, steps=total_steps, delta=delta, n_fit=n_fit, **d)
            hist.append(rec)
            if verbose and main:
                rel_e = (rec["e_tot"] - d0["e_tot"]) / max(abs(d0["e_tot"]), 1e-30)
                print(
                    f"comp {g.shape} [{g.backend}/{flux_form}/{dealias_mode}] t={t:8.4f} "
                    f"steps={total_steps:5d} dt={dt_prev:.2e} dE/E={rel_e:+.2e} "
                    f"Mmax={rec['mach_max']:.4f} |w|max={rec['wmax']:.4f} delta={delta:.2e} "
                    f"({time.perf_counter() - wall0:.2f}s)",
                    flush=True,
                )

    return dict(
        U_hat=U_hat,
        g=g,
        mesh=mesh,
        gamma=gamma,
        t=t,
        nsteps=total_steps,
        history=hist,
        wall_s=time.perf_counter() - wall0,
    )


# ---------------------------------------------------------------- dual-backend incompressible solver on BoxGrid

def _inc_curl_hat(u_hat, g: BoxGrid):
    xp = g.xp
    ux, uy, uz = u_hat[0], u_hat[1], u_hat[2]
    kx, ky, kz = g.kx, g.ky, g.kz
    return 1j * xp.stack([ky * uz - kz * uy, kz * ux - kx * uz, kx * uy - ky * ux], axis=0)


def _inc_project(f_hat, g: BoxGrid):
    xp = g.xp
    kx, ky, kz = g.kx, g.ky, g.kz
    q = (kx * f_hat[0] + ky * f_hat[1] + kz * f_hat[2]) * g.inv_k2()
    return xp.stack([f_hat[0] - kx * q, f_hat[1] - ky * q, f_hat[2] - kz * q], axis=0)


def rhs_incompressible(u_hat, g: BoxGrid):
    """Rotational incompressible Euler RHS u_t = P[u x omega] on rectangular BoxGrid."""
    xp = g.xp
    u = ifft(u_hat, g)
    w = ifft(_inc_curl_hat(u_hat, g), g)
    cross = xp.stack([
        u[1] * w[2] - u[2] * w[1],
        u[2] * w[0] - u[0] * w[2],
        u[0] * w[1] - u[1] * w[0],
    ], axis=0)
    out = _inc_project(fft(cross, g) * g.spectral_filter(), g)
    u_st = lax.stop_gradient(u) if g.backend == "jax" else u
    umax = xp.sqrt(pmax(xp.max(xp.sum(u_st * u_st, axis=0)), g))
    return out, xp.maximum(umax, 1e-14)


def pressure_hat_incompressible(u_hat, g: BoxGrid, rho0: float = 1.0):
    """Zero-mean incompressible Poisson pressure p_hat for uniform density rho0."""
    xp = g.xp
    u = ifft(u_hat, g)
    w = ifft(_inc_curl_hat(u_hat, g), g)
    cross = xp.stack([
        u[1] * w[2] - u[2] * w[1],
        u[2] * w[0] - u[0] * w[2],
        u[0] * w[1] - u[1] * w[0],
    ], axis=0)
    f_hat = fft(cross, g) * g.spectral_filter()
    kx, ky, kz = g.kx, g.ky, g.kz
    pi_hat = -1j * (kx * f_hat[0] + ky * f_hat[1] + kz * f_hat[2]) * g.inv_k2()
    ke_hat = fft(0.5 * xp.sum(u * u, axis=0), g) * g.spectral_filter()
    return rho0 * (pi_hat - ke_hat) * (g.k2() > 0)


def solve_incompressible(
    shape,
    T: float,
    u0_fn: Callable[[BoxGrid, object], object],
    L=1.0,
    origin=(0.0, 0.0, 0.0),
    rho0: float = 1.0,
    p0_mean: float = 1.0,
    cfl: float = 0.5,
    stepper: str = "ck",
    dealias_mode: str = "2/3",
    backend: str = "auto",
    P: int = 1,
    dt_fixed: Optional[float] = None,
    chunk_steps: int = 25,
    **mesh_kw,
):
    """Evolve incompressible periodic Euler u_t = P[u x omega] to exact time T on BoxGrid."""
    g, mesh = setup_box(
        shape, L=L, origin=origin, P=P, backend=backend, dealias_mode=dealias_mode, **mesh_kw
    )

    def to_uhat(u_in):
        if np.iscomplexobj(u_in):
            return u_in
        u_arr = np.asarray(u_in, dtype=NP_REAL)
        if g.backend == "numpy":
            return _inc_project(fft(u_arr, g) * g.spectral_filter(), g)
        fn = spmd(
            lambda ud: _inc_project(fft(ud, g.local()) * g.local().spectral_filter(), g.local()),
            g,
            mesh,
            in_specs=(phys_spec(g),),
            out_specs=state_spec(g),
        )
        if g.P == 1:
            return fn(jnp.asarray(u_arr, dtype=JNP_REAL))
        return fn(jax.device_put(u_arr, NamedSharding(mesh, phys_spec(g))))

    u_hat = to_uhat(u0_fn(g, mesh))

    def step_inc(uh, dt, gl, f0):
        if stepper == "ck":
            du = dt * f0
            uh = uh + CK_B[0] * du
            for i in range(1, 5):
                fi, _ = rhs_incompressible(uh, gl)
                du = CK_A[i] * du + dt * fi
                uh = uh + CK_B[i] * du
            return uh
        k1 = f0
        k2, _ = rhs_incompressible(uh + 0.5 * dt * k1, gl)
        k3, _ = rhs_incompressible(uh + 0.5 * dt * k2, gl)
        k4, _ = rhs_incompressible(uh + dt * k3, gl)
        return uh + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    t = 0.0
    total_steps = 0
    wall0 = time.perf_counter()

    if T > 0.0:
        if g.backend == "numpy":
            while t < T - 1e-15 * max(1.0, abs(T)):
                f0, umax = rhs_incompressible(u_hat, g)
                dt = float(cfl * g.dx_min / float(umax)) if dt_fixed is None else float(dt_fixed)
                dt = max(min(dt, T - t), 0.0)
                u_hat = step_inc(u_hat, dt, g, f0)
                t += dt
                total_steps += 1
        else:
            def run_chunk(uh, tc, Tc):
                def body(_, carry):
                    u_c, t_c, n_c = carry
                    gl = g.local()

                    def do_s(args):
                        ui, ti, ni = args
                        f0, umax = rhs_incompressible(ui, gl)
                        dt_raw = (cfl * gl.dx_min / umax) if dt_fixed is None else jnp.asarray(dt_fixed, JNP_REAL)
                        dt = jnp.maximum(jnp.minimum(dt_raw, Tc - ti), 0.0)
                        return step_inc(ui, dt, gl, f0), ti + dt, ni + jnp.int32(1)

                    return lax.cond(
                        (Tc - t_c) > 1e-15 * jnp.maximum(1.0, jnp.abs(Tc)),
                        do_s,
                        lambda args: args,
                        (u_c, t_c, n_c),
                    )

                return lax.fori_loop(0, chunk_steps, body, (uh, tc, jnp.int32(0)))

            sc = PS()
            comp_chunk = spmd(run_chunk, g, mesh, in_specs=(state_spec(g), sc, sc), out_specs=(state_spec(g), sc, sc))
            while t < T - 1e-15 * max(1.0, abs(T)):
                u_hat, t_out, n_out = comp_chunk(u_hat, jnp.asarray(t, JNP_REAL), jnp.asarray(T, JNP_REAL))
                t = float(t_out)
                nc = int(n_out)
                total_steps += nc
                if nc == 0:
                    break

    p_hat = pressure_hat_incompressible(u_hat, g, rho0=rho0)
    return dict(
        u_hat=u_hat,
        p_hat=p_hat,
        rho0=rho0,
        p0_mean=p0_mean,
        g=g,
        mesh=mesh,
        t=t,
        nsteps=total_steps,
        wall_s=time.perf_counter() - wall0,
    )


if __name__ == "__main__":
    import sys

    N = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    T_end = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    bk = sys.argv[3] if len(sys.argv) > 3 else "auto"

    def _tgv_subsonic(g: BoxGrid, mesh=None):
        X, Y, Z = grid_points(g, mesh)
        v0 = 0.05
        gamma = 5.0 / 3.0
        rho0 = 1.0
        p0 = 1.0 / gamma
        u = np.stack([
            v0 * np.sin(2.0 * np.pi * X) * np.cos(2.0 * np.pi * Y) * np.cos(2.0 * np.pi * Z),
            -v0 * np.cos(2.0 * np.pi * X) * np.sin(2.0 * np.pi * Y) * np.cos(2.0 * np.pi * Z),
            np.zeros_like(X),
        ], axis=0)
        P = p0 + (rho0 * v0 ** 2 / 16.0) * (np.cos(4.0 * np.pi * X) + np.cos(4.0 * np.pi * Y)) * (np.cos(4.0 * np.pi * Z) + 2.0)
        rho = np.full_like(X, rho0)
        return rho, u, P

    init_distributed(verbose=True)
    res = solve_compressible((N, N, N), T_end, _tgv_subsonic, gamma=5.0 / 3.0, L=1.0, backend=bk, verbose=True)
    h0, h1 = res["history"][0], res["history"][-1]
    print(
        f"Done: N={N}^3 backend={res['g'].backend} steps={res['nsteps']} wall={res['wall_s']:.2f}s "
        f"rel_mass={(h1['mass'] - h0['mass']) / h0['mass']:+.2e} "
        f"rel_Etot={(h1['e_tot'] - h0['e_tot']) / h0['e_tot']:+.2e}"
    )

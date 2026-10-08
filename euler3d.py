"""Incompressible Euler, pseudo-spectral, periodic box [0, L)^3 (or [0, L)^2).

Rotational form:  u_t = P[ u x omega ],  omega = curl u,
P = Leray projector (I - k k^T / k^2), pressure eliminated.
2/3-rule dealiasing (cube truncation |k_i| < N_i/3), low-storage RK4
(Carpenter-Kennedy 5-stage 2N) or classical RK4, adaptive dt from CFL.

Semi-discrete energy is conserved exactly by this discretisation
(u . (u x omega) = 0 pointwise on the grid, and P is self-adjoint), so any
energy drift you see is time-stepping error.

State is the real-FFT of velocity, halved (real) axis = z, Nyquist kz plane
dropped (it is always zero after 2/3 dealiasing, and dropping it makes the kz
axis divide evenly across shards):
    u_hat.shape == (3, Nx, Ny, Kz),   Kz = Nz//2  (1 for 2D)      (global)
2D: shape = (N, N, 1) with w = 0, flow in the (x, y) plane.

Multi-device, following LUNA (jax-hydro: utils/distributed.py,
utils/halo_exchange_shardmap.py, setup/distributed_setup.py): a 2D device
mesh ("x", "y") from mesh_utils.create_device_mesh with LUNA's decomposition
heuristic (slab for P <= 16, n_x x n_y block above; LUNA's 3D block has no
spectral analogue because an FFT needs one axis fully local), the step body
written as a single-shard program under shard_map, P(None, "x", "y", ...)
specs for fields and P() for scalars, psum/pmax over both mesh axes for the
global reductions, jax.distributed.initialize from SLURM variables, and
per-process local initial conditions assembled with
make_array_from_single_device_arrays. The spectral analogue of LUNA's
ppermute halo is the pencil transpose (the slab is the n_y = 1 case):
    physical : sharded (x, y), z local        local (3, Nx/nx, Ny/ny, Nz)
    forward  : rfft z -> all_to_all over "y" (y <-> kz) -> fft y
               -> all_to_all over "x" (x <-> ky) -> fft x
    spectral : sharded (ky, kz)               local (3, Nx, Ny/nx, Kz/ny)
    inverse  : the reverse.
Divisibility: Nx % nx, Ny % nx, Ny % ny, Kz % ny must all be 0.

Everything that touches the fields runs inside jit; the driver only syncs
once per `log_every` steps. Works unchanged on GPU (install jax[cuda]).
Set EULER_X64=0 for float32 (consumer GPUs), default is float64.
Simulate P CPU devices for testing with XLA_FLAGS=--xla_force_host_platform_device_count=P.
"""
import os
import time
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import mesh_utils
from jax.sharding import Mesh, NamedSharding, PartitionSpec as PS

try:
    from jax import shard_map                      # jax >= 0.5
except ImportError:                                # jax 0.4.x
    from jax.experimental.shard_map import shard_map

jax.config.update("jax_enable_x64", os.environ.get("EULER_X64", "1") == "1")
REAL = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
CPLX = jnp.complex128 if jax.config.jax_enable_x64 else jnp.complex64

AX, AY = "x", "y"                # mesh axis names (LUNA convention)
AXES = (AX, AY)


# ---------------------------------------------------------------- grid

@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Grid:
    """Pytree: 1D wavevectors are children (live on device), sizes are static.

    ky, kz are the *global* vectors on the host object; inside a shard_map body
    call g.local() to get the shard's slices (a no-op for a single device).
    """
    shape: tuple            # global (Nx, Ny, Nz), Nz = 1 for 2D
    L: float
    mesh_shape: tuple       # (nx, ny) shards along the two mesh axes
    kx: jnp.ndarray         # (Nx, 1, 1)
    ky: jnp.ndarray         # (1, Ny, 1) global   or (1, Ny/nx, 1) local
    kz: jnp.ndarray         # (1, 1, Kz) global   or (1, 1, Kz/ny) local

    @classmethod
    def make(cls, shape, L=2 * np.pi, mesh_shape=(1, 1)):
        if isinstance(shape, int):
            shape = (shape, shape, shape)
        Nx, Ny, Nz = (int(n) for n in shape)
        nx, ny = (int(n) for n in mesh_shape)
        Kz = Nz // 2 if Nz > 1 else 1
        assert Nx % nx == 0 and Ny % nx == 0 and Ny % ny == 0 and Kz % ny == 0, \
            f"shape {shape} not divisible by mesh {mesh_shape} (need Nx%nx, Ny%nx, Ny%ny, (Nz/2)%ny == 0)"
        f = 2 * np.pi / L
        kx = (f * np.fft.fftfreq(Nx, d=1.0 / Nx)).reshape(-1, 1, 1)
        ky = (f * np.fft.fftfreq(Ny, d=1.0 / Ny)).reshape(1, -1, 1)
        kz = (f * np.fft.rfftfreq(Nz, d=1.0 / Nz))[:Kz].reshape(1, 1, -1)
        return cls((Nx, Ny, Nz), float(L), (nx, ny),
                   jnp.asarray(kx, REAL), jnp.asarray(ky, REAL), jnp.asarray(kz, REAL))

    def tree_flatten(self):
        return (self.kx, self.ky, self.kz), (self.shape, self.L, self.mesh_shape)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*aux, *children)

    def local(self):
        """Grid with this shard's ky, kz slices. Call only inside the shard_map body."""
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

    # --- static, derived ---
    @property
    def P(self):
        return self.mesh_shape[0] * self.mesh_shape[1]

    @property
    def Kz(self):
        return self.shape[2] // 2 if self.shape[2] > 1 else 1

    @property
    def ndim(self):
        return sum(n > 1 for n in self.shape)

    @property
    def npts(self):
        return int(np.prod(self.shape))

    @property
    def volume(self):
        return self.L ** self.ndim

    @property
    def dx(self):
        return self.L / max(self.shape)

    @property
    def kcut(self):
        return 2 * np.pi / self.L * (max(self.shape) / 3.0)

    @property
    def nshell(self):
        return int(np.ceil(np.sqrt(3) * max(self.shape) / 3.0)) + 2

    @property
    def hat_shape(self):
        """Local spectral shape (global for a single device)."""
        return (self.shape[0], self.shape[1] // self.mesh_shape[0], self.Kz // self.mesh_shape[1])

    @property
    def phys_shape(self):
        """Local physical shape."""
        return (self.shape[0] // self.mesh_shape[0], self.shape[1] // self.mesh_shape[1], self.shape[2])

    # --- device-side, built by broadcasting ---
    def kvec(self):
        z = jnp.zeros(self.hat_shape, REAL)
        return jnp.stack([self.kx + z, self.ky + z, self.kz + z])

    def k2(self):
        return self.kx ** 2 + self.ky ** 2 + self.kz ** 2

    def inv_k2(self):
        k2 = self.k2()
        return jnp.where(k2 == 0, 0.0, 1.0 / jnp.where(k2 == 0, 1.0, k2))

    def dealias(self):
        f = 2 * np.pi / self.L
        cx, cy, cz = (f * n / 3.0 for n in self.shape)
        return (jnp.abs(self.kx) < cx) & (jnp.abs(self.ky) < cy) & (jnp.abs(self.kz) < cz)

    def hermitian_weight(self):
        """Multiplicity of each stored rfft mode in the full spectrum (1 on the kz=0 plane, else 2)."""
        return jnp.where(self.kz == 0, 1.0, 2.0).astype(REAL) + jnp.zeros(self.hat_shape, REAL)

    def shell(self):
        return jnp.rint(jnp.sqrt(self.k2()) * self.L / (2 * np.pi)).astype(jnp.int32)


# ---------------------------------------------------------------- device mesh / sharding (LUNA conventions)

def init_distributed(verbose=True):
    """Multi-process bootstrap, mirroring LUNA's initialize_jax_distributed.

    Uses SLURM_NTASKS / SLURM_PROCID / JAX_COORDINATOR_ADDRESS; pins one local
    GPU per task from SLURM_LOCALID when every task can see all node GPUs.
    Harmless in a single process. Returns (process_index, process_count).
    """
    ntasks = int(os.environ.get("SLURM_NTASKS", 1))
    if ntasks > 1 and os.environ.get("JAX_COORDINATOR_ADDRESS"):
        # XLA's sharded GPU autotuning makes every process rendezvous during compilation;
        # with the shared per-fusion autotune cache the ranks desynchronise and the compile
        # deadlocks (seen on viper MI300A/ROCm 7.2, jax 0.10: every multi-process run hung in
        # the first advance chunk, single-process runs were fine). Must be set before the
        # backend initialises, which is why it lives here and not in the submit script only.
        flag = "--xla_gpu_shard_autotuning=false"
        if flag not in os.environ.get("XLA_FLAGS", ""):
            os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + flag).strip()
        kw = dict(coordinator_address=os.environ["JAX_COORDINATOR_ADDRESS"],
                  num_processes=ntasks, process_id=int(os.environ.get("SLURM_PROCID", 0)))
        localid = os.environ.get("SLURM_LOCALID")
        visible = (os.environ.get("ROCR_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
                   or os.environ.get("HIP_VISIBLE_DEVICES"))
        if localid is not None and not (visible is not None and len([v for v in visible.split(",") if v]) <= 1):
            kw["local_device_ids"] = [int(localid)]
        jax.distributed.initialize(**kw)
    jax.config.update("jax_compilation_cache_dir",
                      os.environ.get("EULER_XLA_CACHE_DIR", os.path.expanduser("~/.jax_cache")))
    if verbose and jax.process_index() == 0:
        print(f"backend={jax.default_backend()} devices={len(jax.devices())} "
              f"processes={jax.process_count()} dtype={REAL.__name__}", flush=True)
    return jax.process_index(), jax.process_count()


def decompose(n_devices, decomposition="auto", mesh_shape=None):
    """LUNA's create_device_mesh heuristic for 3D, reduced to the spectral (pencil) case.

    'slab'   -> (P, 1)                  two neighbours, one transpose, P <= N
    'block'  -> (nx, ny), nx ~ sqrt(P)  (LUNA's 2D/3D block; the pencil, P <= N^2)
    'auto'   -> slab for P <= 16, block above (LUNA's thresholds)
    mesh_shape overrides everything (AthenaK-style explicit per-axis count).
    """
    if mesh_shape is not None:
        nx, ny = (int(n) for n in mesh_shape)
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


def make_mesh(mesh_shape):
    nx, ny = mesh_shape
    devs = mesh_utils.create_device_mesh((nx, ny), devices=jax.devices()[:nx * ny])
    return Mesh(devs, AXES)


def mesh_position(mesh):
    """(ix, iy) of this process's device in the mesh (one device per process); (0, 0) single-process."""
    if jax.process_count() == 1:
        return 0, 0
    pid = jax.process_index()
    for ix in range(mesh.devices.shape[0]):
        for iy in range(mesh.devices.shape[1]):
            if mesh.devices[ix, iy].process_index == pid:
                return ix, iy
    raise RuntimeError("this process owns no device in the mesh")


def local_slices(g, mesh=None):
    """(x_slice, y_slice) of the physical block an initial-condition function should build here.

    Whole grid in a single process (the global array is sharded with device_put),
    this process's block in multi-process runs (LUNA's compute_local_slice).
    """
    if g.P == 1 or jax.process_count() == 1:
        return slice(None), slice(None)
    ix, iy = mesh_position(mesh)
    bx, by = g.shape[0] // g.mesh_shape[0], g.shape[1] // g.mesh_shape[1]
    return slice(ix * bx, (ix + 1) * bx), slice(iy * by, (iy + 1) * by)


def state_spec(g):
    """PartitionSpec of the global spectral state (3, Nx, Ny, Kz): sharded along (ky, kz)."""
    return PS(None, None, AX, AY) if g.P > 1 else PS()


def phys_spec(g):
    """PartitionSpec of a global physical-space field (3, Nx, Ny, Nz): blocks in (x, y)."""
    return PS(None, AX, AY, None) if g.P > 1 else PS()


import inspect as _inspect
# jax <= 0.5's shard_map replication checker raises a false positive on all_to_all under jvp
# (enforce_odd inside a differentiated sharded scan); check_rep=False skips that static check.
# Numerics are unaffected and independently verified by test_sharded (sharded == single device
# to roundoff). Guarded so it is a no-op on jaxlibs whose shard_map lacks the argument.
_SHMAP_CHECK_REP = "check_rep" in _inspect.signature(shard_map).parameters


def spmd(fn, g, mesh, in_specs, out_specs):
    """jit(fn) for one device, jit(shard_map(fn)) for P > 1. fn must call g.local() itself."""
    if g.P == 1:
        return jax.jit(fn)
    kw = {"check_rep": False} if _SHMAP_CHECK_REP else {}
    return jax.jit(shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, **kw))


def psum(x, g):
    return lax.psum(x, AXES) if g.P > 1 else x


def pmax(x, g):
    return lax.pmax(x, AXES) if g.P > 1 else x


# ---------------------------------------------------------------- transforms (per shard, pencil)

def fft(f, g):
    """Local physical (..., Nx/nx, Ny/ny, Nz) -> local spectral (..., Nx, Ny/nx, Kz/ny)."""
    nx, ny = g.mesh_shape
    if nx * ny == 1:                                               # fused transform on one device
        return jnp.fft.rfftn(f, axes=(-3, -2, -1))[..., :g.Kz]
    nd = f.ndim
    fh = jnp.fft.rfft(f, axis=-1)[..., :g.Kz]                     # drop the Nyquist kz plane
    if ny > 1:
        fh = lax.all_to_all(fh, AY, split_axis=nd - 1, concat_axis=nd - 2, tiled=True)   # y <-> kz
    fh = jnp.fft.fft(fh, axis=-2)
    if nx > 1:
        fh = lax.all_to_all(fh, AX, split_axis=nd - 2, concat_axis=nd - 3, tiled=True)   # x <-> ky
    return jnp.fft.fft(fh, axis=-3)


def ifft(fh, g):
    """Local spectral (..., Nx, Ny/nx, Kz/ny) -> local physical (..., Nx/nx, Ny/ny, Nz)."""
    nx, ny = g.mesh_shape
    Nz = g.shape[2]
    nd = fh.ndim
    if nx * ny == 1:
        if Nz > 1:
            fh = jnp.pad(fh, [(0, 0)] * (nd - 1) + [(0, Nz // 2 + 1 - g.Kz)])
        return jnp.fft.irfftn(fh, s=g.shape, axes=(-3, -2, -1))
    f = jnp.fft.ifft(fh, axis=-3)
    if nx > 1:
        f = lax.all_to_all(f, AX, split_axis=nd - 3, concat_axis=nd - 2, tiled=True)     # ky <-> x
    f = jnp.fft.ifft(f, axis=-2)
    if ny > 1:
        f = lax.all_to_all(f, AY, split_axis=nd - 2, concat_axis=nd - 1, tiled=True)     # kz <-> y
    if Nz > 1:                                                     # restore the (zero) Nyquist plane
        pad = [(0, 0)] * (nd - 1) + [(0, Nz // 2 + 1 - g.Kz)]
        f = jnp.pad(f, pad)
    return jnp.fft.irfft(f, n=Nz, axis=-1)


def at_origin(f_hat, g):
    """Exact point value f(0) = (1/N) sum_k f_hat(k), using Hermitian symmetry of the rfft."""
    return psum(jnp.sum(jnp.real(f_hat) * g.hermitian_weight()), g) / g.npts


def curl_hat(u_hat, g):
    ux, uy, uz = u_hat
    kx, ky, kz = g.kx, g.ky, g.kz
    return 1j * jnp.stack([ky * uz - kz * uy, kz * ux - kx * uz, kx * uy - ky * ux])


def project(f_hat, g):
    """Leray projection: remove the gradient part."""
    kx, ky, kz = g.kx, g.ky, g.kz
    q = (kx * f_hat[0] + ky * f_hat[1] + kz * f_hat[2]) * g.inv_k2()
    return jnp.stack([f_hat[0] - kx * q, f_hat[1] - ky * q, f_hat[2] - kz * q])


def enforce_odd(u_hat):
    """Project onto fields odd under x -> -x (with reality: purely imaginary coefficients).

    Oddness is preserved by Euler exactly; this removes roundoff drift so the
    origin stays a stagnation point to machine precision (needed for the packet runs).
    """
    return 1j * jnp.imag(u_hat)


def lamb_hat(u, w, g):
    return project(fft(jnp.cross(u, w, axis=0), g) * g.dealias(), g)


def _add(out, u_hat, g, f_hat, nu):
    """Add the force and the viscous term -nu k^2 u_hat (exact in spectral space: nothing to dealias)."""
    if f_hat is not None:
        out = out + f_hat
    return out if nu == 0.0 else out - nu * g.k2() * u_hat


def rhs(u_hat, g, f_hat=None, nu=0.0):
    """u_t = P[u x omega] (+ f) (- nu k^2 u). A force must already be projected and dealiased in the state
    layout: build it with make_force (host field) or steady_force (freeze a given state)."""
    u = ifft(u_hat, g)
    w = ifft(curl_hat(u_hat, g), g)
    return _add(lamb_hat(u, w, g), u_hat, g, f_hat, nu)


def rhs_with_max(u_hat, g, f_hat=None, nu=0.0):
    """rhs plus global max|u|, max|omega| from the same physical-space fields."""
    u = ifft(u_hat, g)
    w = ifft(curl_hat(u_hat, g), g)
    # the maxima are diagnostics (dt, BKM, CFL guard): cut them out of the autodiff graph
    # *before* the collective, since pmax has no differentiation rule
    umax = jnp.sqrt(pmax(jnp.max(jnp.sum(lax.stop_gradient(u) ** 2, axis=0)), g))
    wmax = jnp.sqrt(pmax(jnp.max(jnp.sum(lax.stop_gradient(w) ** 2, axis=0)), g))
    return _add(lamb_hat(u, w, g), u_hat, g, f_hat, nu), umax, wmax


# ---------------------------------------------------------------- forcing

def steady_force(u_hat, g, mesh=None):
    """The static force that makes u_hat an exact steady state of the forced equation: f = -P[u x omega].

    A packet riding on this "frozen" parent sees genuinely constant shear, which is the
    constant-M idealisation of the modulation ODEs with the parent's self-evolution removed.
    """
    return spmd(lambda uh: -rhs(uh, g.local()), g, mesh, in_specs=(state_spec(g),), out_specs=state_spec(g))(u_hat)


def make_force(f, g, mesh=None, odd=False):
    """Host physical force (global array, or this process's block) -> projected, dealiased spectral force."""
    proj = spmd(lambda fh: project(fh, g.local()), g, mesh, in_specs=(state_spec(g),), out_specs=state_spec(g))
    return proj(to_hat(f, g, mesh, odd))


def make_power_input(g, mesh=None):
    """Compiled <u, f> = integral u . f dx: the energy input rate, dE/dt of the forced equation."""
    def fn(u_hat, f_hat):
        gl = g.local()
        return psum(jnp.sum(ifft(u_hat, gl) * ifft(f_hat, gl)), gl) / gl.npts * gl.volume
    return spmd(fn, g, mesh, in_specs=(state_spec(g), state_spec(g)), out_specs=PS())


# ---------------------------------------------------------------- time stepping

# Carpenter & Kennedy (1994) 5-stage 4th-order 2N-storage RK
# np, not jnp: a device array here would initialise the XLA backend at import
# time, which breaks jax.distributed.initialize() in multi-process runs.
CK_A = np.array([0.0,
                  -567301805773.0 / 1357537059087.0,
                  -2404267990393.0 / 2016746695238.0,
                  -3550918686646.0 / 2091501179385.0,
                  -1275806237668.0 / 842570457699.0])
CK_B = np.array([1432997174477.0 / 9575080441755.0,
                  5161836677717.0 / 13612068292357.0,
                  1720146321549.0 / 2090206949498.0,
                  3134564353537.0 / 4481467310338.0,
                  2277821191437.0 / 14882151754819.0])


def step_ck(u_hat, dt, g, f0, f_hat=None, nu=0.0):
    """Low-storage RK4. f0 = rhs(u_hat, g, f_hat, nu) already evaluated (first stage)."""
    du = dt * f0
    u_hat = u_hat + CK_B[0] * du
    for i in range(1, 5):
        du = CK_A[i] * du + dt * rhs(u_hat, g, f_hat, nu)
        u_hat = u_hat + CK_B[i] * du
    return u_hat


def step_rk4(u_hat, dt, g, f0, f_hat=None, nu=0.0):
    """Classical RK4, kept for cross-checks (needs ~2x the memory of step_ck)."""
    k1 = f0
    k2 = rhs(u_hat + 0.5 * dt * k1, g, f_hat, nu)
    k3 = rhs(u_hat + 0.5 * dt * k2, g, f_hat, nu)
    k4 = rhs(u_hat + dt * k3, g, f_hat, nu)
    return u_hat + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


STEPPERS = {"ck": step_ck, "rk4": step_rk4}


def grad_at_origin_local(u_hat, g):
    k = g.kvec()
    gh = 1j * k[None, :] * u_hat[:, None]
    return jax.vmap(jax.vmap(lambda f: at_origin(f, g)))(gh)


def make_advance(g, nsteps, cfl=0.5, stepper="ck", mesh=None, dt_fixed=None, odd=False,
                 record_origin=False, forced=False, nu=0.0):
    """Compile a function advancing `nsteps` steps entirely on device.

    dt = cfl * dx / max|u| (or dt_fixed), capped so t never exceeds T. For the
    2/3-dealiased spectral operator the RK4 stability bound is
    cfl < 2.83 / (sqrt(3) * 2pi/3) ~ 0.78. With viscosity nu > 0 the step is also
    capped at 2.5 / (nu k^2_max), inside RK4's real-axis bound 2.78. The BKM integral of max|omega| is
    accumulated with the trapezoidal rule. With record_origin the velocity
    gradient at the origin is stored at the start of every step. With forced
    a static spectral force (make_force / steady_force, sharded like the state)
    is the last argument of advance and is added to the rhs at every stage.

    Returns advance(u_hat, t, T, bkm, wmax_prev, dt_prev[, f_hat]) -> same tuple
    (+ (times, grads) if record_origin).
    """
    step = STEPPERS[stepper]
    nu = float(nu)
    k2max = sum((2 * np.pi / g.L * n / 3.0) ** 2 for n in g.shape)    # largest |k|^2 the 2/3 rule keeps
    dt_visc = 2.5 / (nu * k2max) if nu > 0 else np.inf

    def run_loop(u_hat, f_hat, t, T, bkm, wmax_prev, dt_prev, rec_t, rec_g):
        def body(i, carry):
            u_hat, t, T, bkm, wmax_prev, dt_prev, rec_t, rec_g = carry
            gl = g.local()
            f0, umax, wmax = rhs_with_max(u_hat, gl, f_hat, nu)
            bkm = bkm + 0.5 * dt_prev * (wmax_prev + wmax)
            if record_origin:
                rec_t = rec_t.at[i].set(t)
                rec_g = rec_g.at[i].set(grad_at_origin_local(u_hat, gl))
            dt = cfl * gl.dx / umax if dt_fixed is None else jnp.asarray(dt_fixed, REAL)
            if nu > 0 and dt_fixed is None:
                dt = jnp.minimum(dt, dt_visc)
            dt = jnp.maximum(jnp.minimum(dt, T - t), 0.0)
            u_new = step(u_hat, dt, gl, f0, f_hat, nu)
            if odd:
                u_new = enforce_odd(u_new)
            return (u_new, t + dt, T, bkm, wmax, dt, rec_t, rec_g)

        out = lax.fori_loop(0, nsteps, body, (u_hat, t, T, bkm, wmax_prev, dt_prev, rec_t, rec_g))
        return out if record_origin else out[:6]

    sc = PS()
    n_out = 8 if record_origin else 6
    if forced:
        advance_inner = run_loop
        in_specs = (state_spec(g), state_spec(g)) + (sc,) * 7
    else:
        def advance_inner(u_hat, *rest):
            return run_loop(u_hat, None, *rest)
        in_specs = (state_spec(g),) + (sc,) * 7
    inner = spmd(advance_inner, g, mesh, in_specs=in_specs, out_specs=(state_spec(g),) + (sc,) * (n_out - 1))

    def advance(u_hat, t, T, bkm, wmax_prev, dt_prev, f_hat=None):
        # recorder buffers enter as replicated inputs (keeps shard_map's replication typing consistent)
        rec = (jnp.zeros(nsteps, REAL), jnp.zeros((nsteps, 3, 3), REAL))
        if forced:
            if f_hat is None:
                raise ValueError("make_advance(forced=True): advance needs the force f_hat as its last argument")
            return inner(u_hat, f_hat, t, T, bkm, wmax_prev, dt_prev, *rec)
        return inner(u_hat, t, T, bkm, wmax_prev, dt_prev, *rec)

    return advance


# ---------------------------------------------------------------- pressure

def pressure_hat(u_hat, g):
    """p_hat from the momentum equation: grad(p + |u|^2/2) = (I - P)(u x omega)."""
    u = ifft(u_hat, g)
    w = ifft(curl_hat(u_hat, g), g)
    f_hat = fft(jnp.cross(u, w, axis=0), g) * g.dealias()
    kx, ky, kz = g.kx, g.ky, g.kz
    pi_hat = -1j * (kx * f_hat[0] + ky * f_hat[1] + kz * f_hat[2]) * g.inv_k2()
    ke_hat = fft(0.5 * jnp.sum(u ** 2, axis=0), g) * g.dealias()
    p_hat = pi_hat - ke_hat
    return p_hat * (g.k2() > 0)          # zero mean


def pressure_hat_poisson(u_hat, g):
    """Cross-check: -Lap p = d_i u_j d_j u_i solved directly."""
    k = g.kvec()
    grads = ifft(1j * k[None, :] * u_hat[:, None], g)          # (i, j) = d_j u_i
    src = jnp.einsum("ij...,ji...->...", grads, grads)
    src_hat = fft(src, g) * g.dealias()
    return src_hat * g.inv_k2()


# ---------------------------------------------------------------- diagnostics

def make_origin_diagnostics(g, mesh=None):
    """Compiled (grad u(0), Hessian p(0)) for the given layout."""
    def fn(u_hat):
        gl = g.local()
        G = grad_at_origin_local(u_hat, gl)
        p_hat = pressure_hat(u_hat, gl)
        k = gl.kvec()
        hh = -k[:, None] * k[None, :] * p_hat
        H = jax.vmap(jax.vmap(lambda f: at_origin(f, gl)))(hh)
        return G, H
    return spmd(fn, g, mesh, in_specs=(state_spec(g),), out_specs=(PS(), PS()))


def make_origin_curvature(g, mesh=None):
    """Compiled third velocity gradient at the origin, D[c, a, b, d] = d_a d_b d_d u_c (0).

    For odd flows the second gradient vanishes at the origin, so this is the leading
    measure of how fast the shear grad u varies around the fixed point: the length
    L_par = sqrt(|grad u(0)| / |D|) is the scale over which the shear is uniform, and
    K|m| L_par is the WKB parameter of a packet of local wavenumber K m riding on it.
    """
    def fn(u_hat):
        gl = g.local()
        k = gl.kvec()
        dh = (-1j * k[None, :, None, None] * k[None, None, :, None] * k[None, None, None, :]
              * u_hat[:, None, None, None])
        return jax.vmap(jax.vmap(jax.vmap(jax.vmap(lambda f: at_origin(f, gl)))))(dh)
    return spmd(fn, g, mesh, in_specs=(state_spec(g),), out_specs=PS())


def make_diagnostics(g, mesh=None):
    def fn(u_hat):
        gl = g.local()
        u = ifft(u_hat, gl)
        w = ifft(curl_hat(u_hat, gl), gl)
        N = gl.npts
        energy = 0.5 * psum(jnp.sum(u ** 2), gl) / N * gl.volume
        enstrophy = 0.5 * psum(jnp.sum(w ** 2), gl) / N * gl.volume
        umax = jnp.sqrt(pmax(jnp.max(jnp.sum(u ** 2, axis=0)), gl))
        wmax = jnp.sqrt(pmax(jnp.max(jnp.sum(w ** 2, axis=0)), gl))
        e_k = 0.5 * jnp.sum(jnp.abs(u_hat) ** 2, axis=0) * gl.hermitian_weight() / N ** 2 * gl.volume
        spec = psum(jnp.zeros(gl.nshell).at[gl.shell()].add(e_k, mode="drop"), gl)
        div = pmax(jnp.max(jnp.abs(gl.kx * u_hat[0] + gl.ky * u_hat[1] + gl.kz * u_hat[2])), gl)
        return dict(energy=energy, enstrophy=enstrophy, umax=umax, wmax=wmax,
                    spectrum=spec, div=div, gradient=grad_at_origin_local(u_hat, gl))
    return spmd(fn, g, mesh, in_specs=(state_spec(g),), out_specs=PS())


def analyticity_strip(spec, g, kmin=2, floor=1e-26):
    """Fit E(k) = C k^-n exp(-2 delta k) over the resolved exponential tail.

    Returns (delta, n, npoints). The run is trustworthy while delta >= 2*dx
    (Brachet et al.). NaN if fewer than 4 usable shells.
    """
    spec = np.asarray(spec)
    kmax = int(np.floor(g.kcut * g.L / (2 * np.pi)))       # complete shells only
    k = np.arange(len(spec))
    ok = (k >= kmin) & (k <= kmax) & (spec > floor * spec.max())
    if ok.sum() < 4:
        return np.nan, np.nan, int(ok.sum())
    kk, ee = k[ok].astype(float), np.log(spec[ok])
    A = np.stack([np.ones_like(kk), -np.log(kk), -2 * kk], axis=1)
    c, n, delta = np.linalg.lstsq(A, ee, rcond=None)[0]
    return float(delta), float(n), int(ok.sum())


# ---------------------------------------------------------------- initial data (host side)

def grid_points(g, mesh=None, x_slice=None, y_slice=None):
    """Host coordinate arrays for the block this process must build (see local_slices)."""
    if x_slice is None:
        x_slice, y_slice = local_slices(g, mesh)
    axes = [np.arange(n) * (g.L / n) if n > 1 else np.zeros(1) for n in g.shape]
    axes[0], axes[1] = axes[0][x_slice], axes[1][y_slice]
    return np.meshgrid(*axes, indexing="ij")


def make_to_state(g, mesh=None, odd=False):
    """Compiled: sharded physical field (3, Nx, Ny, Nz) -> dealiased spectral state (on device)."""
    def fn(u):
        gl = g.local()
        u_hat = fft(u, gl) * gl.dealias()
        return enforce_odd(u_hat) if odd else u_hat
    return spmd(fn, g, mesh, in_specs=(phys_spec(g),), out_specs=state_spec(g))


def to_hat(u, g, mesh=None, odd=False):
    """Host physical array -> spectral state on the mesh.

    Single process: `u` is the global (3, Nx, Ny, Nz) array, device_put with the
    block sharding and transformed on device.  Multi-process: `u` is this
    process's block (3, Nx/nx, Ny/ny, Nz) (see local_slices), assembled with
    make_array_from_single_device_arrays exactly as LUNA's
    create_sharded_array_from_local, so no process ever holds the global field.
    """
    u = np.asarray(u, dtype=np.float64 if REAL == jnp.float64 else np.float32)
    if g.P == 1:
        return make_to_state(g, None, odd)(jnp.asarray(u))
    sharding = NamedSharding(mesh, phys_spec(g))
    if jax.process_count() > 1:
        assert u.shape[1:] == g.phys_shape, "multi-process: pass this process's local block"
        local = jax.device_put(u, jax.local_devices()[0])
        u_dev = jax.make_array_from_single_device_arrays((3,) + g.shape, sharding, [local])
    else:
        u_dev = jax.device_put(u, sharding)
    return make_to_state(g, mesh, odd)(u_dev)


def taylor_green(g, mesh=None):
    X, Y, Z = grid_points(g, mesh)
    u = np.stack([np.sin(X) * np.cos(Y) * np.cos(Z),
                  -np.cos(X) * np.sin(Y) * np.cos(Z),
                  np.zeros_like(X)])
    return to_hat(u, g, mesh)


def two_mode_2d(g, mesh=None):
    """Non-stationary 2D flow: psi = sin x sin y + 0.5 sin 2x sin y, u = (psi_y, -psi_x)."""
    X, Y, _ = grid_points(g, mesh)
    u = np.stack([np.sin(X) * np.cos(Y) + 0.5 * np.sin(2 * X) * np.cos(Y),
                  -np.cos(X) * np.sin(Y) - np.cos(2 * X) * np.sin(Y),
                  np.zeros_like(X)])
    return to_hat(u, g, mesh)


# ---------------------------------------------------------------- driver

def setup(shape, L=2 * np.pi, P=1, decomposition=None, mesh_shape=None):
    """Grid + mesh for P devices. EULER_DECOMP (auto|slab|block) and EULER_MESH ('2x4') are honoured."""
    if decomposition is None:
        decomposition = os.environ.get("EULER_DECOMP", "auto")
    if mesh_shape is None and os.environ.get("EULER_MESH"):
        mesh_shape = tuple(int(v) for v in os.environ["EULER_MESH"].lower().split("x"))
    ms = decompose(P, decomposition, mesh_shape) if P > 1 else (1, 1)
    g = Grid.make(shape, L, ms)
    mesh = make_mesh(ms) if P > 1 else None
    return g, mesh


def run(shape, T, ic=taylor_green, cfl=0.5, log_every=20, L=2 * np.pi, stepper="ck",
        P=1, odd=False, save=None, verbose=True, nu=0.0, **mesh_kw):
    g, mesh = setup(shape, L, P, **mesh_kw)
    u_hat = ic(g, mesh)
    main = jax.process_index() == 0
    verbose = verbose and main
    if verbose:
        print(f"grid {g.shape} mesh {g.mesh_shape} local physical {g.phys_shape} local spectral {g.hat_shape}")
    advance = make_advance(g, log_every, cfl, stepper, mesh, odd=odd, nu=nu)
    diagnostics = make_diagnostics(g, mesh)
    t, bkm, wmax_prev, dt_prev = 0.0, 0.0, 0.0, 0.0
    hist = []
    wall = time.time()
    while t < T:
        u_hat, t, _, bkm, wmax_prev, dt_prev = advance(u_hat, t, T, bkm, wmax_prev, dt_prev)
        t, bkm = float(t), float(bkm)
        d = diagnostics(u_hat)
        delta, n, npts = analyticity_strip(d["spectrum"], g)
        gradn = float(jnp.linalg.norm(d["gradient"]))
        rec = dict(t=t, dt=float(dt_prev), E=float(d["energy"]), Z=float(d["enstrophy"]),
                   wmax=float(d["wmax"]), bkm=bkm, delta=delta, n_fit=n, grad0=gradn, div=float(d["div"]))
        hist.append(rec)
        if verbose:
            res = "ok " if not np.isnan(delta) and delta >= 2 * g.dx else "!! "
            print(f"{'x'.join(map(str, g.shape)):>13s} {g.mesh_shape[0]}x{g.mesh_shape[1]} t={t:8.4f} "
                  f"dt={rec['dt']:.2e} E={rec['E']:.10f} Z={rec['Z']:.5f} |w|max={rec['wmax']:.4f} "
                  f"BKM={bkm:.4f} delta={delta:.3e}{res}(2dx={2 * g.dx:.2e}) |grad u(0)|={gradn:.3e} "
                  f"({time.time() - wall:.1f}s)", flush=True)
    if save and g.P == 1:
        np.save(save, np.asarray(u_hat))
    elif save:
        for sh in u_hat.addressable_shards:            # each process writes its own shard(s), as LUNA does
            iy, iz = sh.index[2].start // g.hat_shape[1], sh.index[3].start // g.hat_shape[2]
            np.save(f"{save}.shard{iy:03d}_{iz:03d}", np.asarray(sh.data))
    return hist, u_hat, g


if __name__ == "__main__":
    import sys
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    T = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
    P = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    init_distributed()
    run(N, T, P=P)

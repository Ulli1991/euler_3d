"""Is the compiled time loop differentiable end-to-end? grad of an end-time objective wrt the
initial *physical* velocity field (real array), checked against a central finite difference."""
import os, sys, time
import numpy as np, jax, jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec as PS
from euler3d import (Grid, make_mesh, spmd, fft, ifft, project, curl_hat, rhs, rhs_with_max, step_ck,
                     enforce_odd, psum, pmax, state_spec, phys_spec, taylor_green, grid_points, REAL)

def make_objective(g, mesh, nsteps, dt, checkpoint=True):
    """J(u0) = max|omega|(T) after nsteps fixed-dt CK steps from the projected, dealiased, odd u0."""
    def body(carry, _):
        u_hat = carry
        u_new = enforce_odd(step_ck(u_hat, dt, gl, rhs(u_hat, gl)))
        return u_new, None
    def fn(u0):
        global gl
        gl = g.local()
        u_hat = enforce_odd(project(fft(u0, gl) * gl.dealias(), gl))
        b = jax.checkpoint(body) if checkpoint else body
        u_hat, _ = lax.scan(b, u_hat, None, length=nsteps)
        w = ifft(curl_hat(u_hat, gl), gl)
        # smooth stand-in for max|omega|: p-norm, exact max is not differentiable
        return psum(jnp.sum(jnp.sum(w ** 2, axis=0) ** 8), gl) ** (1 / 16)
    return spmd(fn, g, mesh, in_specs=(phys_spec(g),), out_specs=PS())

def run(shape, ms, nsteps=10, dt=0.01):
    g = Grid.make(shape, mesh_shape=ms); mesh = make_mesh(ms) if g.P > 1 else None
    X, Y, Z = grid_points(g, mesh)
    u0 = np.stack([np.sin(X) * np.cos(Y) * np.cos(Z), -np.cos(X) * np.sin(Y) * np.cos(Z), np.zeros_like(X)])
    u0 = jnp.asarray(u0) if g.P == 1 else jax.device_put(u0, jax.sharding.NamedSharding(mesh, phys_spec(g)))
    J = make_objective(g, mesh, nsteps, dt)
    dJ = jax.jit(jax.grad(J))
    t0 = time.time(); j0 = float(J(u0)); tf = time.time() - t0
    t0 = time.time(); grad = dJ(u0); jax.block_until_ready(grad); tb = time.time() - t0
    t0 = time.time(); grad = dJ(u0); jax.block_until_ready(grad); tb2 = time.time() - t0
    rng = np.random.default_rng(1)
    d = rng.standard_normal(u0.shape); d /= np.linalg.norm(d)
    d = jnp.asarray(d) if g.P == 1 else jax.device_put(d, u0.sharding)
    eps = 1e-4
    fd = (float(J(u0 + eps * d)) - float(J(u0 - eps * d))) / (2 * eps)
    ad = float(jnp.sum(np.asarray(jax.device_get(grad)) * np.asarray(jax.device_get(d))))
    print(f"{shape} mesh={ms}: J={j0:.6f}  dJ.d  adjoint={ad:.8e}  finite-diff={fd:.8e}  rel err={abs(ad-fd)/abs(fd):.1e}"
          f"  |grad|={float(jnp.linalg.norm(grad)):.3e}  fwd {tf:.1f}s, grad compile+run {tb:.1f}s, grad run {tb2:.2f}s")
    return abs(ad - fd) / abs(fd)

errs = [run((32, 32, 32), (1, 1)), run((32, 32, 32), (2, 2)), run((32, 32, 32), (4, 1))]
print("ALL PASSED" if all(e < 1e-5 for e in errs) else "FAILED")

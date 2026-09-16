"""Two-constraint version: retraction hits K0, Z0 exactly; projected gradient is tangent to both;
objective gradient vs finite differences; all on one device and a 2x2 mesh."""
import numpy as np, jax, jax.numpy as jnp
from jax.sharding import NamedSharding
from euler3d import Grid, make_mesh, phys_spec, grid_points, make_diagnostics
from optimize_growth import make_objective, energy_hat, enstrophy_hat
for ms in [(1, 1), (2, 2)]:
    g = Grid.make(32, mesh_shape=ms); mesh = make_mesh(ms) if g.P > 1 else None
    X, Y, Z = grid_points(g, mesh)
    rng = np.random.default_rng(3)
    u0 = np.stack([np.sin(X) * np.cos(Y) * np.cos(Z), -np.cos(X) * np.sin(Y) * np.cos(Z), np.zeros_like(X)])
    u0 = u0 + 0.3 * rng.standard_normal(u0.shape) * np.exp(-((X-3)**2+(Y-3)**2+(Z-3)**2))   # break the symmetry a bit
    u0 = jnp.asarray(u0) if g.P == 1 else jax.device_put(u0, NamedSharding(mesh, phys_spec(g)))
    Z0, K0 = 0.5 * g.volume, 0.5 * g.volume * 0.25          # ell = 0.5 (not TG's 0.577: forces b != 0)
    J, Jtail, prep, pp = make_objective(g, mesh, nsteps=20, dt=0.01, K0=K0, Z0=Z0, n_inner=5)
    d = make_diagnostics(g, mesh)(prep(u0))
    K, Zc = float(d["energy"]), float(d["enstrophy"])
    ok_c = abs(K / K0 - 1) < 1e-10 and abs(Zc / Z0 - 1) < 1e-10
    gr = jax.jit(jax.grad(J, has_aux=True))(u0)[0]
    dvec, uc = pp(u0, gr)
    # tangency: d/ds K(u + s d) and Z(u + s d) at s=0 through prep's projection/dealias only (no retraction)
    from euler3d import fft, project
    gl = g.local() if g.P == 1 else None
    def KZ(u):
        uh = prep(u)
        return float(make_diagnostics(g, mesh)(uh)["energy"]), float(make_diagnostics(g, mesh)(uh)["enstrophy"])
    # use the *unconstrained* invariants of uc + s d (prep re-constrains, so test the raw fields instead)
    raw = jax.jit(lambda u: (energy_hat(project(fft(u, g.local()) * g.local().dealias(), g.local()), g.local()),
                             enstrophy_hat(project(fft(u, g.local()) * g.local().dealias(), g.local()), g.local())))
    if g.P > 1:
        from euler3d import spmd, PS
        raw = spmd(lambda u: (energy_hat(project(fft(u, g.local()) * g.local().dealias(), g.local()), g.local()),
                              enstrophy_hat(project(fft(u, g.local()) * g.local().dealias(), g.local()), g.local())),
                   g, mesh, in_specs=(phys_spec(g),), out_specs=(PS(), PS()))
    eps = 1e-6 * float(jnp.linalg.norm(uc)) / float(jnp.linalg.norm(dvec))
    Kp, Zp = raw(uc + eps * dvec); Km, Zm = raw(uc - eps * dvec)
    dK, dZ = (float(Kp) - float(Km)) / (2 * eps), (float(Zp) - float(Zm)) / (2 * eps)
    tang = max(abs(dK) / K0, abs(dZ) / Z0) * float(jnp.linalg.norm(uc)) / float(jnp.linalg.norm(dvec))
    # gradient check of J
    rd = rng.standard_normal(u0.shape); rd /= np.linalg.norm(rd)
    rd = jnp.asarray(rd) if g.P == 1 else jax.device_put(rd, u0.sharding)
    e2 = 1e-4
    fd = (float(J(u0 + e2 * rd)[0]) - float(J(u0 - e2 * rd)[0])) / (2 * e2); ad = float(jnp.sum(gr * rd))
    print(f"mesh={ms}: retraction K/K0-1={K/K0-1:.1e} Z/Z0-1={Zc/Z0-1:.1e} [{'PASS' if ok_c else 'FAIL'}]  "
          f"tangency {tang:.1e} [{'PASS' if tang < 1e-6 else 'FAIL'}]  "
          f"grad: adjoint={ad:.6e} fd={fd:.6e} rel={abs(ad-fd)/abs(fd):.1e} [{'PASS' if abs(ad-fd)/abs(fd) < 1e-4 else 'FAIL'}]  J/Z0={float(J(u0)[0])/Z0:.4f}")

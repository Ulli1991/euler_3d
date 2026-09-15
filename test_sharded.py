"""Sharded-vs-single-device parity for euler3d.py, on simulated CPU devices
(the pattern of jax-hydro/tests/test_pm_shardmap.py):

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python test_sharded.py

Meshes exercised: slab (4,1), (2,1), pencil (2,2), and the degenerate (1,4)
(kz-only split). Every quantity the sharded path produces is pinned to the
single-device result: forward/inverse pencil FFT, the state after 20
adaptive steps, all diagnostics, origin gradient / Hessian, the recorder,
and the per-process local-block assembly path.
"""
import os
import sys
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from euler3d import (Grid, make_mesh, make_advance, make_diagnostics, make_origin_diagnostics, make_to_state,
                     taylor_green, two_mode_2d, grid_points, phys_spec, state_spec, spmd, ifft, decompose,
                     steady_force)

ndev = len(jax.devices())
print(f"devices: {ndev} ({jax.default_backend()})")
if ndev < 4:
    sys.exit("need >= 4 devices: run with XLA_FLAGS=--xla_force_host_platform_device_count=4")
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        fails.append(name)


def gather(x):
    return np.asarray(jax.device_get(x))


check("decompose auto P=8 is slab", decompose(8) == (8, 1))
check("decompose auto P=32 is 4x8 block", decompose(32) == (4, 8))
check("decompose block P=4 is 2x2", decompose(4, "block") == (2, 2))
check("decompose explicit mesh", decompose(6, mesh_shape=(3, 2)) == (3, 2))

cases = [((32, 32, 32), taylor_green, [(4, 1), (2, 1), (2, 2), (1, 4)]),
         ((48, 32, 1), two_mode_2d, [(4, 1), (2, 1)]),
         ((32, 64, 16), taylor_green, [(4, 1), (2, 2), (1, 4)])]
for shape, ic, meshes in cases:
    for ms in meshes:
        tag = f"{shape} mesh={ms}"
        g1, gP = Grid.make(shape), Grid.make(shape, mesh_shape=ms)
        mesh = make_mesh(ms)
        u1, uP = ic(g1), ic(gP, mesh)
        scale = np.max(np.abs(gather(u1)))
        check(f"IC state parity {tag}", np.allclose(gather(u1), gather(uP), atol=1e-14 * scale, rtol=0),
              f"max rel diff {np.max(np.abs(gather(u1) - gather(uP))) / scale:.1e}")

        back = spmd(lambda u: ifft(u, gP.local()), gP, mesh, in_specs=(state_spec(gP),), out_specs=phys_spec(gP))
        u_phys_P, u_phys_1 = gather(back(uP)), gather(ifft(u1, g1))
        check(f"sharded ifft parity {tag}", np.allclose(u_phys_P, u_phys_1, atol=1e-13, rtol=0))

        adv1 = make_advance(g1, 20, cfl=0.5)
        advP = make_advance(gP, 20, cfl=0.5, mesh=mesh)
        o1 = adv1(u1, 0.0, 10.0, 0.0, 0.0, 0.0)
        oP = advP(uP, 0.0, 10.0, 0.0, 0.0, 0.0)
        s1, sP = gather(o1[0]), gather(oP[0])
        check(f"state after 20 steps {tag}", np.allclose(s1, sP, atol=1e-13 * scale, rtol=0),
              f"max rel diff {np.max(np.abs(s1 - sP)) / scale:.1e}, t={float(o1[1]):.5f} vs {float(oP[1]):.5f}")
        check(f"t and BKM scalars {tag}", abs(float(o1[1]) - float(oP[1])) < 1e-14 and abs(float(o1[3]) - float(oP[3])) < 1e-12)
        check(f"state sharding preserved {tag}", isinstance(oP[0].sharding, NamedSharding)
              and oP[0].addressable_shards[0].data.shape == (3,) + gP.hat_shape,
              f"shard shape {oP[0].addressable_shards[0].data.shape}, spec {oP[0].sharding.spec}")

        d1, dP = make_diagnostics(g1)(o1[0]), make_diagnostics(gP, mesh)(oP[0])
        ok = all(np.allclose(gather(d1[k]), gather(dP[k]), atol=1e-11, rtol=1e-12) for k in d1)
        check(f"diagnostics parity {tag}", ok, ", ".join(f"{k}:{np.max(np.abs(gather(d1[k]) - gather(dP[k]))):.1e}" for k in d1))
        G1, H1 = make_origin_diagnostics(g1)(o1[0])
        GP, HP = make_origin_diagnostics(gP, mesh)(oP[0])
        check(f"origin grad/Hessian parity {tag}", np.allclose(gather(G1), gather(GP), atol=1e-13) and np.allclose(gather(H1), gather(HP), atol=1e-12))

        r1 = make_advance(g1, 5, dt_fixed=0.01, odd=True, record_origin=True)(u1, 0.0, 10.0, 0.0, 0.0, 0.0)
        rP = make_advance(gP, 5, dt_fixed=0.01, odd=True, record_origin=True, mesh=mesh)(uP, 0.0, 10.0, 0.0, 0.0, 0.0)
        check(f"recorded origin gradients parity {tag}", np.allclose(gather(r1[7]), gather(rP[7]), atol=1e-13))

        f1, fP = steady_force(u1, g1), steady_force(uP, gP, mesh)
        check(f"steady_force parity {tag}", np.allclose(gather(f1), gather(fP), atol=1e-13 * scale, rtol=0))
        a1 = make_advance(g1, 5, dt_fixed=0.01, forced=True)(u1, 0.0, 10.0, 0.0, 0.0, 0.0, 0.5 * f1)[0]
        aP = make_advance(gP, 5, dt_fixed=0.01, forced=True, mesh=mesh)(uP, 0.0, 10.0, 0.0, 0.0, 0.0, 0.5 * fP)[0]
        check(f"forced advance parity {tag}", np.allclose(gather(a1), gather(aP), atol=1e-13 * scale, rtol=0),
              f"max rel diff {np.max(np.abs(gather(a1) - gather(aP))) / scale:.1e}")

# per-process local-block assembly (single process here: emulate by assembling blocks via device_put)
shape, ms = (32, 32, 32), (2, 2)
gP, mesh = Grid.make(shape, mesh_shape=ms), make_mesh(ms)
X, Y, Z = grid_points(gP, mesh)
u_full = np.stack([np.sin(X) * np.cos(Y) * np.cos(Z), -np.cos(X) * np.sin(Y) * np.cos(Z), np.zeros_like(X)])
bx, by = gP.phys_shape[:2]
blocks = [jax.device_put(u_full[:, ix * bx:(ix + 1) * bx, iy * by:(iy + 1) * by], mesh.devices[ix, iy])
          for ix in range(ms[0]) for iy in range(ms[1])]
u_dev = jax.make_array_from_single_device_arrays((3,) + shape, NamedSharding(mesh, phys_spec(gP)), blocks)
from_blocks = make_to_state(gP, mesh)(u_dev)
check("make_array_from_single_device_arrays block assembly == global path",
      np.allclose(gather(from_blocks), gather(taylor_green(gP, mesh)), atol=1e-14 * np.max(np.abs(gather(from_blocks))), rtol=0))

print("\n" + ("ALL PASSED" if not fails else f"FAILED: {fails}"))

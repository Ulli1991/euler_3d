"""Stage-by-stage multi-process hang diagnostic for euler3d on viper.

Runs the same pieces packet_experiment.py runs (to_hat, diagnostics, advance with
record_origin) on a tiny grid, one stage at a time, every rank printing progress.
A watchdog (faulthandler) dumps every thread's Python traceback and exits if a
stage exceeds --timeout seconds, so a hang becomes a traceback instead of a
burned allocation. Compile and execute are timed separately.

Usage: srun python -u diag_multiproc.py [N] [P] [--timeout S]
"""
import faulthandler
import os
import sys
import time

import numpy as np

N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
P = int(sys.argv[2]) if len(sys.argv) > 2 else 2
TIMEOUT = float(sys.argv[sys.argv.index("--timeout") + 1]) if "--timeout" in sys.argv else 120.0

rank = int(os.environ.get("SLURM_PROCID", 0))
vis = {k: os.environ.get(k) for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
                                      "SLURM_LOCALID", "SLURM_NTASKS", "JAX_COORDINATOR_ADDRESS")}
print(f"[r{rank}] env {vis}", flush=True)


def stage(name):
    def deco(fn):
        def run(*a, **k):
            print(f"[r{rank}] >>> {name}", flush=True)
            faulthandler.dump_traceback_later(TIMEOUT, exit=True)
            t0 = time.time()
            out = fn(*a, **k)
            faulthandler.cancel_dump_traceback_later()
            print(f"[r{rank}] <<< {name} ok ({time.time() - t0:.1f}s)", flush=True)
            return out
        return run
    return deco


@stage("import jax + init_distributed")
def s_init():
    import jax
    from euler3d import init_distributed
    init_distributed(verbose=True)
    print(f"[r{rank}] process {jax.process_index()}/{jax.process_count()} local_devices={jax.local_devices()} "
          f"all={len(jax.devices())}", flush=True)
    return jax


jax = s_init()
import jax.numpy as jnp
from jax import lax
from euler3d import (setup, taylor_green, make_diagnostics, make_advance, spmd, state_spec, psum, pmax, REAL)
from jax.sharding import PartitionSpec as PS

g, mesh = setup(N, 2 * np.pi, P)
print(f"[r{rank}] grid {g.shape} mesh {g.mesh_shape} local hat {g.hat_shape}", flush=True)


@stage("taylor_green -> to_hat (fft with all_to_all)")
def s_ic():
    u = taylor_green(g, mesh)
    jax.block_until_ready(u)
    return u


u_hat = s_ic()


@stage("scalar psum/pmax across mesh")
def s_psum():
    def fn(x):
        gl = g.local()
        return psum(jnp.sum(x.real), gl), pmax(jnp.max(x.real), gl)
    f = spmd(fn, g, mesh, in_specs=(state_spec(g),), out_specs=(PS(), PS()))
    out = f(u_hat)
    jax.block_until_ready(out)
    print(f"[r{rank}] psum={float(out[0]):.6g} pmax={float(out[1]):.6g}", flush=True)


s_psum()


@stage("diagnostics (ifft + reductions)")
def s_diag():
    d = make_diagnostics(g, mesh)(u_hat)
    jax.block_until_ready(d)
    print(f"[r{rank}] umax={float(d['umax']):.6g} E={float(d['energy']):.6g}", flush=True)
    return float(d["umax"])


umax = s_diag()
dt = 0.4 * g.dx / umax

for nsteps, rec in ((1, False), (1, True), (25, True)):
    adv = make_advance(g, nsteps, mesh=mesh, dt_fixed=dt, odd=True, record_origin=rec)
    args = (u_hat, 0.0, 1e9, 0.0, 0.0, 0.0)
    tag = f"advance nsteps={nsteps} record_origin={rec}"

    @stage(f"execute {tag} (includes compile)")
    def s_exec():
        out = adv(*args)
        jax.block_until_ready(out)
        print(f"[r{rank}] t={float(out[1]):.5f} wmax={float(out[4]):.5g}", flush=True)
        return out

    out = s_exec()

    @stage(f"execute {tag} again (cached)")
    def s_exec2():
        out = adv(*args)
        jax.block_until_ready(out)

    s_exec2()

print(f"[r{rank}] ALL STAGES PASSED", flush=True)

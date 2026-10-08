"""Checks for the viscous term (nu > 0).  Run:  python test_viscous.py
1. nu = 0 is bitwise the inviscid code (the committed euler3d.py, loaded from git HEAD);
2. the 2D Taylor-Green vortex u = (sin x cos y, -cos x sin y) e^(-2 nu t) is exact;
3. the energy budget dE/dt = -2 nu Z (Z = 1/2 int |omega|^2) holds along a 3D Taylor-Green run.
"""
import importlib.util
import subprocess
import sys
import tempfile

import jax.numpy as jnp
import numpy as np

import euler3d as e

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        fails.append(name)


def advance_to(g, u_hat, T, nu, cfl=0.5, steps=20):
    adv = e.make_advance(g, steps, cfl, nu=nu)
    t, bkm, w, dtp = 0.0, 0.0, 0.0, 0.0
    while t < T:
        u_hat, t, _, bkm, w, dtp = adv(u_hat, t, T, bkm, w, dtp)
        t = float(t)
    return u_hat


# 1. nu = 0 against the committed inviscid code
src = subprocess.run(["git", "show", "HEAD:euler3d.py"], capture_output=True, text=True, check=True).stdout
with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
    f.write(src)
spec = importlib.util.spec_from_file_location("euler3d_head", f.name)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
g = e.Grid.make((32, 32, 32), 2 * np.pi)
u0 = e.taylor_green(g)
a = advance_to(g, u0, 0.5, 0.0)
go = old.Grid.make((32, 32, 32), 2 * np.pi)
adv = old.make_advance(go, 20, 0.5)
b, t = old.taylor_green(go), 0.0
s = (0.0, 0.0, 0.0)
while t < 0.5:
    b, t, _, *s = adv(b, t, 0.5, *s)
    t = float(t)
check("nu = 0 bitwise equal to HEAD", bool(jnp.all(a == b)), f"max |diff| {float(jnp.max(jnp.abs(a - b))):.1e}")

# 2. 2D Taylor-Green: exact viscous decay
for nu in (0.01, 0.1):
    g2 = e.Grid.make((32, 32, 1), 2 * np.pi)
    X, Y, _ = e.grid_points(g2)
    u = np.stack([np.sin(X) * np.cos(Y), -np.cos(X) * np.sin(Y), np.zeros_like(X)])
    T = 1.0
    uh = advance_to(g2, e.to_hat(u, g2), T, nu)
    err = float(np.max(np.abs(np.asarray(e.ifft(uh, g2)) - u * np.exp(-2 * nu * T))))
    check(f"2D Taylor-Green decay e^(-2 nu t), nu = {nu}", err < 1e-9, f"max error {err:.2e}")

# 3. energy budget along a 3D Taylor-Green run, nu = 1/400, 64^3, t in [0, 2]
nu = 1.0 / 400
g3 = e.Grid.make((64, 64, 64), 2 * np.pi)
diag = e.make_diagnostics(g3)
adv = e.make_advance(g3, 5, 0.3, nu=nu)
uh, t, s = e.taylor_green(g3), 0.0, (0.0, 0.0, 0.0)
d = diag(uh)
E0, ts, Z = float(d["energy"]), [0.0], [float(d["enstrophy"])]
Es = [E0]
while t < 2.0:
    uh, t, _, *s = adv(uh, t, 2.0, *s)
    t = float(t)
    d = diag(uh)
    ts.append(t); Es.append(float(d["energy"])); Z.append(float(d["enstrophy"]))
ts, Es, Z = map(np.asarray, (ts, Es, Z))
lost = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(ts) * (2 * nu * Z[1:] + 2 * nu * Z[:-1]))])
rel = float(np.max(np.abs(Es - (E0 - lost))) / (E0 - Es[-1]))
check("3D Taylor-Green energy budget E = E0 - int 2 nu Z", rel < 1e-3, f"max |E - budget| / dissipated = {rel:.1e} "
      f"(trapezoid over {len(ts) - 1} intervals)")

print(f"\n{len(fails)} failure(s)" + (": " + ", ".join(fails) if fails else ""))
sys.exit(1 if fails else 0)

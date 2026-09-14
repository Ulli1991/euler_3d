"""Render an optimal initial field from optimize_growth.py and its evolution.

    python visualize_optimum.py opt_u0_current.npy [T] [out.png]

Panels: |omega| on the three coordinate planes through the point of maximum vorticity at t=0 and
at t=T, the 3D cloud of the strongest vorticity at both times, and Z(t)/Z0 with |omega|max(t).
The field is re-constrained exactly as in the optimiser (dealias, project, K0, Z0, kmax), so what
is shown is what the optimiser evaluated.
"""
import os
import sys
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from euler3d import Grid, make_advance, make_diagnostics, ifft, curl_hat, fft, project, grid_points, REAL
from optimize_growth import constrain, energy_hat, enstrophy_hat

path = sys.argv[1] if len(sys.argv) > 1 else "opt_u0_current.npy"
T = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
out = sys.argv[3] if len(sys.argv) > 3 else "optimum.png"
u0 = np.load(path)
N_eval = int(os.environ.get("N_EVAL", u0.shape[1]))
if N_eval != u0.shape[1]:                      # spectral zero-padding: exact for a band-limited field
    n0 = u0.shape[1]
    uh = np.fft.fftn(u0, axes=(1, 2, 3))
    uh = np.fft.fftshift(uh, axes=(1, 2, 3))
    pad = (N_eval - n0) // 2
    uh = np.pad(uh, [(0, 0)] + [(pad, pad)] * 3)
    u0 = np.real(np.fft.ifftn(np.fft.ifftshift(uh, axes=(1, 2, 3)), axes=(1, 2, 3))) * (N_eval / n0) ** 3
    print(f"resampled {n0}^3 -> {N_eval}^3 by zero padding")
N = N_eval
g = Grid.make(N)
Z0 = 0.5 * g.volume
ell = float(os.environ.get("OPT_ELL", "0.5617"))
kmax = float(os.environ.get("OPT_KMAX", (2 * np.pi / g.L) * u0.shape[1] / 6.0 if N_eval == u0.shape[1] else 10.6667))
K0 = Z0 * ell ** 2

u_hat = project(fft(jnp.asarray(u0, REAL), g) * g.dealias() * (g.k2() <= kmax ** 2), g)
u_hat = constrain(u_hat, g, K0, Z0)
diag = make_diagnostics(g)
d = diag(u_hat)
print(f"N={N} K={float(d['energy']):.4f} (K0={K0:.4f}) Z={float(d['enstrophy']):.4f} (Z0={Z0:.4f}) "
      f"|w|max={float(d['wmax']):.3f} |u|max={float(d['umax']):.3f}")

umax0 = float(d["umax"])
nsteps = int(np.ceil(T / (0.25 * g.dx / umax0)))
dt = T / nsteps
adv = make_advance(g, 10, dt_fixed=dt)
w0 = np.asarray(ifft(curl_hat(u_hat, g), g))
t, bkm, wp, dp = 0.0, 0.0, 0.0, 0.0
series = [(0.0, float(d["enstrophy"]) / Z0, float(d["wmax"]))]
u_t = u_hat
n_done = 0
while n_done + 10 <= nsteps:
    u_t, t, _, bkm, wp, dp = adv(u_t, t, 1e9, bkm, wp, dp)
    n_done += 10
    dd = diag(u_t)
    series.append((float(t), float(dd["enstrophy"]) / Z0, float(dd["wmax"])))
wT = np.asarray(ifft(curl_hat(u_t, g), g))
series = np.array(series)
print(f"evolved to t={t:.3f} in {n_done} steps: Z/Z0={series[-1, 1]:.3f}, |w|max {series[0, 2]:.2f} -> {series[-1, 2]:.2f}")

X, Y, Z = grid_points(g)
x = np.arange(N) * g.dx


def slices(ax_row, w, title):
    mag = np.sqrt(np.sum(w ** 2, axis=0))
    i, j, k = np.unravel_index(np.argmax(mag), mag.shape)
    vmax = mag.max()
    for ax, (plane, lab) in zip(ax_row, [(mag[i, :, :], f"x={x[i]:.2f}"), (mag[:, j, :], f"y={x[j]:.2f}"),
                                         (mag[:, :, k], f"z={x[k]:.2f}")]):
        im = ax.imshow(plane.T, origin="lower", extent=[0, g.L, 0, g.L], cmap="magma", vmin=0, vmax=vmax)
        ax.set_title(f"{title} |w| at {lab}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax_row[-1], fraction=0.046)
    return mag


fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(3, 4)
ax0 = [fig.add_subplot(gs[0, i]) for i in range(3)]
ax1 = [fig.add_subplot(gs[1, i]) for i in range(3)]
m0 = slices(ax0, w0, "t=0")
mT = slices(ax1, wT, f"t={t:.2f}")

for row, (mag, w, lab) in enumerate([(m0, w0, "t=0"), (mT, wT, f"t={t:.2f}")]):
    ax = fig.add_subplot(gs[row, 3], projection="3d")
    thr = 0.5 * mag.max()
    pts = np.argwhere(mag > thr)
    if len(pts) > 20000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 20000, replace=False)]
    c = mag[pts[:, 0], pts[:, 1], pts[:, 2]]
    ax.scatter(pts[:, 0] * g.dx, pts[:, 1] * g.dx, pts[:, 2] * g.dx, c=c, cmap="magma", s=2, alpha=0.5)
    ax.set_xlim(0, g.L); ax.set_ylim(0, g.L); ax.set_zlim(0, g.L)
    ax.set_title(f"{lab}: |w| > 0.5 max", fontsize=9)

ax = fig.add_subplot(gs[2, :2])
ax.plot(series[:, 0], series[:, 1], label="Z(t)/Z0")
ax.plot(series[:, 0], series[:, 2] / series[0, 2], label="|w|max(t)/|w|max(0)")
ax.set_xlabel("t"); ax.legend(); ax.set_title("evolution of the optimal field")
ax = fig.add_subplot(gs[2, 2:])
spec0 = np.asarray(d["spectrum"]); specT = np.asarray(diag(u_t)["spectrum"])
k = np.arange(len(spec0))
ax.loglog(k[1:], spec0[1:], label="E(k), t=0"); ax.loglog(k[1:], specT[1:], label=f"E(k), t={t:.2f}")
ax.axvline(kmax, color="k", ls=":", label="kmax of u0"); ax.axvline(N / 3, color="r", ls="--", label="dealias cutoff")
ax.set_xlabel("k"); ax.set_ylim(1e-12 * spec0.max(), 2 * spec0.max()); ax.legend(fontsize=8); ax.set_title("energy spectrum")
fig.suptitle(f"optimal enstrophy growth, N={N}, T={T}, K0={K0:.2f}, Z0={Z0:.2f}, ell={ell:.3f}: Z(T)/Z0 = {series[-1, 1]:.2f}")
fig.tight_layout()
fig.savefig(out, dpi=120)
print("wrote", out)

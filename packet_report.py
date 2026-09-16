"""Phase 1/2 report: the renormalization-step data of the packet-on-parent experiment across
(K, eps = sqrt(a/h), frozen/unfrozen), measured against the modulation-ODE prediction.

Reads every packet_results_N512_h{h}_K{K}_ell{ell}[_frozen].npz written by packet_experiment.py
and the matching slurm log (for the resolved window), and writes packet_report.md and
packet_report.png. Per run:

  departure     | |dG|/alpha - |v||m| | / |v||m|  at t = 0.3, 0.5, 0.7, 1.0  (ODE with recorded M)
  align         <dG, v m^T> / (|dG| |v m^T|) at the same times
  t_res         last time the parent's analyticity strip is >= 2 dx (from the log; T if frozen)
  t_wkb         first time K|m| L_par < 5 (unfrozen: the plane-wave closure fails from here)
  frame step    at t_eval = min(t_res, 0.8) (unfrozen) or T (frozen): the next generation's
                frame (p2, q2) from the ODE and from the SVD of the measured dG, and the
                paper's (4.10)/(4.11) quantities a2/a, beta2, p2.M p2 for both, plus the ray
                rotation angle from n.  x(t_eval) = sqrt(beta) a t / eps says how far into the
                paper's asymptotic regime (x_tar >= 2) the step got.

Usage: python packet_report.py [pattern]      (default packet_results_N512_h*_K*_ell*.npz)
"""
import glob
import re
import sys
import numpy as np

pattern = sys.argv[1] if len(sys.argv) > 1 else "packet_results_N[25]*_h*_K*_ell*.npz"
T_DEP = (0.3, 0.5, 0.7, 1.0, 1.3)
P0, Q0, N0 = np.eye(3)


def resolved_time(N, h, K, ell, frozen):
    """Last 'ok' time of the parent run R0 in the newest slurm log with this header."""
    best = None
    for f in sorted(glob.glob("slurm_logs/packet.out.*"), key=lambda s: int(s.rsplit(".", 1)[1])):
        txt = open(f, errors="replace").read()
        hdr = re.search(r"^N=(\d+) h=([\d.]+) K=(\d+) ell=([\d.]+) .*?$", txt, re.M)
        if not hdr:
            continue
        if (int(hdr[1]), float(hdr[2]), int(hdr[3]), float(hdr[4])) != (N, h, K, ell):
            continue
        if ("FROZEN" in hdr[0]) != frozen:
            continue
        ok = [float(m[1]) for m in re.finditer(r"R0 parent: t=([\d.]+) .*?\(ok\)", txt)]
        if ok:
            best = max(ok)
    return best


def frame_step(dG, m, v, M):
    U, s, Vt = np.linalg.svd(dG)
    q2m, p2m = U[:, 0] * np.sign(U[:, 0] @ v), Vt[0] * np.sign(Vt[0] @ m)
    p2o, q2o = m / np.linalg.norm(m), v / np.linalg.norm(v)
    out = {}
    for lab, p2, q2 in (("ode", p2o, q2o), ("meas", p2m, q2m)):
        n2 = np.cross(p2, q2)
        a2 = p2 @ M @ q2
        out[lab] = dict(a2=a2, beta2=(n2 @ M @ q2) / a2, comp=p2 @ M @ p2,
                        angle=np.degrees(np.arccos(np.clip(p2 @ N0, -1, 1))))
    out["p2.p2"] = p2m @ p2o
    out["q2.q2"] = q2m @ q2o
    out["rank1"] = s[1] / s[0]
    return out


runs = []
for f in sorted(glob.glob(pattern)):
    d = np.load(f)
    N, h, K, ell, T, a, beta, R = d["params"]
    N, K = int(N), int(K)
    frozen = f.endswith("_frozen.npz")
    R = float(R)
    eps = np.sqrt(a / h)
    t, M, G, m, v = d["t"], d["M"], d["G"], d["m_rec"], d["v_rec"]
    alpha = float(d["alphas"][0])
    dG = (G[0] - M) / alpha
    meas = np.linalg.norm(dG, axis=(1, 2))
    pred = np.linalg.norm(v, axis=1) * np.linalg.norm(m, axis=1)
    dep = np.abs(meas - pred) / pred
    pm = np.einsum("ti,tj->tij", v, m)
    align = np.sum(dG * pm, axis=(1, 2)) / (np.linalg.norm(dG, axis=(1, 2)) * np.linalg.norm(pm, axis=(1, 2)))
    # resolved window: parent strip >= 2 dx (log) AND packet wavenumber K|m| below kcut/1.5 (its
    # envelope is compressed by the shear, so its spectrum is a broad bump around K|m|)
    kcut = N / 3.0
    over = np.where(K * np.linalg.norm(m, axis=1) > kcut / 1.5)[0]
    t_pkt = float(t[over[0]]) if len(over) else float(T)
    t_par = T if frozen else resolved_time(N, float(h), K, float(ell), frozen)
    t_res = min(t_pkt, t_par if t_par is not None else T)
    cl = d["closure"] if "closure" in d else None
    t_wkb = None
    if cl is not None and not frozen:
        below = np.where(cl[:, 9] < 5)[0]
        t_wkb = float(cl[below[0], 0]) if len(below) else None
    t_eval = min(T, t_res) if frozen else min(0.8, t_res)
    j = int(np.argmin(np.abs(t - t_eval)))
    fs = frame_step(dG[j], m[j], v[j], M[j])
    cfl = re.search(r"_cfl([\d.]+)", f)
    runs.append(dict(file=f, N=N, h=float(h), K=K, ell=float(ell), R=R, cfl=float(cfl[1]) if cfl else 0.4,
                     eps=eps, frozen=frozen, T=float(T),
                     t=t, dep=dep, align=align, t_res=t_res, t_wkb=t_wkb, t_eval=float(t[j]),
                     x_eval=np.sqrt(beta) * a * t[j] / eps, fs=fs, closure=cl,
                     dep_at={tt: float(np.interp(tt, t, dep)) for tt in T_DEP},
                     align_at={tt: float(np.interp(tt, t, align)) for tt in T_DEP}))

runs.sort(key=lambda r: (r["frozen"], r["h"], r["K"], r["ell"], r["R"], r["N"], r["cfl"], r["T"]))
fmt = lambda x, w=6, p=3: ("-" * w) if x is None else f"{x:{w}.{p}f}"

lines = ["# Packet-on-parent report: renormalization-step data across (K, eps)", "",
         f"512^3, a=1, beta=0.05, R=1.2, alpha={alpha}. ODE = modulation ODE driven by the recorded parent "
         "gradient M(t) at the origin. eps = sqrt(a/h). Frozen = parent held by the static force.", "",
         "## Departure |meas - ODE| / ODE and alignment", "",
         "| parent | N | cfl | h | eps | K | ell | R | T | " + " | ".join(f"dep t={tt}" for tt in T_DEP) + " | "
         + " | ".join(f"align t={tt}" for tt in T_DEP) + " | t_res | t_wkb |",
         "|" + "---|" * (9 + 2 * len(T_DEP) + 2)]
for r in runs:
    lines.append(f"| {'frozen' if r['frozen'] else 'evolving'} | {r['N']} | {r['cfl']:g} | {r['h']:g} | {r['eps']:.3f} | "
                 f"{r['K']} | {r['ell']:g} | {r['R']:g} | {r['T']:g} | "
                 + " | ".join(fmt(r['dep_at'][tt]) for tt in T_DEP) + " | "
                 + " | ".join(fmt(r['align_at'][tt], 6, 3) for tt in T_DEP)
                 + f" | {fmt(r['t_res'], 5, 2)} | {fmt(r['t_wkb'], 5, 2)} |")
lines += ["", "t_res: parent strip >= 2 dx (from the log) and packet wavenumber K|m| < kcut/1.5. t_wkb: first time K|m| L_par < 5, "
          "L_par = sqrt(|M|/|grad^3 u(0)|); the plane-wave pressure closure fails from about there.", "",
          "## Frame transfer (paper's (4.10)/(4.11)) at t_eval", "",
          "| parent | h | K | ell | t_eval | x(t_eval) | a2/a ODE | a2/a meas | beta2 ODE | beta2 meas | "
          "p2.Mp2 ODE | p2.Mp2 meas | angle(p2,n) ODE | meas | p2.p2 | q2.q2 | rank-1 defect |",
          "|" + "---|" * 17]
for r in runs:
    o, mm, fs = r["fs"]["ode"], r["fs"]["meas"], r["fs"]
    lines.append(f"| {'frozen' if r['frozen'] else 'evolving'} | {r['h']:g} | {r['K']} | {r['ell']:g} | {r['t_eval']:.2f} | "
                 f"{r['x_eval']:.2f} | {o['a2']:.3f} | {mm['a2']:.3f} | {o['beta2']:.3f} | {mm['beta2']:.3f} | "
                 f"{o['comp']:.3f} | {mm['comp']:.3f} | {o['angle']:.1f} | {mm['angle']:.1f} | "
                 f"{fs['p2.p2']:.4f} | {fs['q2.q2']:.4f} | {fs['rank1']:.3f} |")
lines += ["", "a2 = p2.M q2, beta2 = (n2.M q2)/a2 with (p2, q2, n2) the next generation's frame: from the ODE "
          "(m/|m|, v/|v|) and from the leading singular pair of the measured dG. angle(p2, n) = how far the ray "
          "turned from n toward p. The paper's asymptotics assume x_tar >= 2. Conditioning: a2 and beta2 are "
          "bilinear in the frame vectors and M has the entry h, so a frame error of angle theta moves a2 by "
          "~h theta and beta2 (a ratio of two small numbers) by more; p2.p2 and q2.q2 are the robust "
          "measures of the frame transfer, the a2/beta2 columns are only meaningful where those are ~1.", ""]
open("packet_report.md", "w").write("\n".join(lines))
print("\n".join(lines))

# ---- figure: departure vs t (evolving | frozen), and the WKB parameter for the evolving runs
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hue = {2.0: "#2a78d6", 4.0: "#eb6834", 8.0: "#1baf7a"}           # fixed categorical order by h
    lw = {16: 1.2, 32: 2.2}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for r in runs:
        lab = (f"h={r['h']:g} (eps={r['eps']:.2f}), K={r['K']}" + (f", ell={r['ell']:g}" if r["ell"] != 0.6 else "")
               + (f", R={r['R']:g}" if r["R"] != 1.2 else "") + (f", N={r['N']}" if r["N"] != 512 else "")
               + (f", cfl={r['cfl']:g}" if r["cfl"] != 0.4 else ""))
        k = 1 if r["frozen"] else 0
        tmax = r["t_res"]
        sel = r["t"] <= tmax
        ax[k].plot(r["t"][sel], r["dep"][sel], color=hue.get(r["h"], "#555"), lw=lw.get(r["K"], 1.6),
                   ls="-" if r["ell"] == 0.6 else ":", label=lab)
        if not r["frozen"] and r["closure"] is not None:
            ax[2].plot(r["closure"][:, 0], r["closure"][:, 9], color=hue.get(r["h"], "#555"), lw=lw.get(r["K"], 1.6),
                       ls="-" if r["ell"] == 0.6 else ":", label=lab)
    for k, ttl in enumerate(("evolving parent (resolved window)", "frozen parent")):
        ax[k].set_yscale("log"); ax[k].set_ylim(1e-3, 1); ax[k].set_xlabel("t")
        ax[k].set_ylabel("|meas - ODE| / ODE"); ax[k].set_title(ttl); ax[k].legend(fontsize=7); ax[k].grid(alpha=0.25)
    ax[2].axhline(5, color="#888", lw=0.8, ls="--"); ax[2].set_yscale("log"); ax[2].set_xlabel("t")
    ax[2].set_ylabel("K|m| L_par"); ax[2].set_title("WKB parameter, evolving parent"); ax[2].legend(fontsize=7)
    ax[2].grid(alpha=0.25)
    fig.tight_layout(); fig.savefig("packet_report.png", dpi=130)
    print("wrote packet_report.png")
except ImportError:
    print("matplotlib not available, skipped the figure")

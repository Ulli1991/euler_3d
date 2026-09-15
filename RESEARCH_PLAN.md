# Research plan: numerical progress on finite-time Euler blowup with a differentiable spectral code

The lever this code has that classical blowup numerics (Hou–Luo, Kerr, Brachet) did not:
**exact gradients through the entire solver** (adjoint through the jitted time loop, verified
against finite differences to 1e-9, sharded included). That turns problems that were previously
hand-tuning into optimization problems. The deliverable of every item below is *candidates with
measured scaling and measured codimension* — the input a computer-assisted proof (Chen–Hou style)
consumes — never a "proof" of blowup by simulation.

Standing limitations to aim around: adjoint windows must stay short-to-moderate (gradient
explosion once the flow is effectively chaotic; the windowed formulation in `optimize_growth.py`
is the right shape). The resolution wall is logarithmic: for the packet parent flow we measured
delta(t) ~ exp(-3.4 t), so each doubling of N buys ~0.2 time units. Mechanism-testing beats brute
force.

Status (2026-09-15): solver fully verified on MI300A (all four suites, now including the
forcing term). Multi-process runs on viper work after disabling XLA's sharded GPU autotuning
(it deadlocked every multi-rank compile; fix in `init_distributed`). Packet validation done at
128^3, 256^3 and 512^3 (K=16) and 512^3 (K=32). Result of the K-refinement: the amplitude
departure from the recorded-M ODE is a finite-K effect early (t <= 0.5: it shrinks 5-10x when
K doubles, and the misalignment 30-100x) but becomes K-independent from t ~ 0.6 while still
resolved (departure 0.28 vs 0.32 at t=0.7 for K=32 vs 16). So the late departure is not the
grid and not finite K: it is physics missing from the modulation ODEs, most plausibly the
parent's own evolution and the packet leaving the origin. Phase 2 (frozen parent) isolates it.
Forcing feature landed 2026-09-15; frozen-parent runs at K=16 and K=32 done (Phase 2 verdict:
constant-shear ODE is exact up to finite-K corrections, the unfrozen departure is the parent).
Scale-separation test (K=32, ell=0.3) negative: late departure ~0.3 independent of K and ell.

---

## Phase 1 — One-step cascade validation (running)

Question: does the wave-packet mechanism of the Sept 2026 constructions operate quantitatively
in real Euler flow, at finite eps and K?

- [x] 128^3 and 256^3, K=16: early-time regime converged; resolved window grows t≈0.55 → t≈0.70.
- [x] 512^3, K=16: resolved to t≈0.85 (strip width hits 2dx at t=0.86); identical results from
      1 process x 2 APU and 8 ranks x 4 nodes. Departure at 512^3 matches 256^3 in the shared
      resolved window: the [0.6, 0.85] departure is not the grid.
- [x] K-refinement, K=32 at 512^3 (K*ell = 19.2): early departure scales away with K
      (t=0.3: 0.038 -> 0.004, t=0.5: 0.19 -> 0.07), late departure persists (t=0.7: 0.32 -> 0.28,
      t=0.8: 0.36 -> 0.34). Verdict: finite-frequency correction early, missing physics late.
      Files: packet_results_N512_K{16,32}_ell0.6.npz. K=64 at 1024^3 deferred (not needed for the verdict).
- [ ] Report: measured vs predicted (a2/a, beta2, frame rotation) across (K, eps) — the
      renormalization-step data the constructions assume.

Cost: apudev for shakedowns; 4–8 APU nodes, minutes-to-hours per run. `submit_packet_viper.sh`.

## Phase 2 — Frozen-parent forced experiment (needs the forcing feature)

The recorded-M and frozen-M ODE predictions diverge after t≈0.4 because the parent's own
gradient M(t) evolves. A force that holds the parent stationary removes exactly that
confound and tests the constant-shear idealisation cleanly.

- [x] Feature: static spectral force in `rhs` (`make_advance(forced=True)`, `make_force`,
      `steady_force` = -P[u_par x omega_par], `make_power_input`). Verified: frozen parent fixed
      to 1e-13 over 30 steps, dE/dt = <u,f> to 1e-5, zero force == unforced bitwise, sharded
      parity, adjoint through the forced rhs vs finite differences to 1e-7. Time-indexed forces
      not implemented (not needed for the frozen parent).
- [x] Frozen parent, 512^3, K=16 (`packet_experiment.py ... frozen`, `PKT_FROZEN=1`; job
      11716786, 2026-09-15): parent held exactly (max|M(t)-M(0)| = 0), and the parent stays
      resolved to T (strip width 1.27 vs 0.004 unfrozen), so the packet run is resolved to
      t~1.1 instead of 0.85. The measurement still lags the frozen-M ODE, but by much less than
      the unfrozen run lagged the recorded-M ODE: departure at t=0.5 0.063 (was 0.188),
      t=0.7 0.136 (was 0.315), t=1.0 0.257; it grows like t^2.2. Response is
      linear (dG2/dG1 = 2.000) and the rank-one defect grows to 0.77 at t=1.2. So most of the
      Phase 1 late-time departure WAS the parent's evolution; the residual on constant shear is
      a real correction to the plane-wave ODE: finite K (packet envelope, K*ell = 9.6) and the
      parent's nonlinearity away from the origin (R = 1.2).
- [x] Frozen parent, 512^3, K=32 (job 11716909): the residual scales away with K at every
      resolved time: departure ratio K16/K32 = 10.6 at t=0.3, 6.3 at t=0.5, 3.8 at t=0.7, 2.0 at
      t=1.0 (exponent 3.4 -> 1.0); misalignment ratio 115 -> 7; rank-one defect 0.48 -> 0.16 at
      t=1.0. VERDICT (Phase 2 core question): on genuinely constant shear the plane-wave
      modulation ODE is exact up to finite-K envelope corrections that vanish with K. The
      constant-shear idealisation is right. What breaks in the unfrozen runs is K-independent
      (K=32 unfrozen: 0.28 at t=0.7 vs 0.036 frozen), so it is the *parent*: as it steepens
      (|grad u(0)| 4 -> 25, strip width 1.3 -> 0.02) its gradient becomes non-uniform across the
      packet envelope (ell = 0.6) and "M(t) at the origin" no longer describes the shear the
      packet sees. Scale separation packet/parent is the ingredient the ODE needs.
      Files: packet_results_N512_K{16,32}_ell0.6_frozen.npz / .png.
- [x] Scale-separation test (2026-09-15, job 11716955): unfrozen 512^3, K=32, ell=0.3 (same
      K*ell = 9.6 as the K=16 baseline, half the envelope). NEGATIVE: the late departure did not
      drop. Departure from the recorded-M ODE, unfrozen 512^3:
          t     K16/ell0.6   K32/ell0.6   K32/ell0.3
          0.3     0.038        0.003        0.034
          0.5     0.19         0.070        0.19
          0.7     0.32         0.28         0.29
          0.8     0.36         0.34         0.28
      The ell=0.3 run tracks the K=16/ell=0.6 run point for point, so the early error is a
      function of K*ell only, and the late error sits at ~0.3 independent of both K and ell
      (alignment is even worse with the small envelope: 0.66 vs 0.86 at t=0.7). Caveat: the
      parent strip is ~0.04 wide by t=0.7, far below either envelope, so neither run is in the
      scale-separated regime; reaching it needs ell < strip width, i.e. K of several hundred at
      K*ell ~ 10, beyond 512^3. Trust only t <= 0.8 (parent under-resolved from 0.86, K|m| > 100
      by T). Interpretation: "M(t) at the origin" is the wrong shear for the packet, but not
      because of envelope averaging at these scales; the next candidate is the shear along the
      packet's actual trajectory / the strip-scale non-uniformity itself. Decision pending:
      replace origin-M by an envelope-weighted (or Lagrangian) shear in the ODE and re-test.
      Files: packet_results_N512_K32_ell0.3.npz / .png. Output tags now carry ell
      (`_N{N}_K{K}_ell{ell}[_frozen]`); the K32/ell0.6 unfrozen data file was overwritten by
      this run and is being regenerated (job 11717923); its table is in
      slurm_logs/packet.out.11716720.
- [ ] Test forced-construction ingredients directly: hold generation-n shear exactly, measure
      generation-(n+1) growth rate against the paper's forced cascade step.

Cost: small code change + tests (energy budget with forcing, adjoint through the forced rhs);
runs same scale as Phase 1.

## Phase 3 — Extremal initial data: continuation in T (`optimize_growth.py`)

Replace hand-crafted candidates with adjoint-found maximizers of enstrophy growth at fixed
energy, enstrophy, and spectral support.

- [ ] Continuation in the window T: warm-start each T from the previous maximizer; track the
      branch. Primary diagnostic: does optimal growth follow dZ/dt ~ Z^alpha with alpha > 1
      (self-amplifying, blowup-consistent — the Euler analogue of Ayala–Protas for NSE) or
      saturate?
- [ ] Secondary continuation in Z0/K0 (constraint values): scaling of max growth with enstrophy.
- [ ] Inspect maximizers (`visualize_optimum.py`): do they converge to structure — sheet
      collapse, antiparallel tubes, a cascade seed? Cross-feed any structure into Phase 1/2
      protocols.
- [ ] Analyticity discriminator: for maximizers (unlike Taylor–Green), is delta(t) decay
      *faster than exponential*? This is the sharpened Sulem–Sulem–Frisch test — measured on
      best-case flows, not symmetric ones.
- [ ] BKM-targeted objective: replace enstrophy by a smooth surrogate of int |omega|_inf dt
      (high-L^p vorticity norm) — the objective that targets the blowup criterion itself.

Cost: the dominant compute phase. Each optimization step = forward + adjoint; resolution-aware
driver exists. 256^3–512^3 on 8–32 APUs, days of queue time in aggregate.

## Phase 4 — Codimension measurement and shooting

The deep use of differentiability; nothing like it exists in the DNS literature.

- [ ] Linearization spectrum around candidate profiles: autodiff gives exact
      Jacobian-vector products of the time-t map for free; matrix-free eigensolver
      (Arnoldi on JVPs) around a candidate = *measured codimension of the blowup* — the
      quantity rigorous constructions need and simulations have never provided.
- [ ] Shooting into unstable self-similar profiles: parameterize initial data (n tuning
      parameters for codimension n), loss = deviation from self-similar collapse of rescaled
      omega-profiles across times; gradient descent through the solver does the tuning that
      makes unstable blowup reachable by simulation at all.
- [ ] Hand off: best candidate + scaling exponents + codimension → interval-arithmetic
      computer-assisted-proof pipeline.

## Phase 5 — Forced Euler as optimal control

With forcing (Phase 2) plus adjoints, the forced blowup question becomes optimal control.

- [ ] Smallest force driving gradient blowup: minimize ||f|| (chosen norm + spectral support)
      subject to reaching a target amplification of |grad u(0)| or Z over a window. The
      trade-off curve "force budget vs singularity progress" quantifies the gap between the
      forced constructions and the unforced problem.
- [ ] Two-generation cascade in silico (stretch, ties Phases 1+2): seed generation 2 at the
      frame and scale the renormalization predicts; watch two cascade steps compound in one
      simulation. Brutal scaling (a factor ~K of resolution per generation) — 1024^3–2048^3,
      the large-allocation run of this program.

---

## Order of execution

1 (finish) → 2 (forcing feature + frozen parent — explains the discrepancy Phase 1 already
sees) → 3 (T-continuation) → 4 (spectrum, then shooting) → 5. Phases 3 and 4a can run
concurrently with 1–2 once the forcing feature lands; the only real feature gap in the solver
today is the forcing term.

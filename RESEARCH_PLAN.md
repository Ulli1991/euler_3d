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
Pressure-closure diagnostic then pinned it down: the ODE's only approximation (plane-wave
pressure closure) fails once K|m| L_par < ~5, and the parent's shear-uniformity scale L_par at
the origin collapses at the strip rate exp(-3.4 t). Not a shear-definition problem.

---

## Phase 1 — One-step cascade validation (done; report in packet_report.md)

Question: does the wave-packet mechanism of the Sept 2026 constructions operate quantitatively
in real Euler flow, at finite eps and K?

- [x] 128^3 and 256^3, K=16: early-time regime converged; resolved window grows t≈0.55 → t≈0.70.
- [x] 512^3, K=16: resolved to t≈0.85 (strip width hits 2dx at t=0.86); identical results from
      1 process x 2 APU and 8 ranks x 4 nodes. Departure at 512^3 matches 256^3 in the shared
      resolved window: the [0.6, 0.85] departure is not the grid.
- [x] K-refinement, K=32 at 512^3 (K*ell = 19.2): early departure scales away with K
      (t=0.3: 0.038 -> 0.004, t=0.5: 0.19 -> 0.07), late departure persists (t=0.7: 0.32 -> 0.28,
      t=0.8: 0.36 -> 0.34). Verdict: finite-frequency correction early, missing physics late.
      Files: packet_results_N512_h4_K{16,32}_ell0.6.npz. K=64 at 1024^3 deferred (not needed for the verdict).
- [x] Report (2026-09-15): `packet_report.py` -> `packet_report.md` / `.png`, over every
      packet_results_N512_*.npz. eps sweep added at h=2 (eps=0.71) and h=8 (eps=0.35), jobs
      11718340-45. Departure |meas-ODE|/ODE at 512^3, ell=0.6:
          evolving parent          t=0.3   0.5    0.7    1.0    t_res  t_wkb(K|m|L_par<5)
            h=2  K=32             0.001  0.006  0.040  0.229   1.20   0.98
            h=4  K=16             0.038  0.187  0.315  0.512   0.80   0.40
            h=4  K=32             0.004  0.071  0.276  0.505   0.80   0.63
            h=8  K=32             0.070  0.402  0.851  0.984   0.46   0.37
          frozen parent
            h=2  K=16 / K=32      0.010/0.001  0.028/0.003  0.060/0.008  0.134/0.031
            h=4  K=16 / K=32      0.020/0.002  0.063/0.010  0.137/0.036  0.258/0.126
            h=8  K=16 / K=32      0.048/0.007  0.155/0.049  0.281/0.148  0.317/0.286
      Evolving parent: the departure onset follows t_wkb, which follows the parent's steepening
      rate (t_res 1.2 -> 0.8 -> 0.46 for h = 2, 4, 8), i.e. the WKB-collapse mechanism of the
      closure diagnostic holds across eps. Frozen parent: departure is a finite-K envelope
      correction that (i) vanishes with K at every (h, t) (factor 4-10 per K doubling at t <= 0.7)
      and (ii) at fixed K is roughly a function of the paper's tau = a t / eps (h=8 at t=0.71,
      tau=2: 0.15; h=4 at t=1.0, tau=2: 0.13 for K=32), consistent with envelope compression by
      the accumulated strain. Frame transfer: with the frozen parent the next generation's frame
      (p2, q2) from the measured dG matches the ODE to p2.p2, q2.q2 >= 0.995 at h <= 4 (K=32:
      0.9999/0.9998 at h=2, 0.998/0.996 at h=4), degrading at h=8, T=1.2 (0.90/0.79, K=32).
      a2/a and beta2 themselves are ill-conditioned (bilinear in the frame with the entry h in M)
      and only meaningful where those dot products are ~1; there they agree to 10-25%. The
      furthest any run got into the paper's regime is x = 0.76 (h=8 frozen, T=1.2) vs the
      asymptotics' x_tar >= 2. Evolving parents cannot get there (WKB collapse at t_wkb <
      t(x=2)); the frozen parent can, because K|m| stays ~K and the parent stays resolved:
      ran h=8 frozen T=3.2 (x(T)=2.0, tau=9) at K=32 and K=64 (jobs 11718381/11718380).
      RESULT: x_tar=2 is NOT reachable this way either. On the frozen shear the packet's
      wavenumber grows exponentially, K|m| = 32 -> 7234 and 64 -> 14468 by T (m' = -M^T m with
      the h entry), so the packet leaves the grid (kcut = 171) at t ~ 1.7 / 1.4, before x = 1.1.
      Note the analyticity-strip flag is meaningless for the packet runs (it fits the packet's
      own spectral bump and even goes negative); packet_report.py now uses K|m| < kcut/1.5 for
      the packet's resolved window. Within it the frozen departure at h=8 becomes K-INDEPENDENT:
      t=0.7: 0.28/0.15/0.04 (K=16/32/64), t=1.0: 0.32/0.29/0.15, t=1.3: 0.37/0.50/0.46. The
      finite-K scaling is lost once tau = a t/eps >~ 3, so there is a second, K-independent
      correction to the constant-shear step on this parent. Candidate: the parent's finite size
      R = 1.2 -- the shear stretches the packet envelope along the expanding direction as
      exp(+lambda t), lambda ~ sqrt(a h) = 2.8 at h=8, so by t ~ 0.3 the packet extends past R
      into the region where the parent's shear falls off (chi = exp(-(r/R)^4)); the pressure
      is nonlocal and feeds that back to the origin. Test submitted: frozen h=8 K=32 T=1.6 at
      R = 1.5 and 1.8 (PKT_R, jobs 11718976/77; tag gains _R{R} when R != 1.2). NEGATIVE:
      departure identical to 3 digits for R = 1.2 / 1.5 / 1.8 (t=1.0: 0.286/0.284/0.286,
      t=1.3: 0.503/0.512/0.515). The parent's finite size is not it. Observations so far: at
      fixed tau the K16/K32 departure ratio is the same for every h (tau=1.4: 4.3/3.8/3.2 for
      h=2/4/8; tau=2: 2.0/1.9; tau=2.8: 1.1), so the K-scaling exponent decays smoothly with
      the accumulated strain tau = a t/eps and is gone by tau ~ 3. Note the envelope compression
      is also a pure function of tau, ell_eff = ell exp(-tau) (lambda t = sqrt(ah) t = tau for
      a=1), so the packet's spectral width 1/ell_eff reaches ~30 at tau=2.8 and ~75 at tau=3.8:
      resolution may be lost at large tau independently of K. Convergence checks
      (2026-09-15, jobs 11719998/11719999 N=256 K=16/32 h=8 frozen, 11720000 512 with
      PKT_CFL=0.2; analyzed 2026-09-16, packet_report.md carries N and cfl columns):
        * dt: cfl 0.2 vs 0.4 at 512^3 K=32 identical to 3 digits at every T_DEP time
          (0.007/0.049/0.148/0.286/0.503). Time stepping is not the floor.
        * N: 256 vs 512 agree to 3 digits at t = 0.3 and 0.5 (both K), diverge from
          t ~ 0.7 (K=32: 0.130 vs 0.148) and strongly by t = 1.0 (0.363 vs 0.286).
      VERDICT: the K-independent frozen-parent floor is PHYSICAL for tau <~ 2 (t <= 0.5-0.7
      at h=8) -- a genuine second correction to the constant-shear step, not numerics. The
      t >= 1.0 (tau >= 2.8) departures are NOT N-converged even at 512^3, consistent with
      envelope compression (spectral width 1/ell_eff ~ 30 at tau=2.8) outrunning the grid;
      the K|m| resolved-window criterion misses envelope width, so large-tau numbers need a
      1024^3 check before they mean anything. Physical-floor candidates at tau <~ 2, in order
      of plausibility: higher-order envelope terms in tau (the K-scaling exponent decays
      smoothly with tau), packet self-interaction via its own pressure (alpha-linear, so only
      testable by the closure diagnostic, not amplitude scaling).
      1024^3 check (2026-09-16, jobs 11722378 K=32 / 11722379 K=64, frozen h=8 T=1.6, 16 APUs,
      2.5 h each): t <= 0.7 (tau <= 2) now agrees to 3 digits across THREE resolutions
      (256/512/1024: K=32 0.007/0.049/0.148, K=64 0.001/0.007/0.041) -- the tau <~ 2 floor is
      solid. But t >= 1.0 is still drifting at 1024^3 (K=32 t=1.0: 0.363/0.286/0.330;
      t=1.3: -/0.503/0.343; K=64 t=1.3: 0.455 -> 0.299), NON-monotone in N and shrinking, so
      the earlier "K-independent second correction at tau >~ 3" claim was resolution-
      contaminated at 512^3 and is RETRACTED to: departures at tau >= 2.8 are unconverged at
      every accessible N and trend downward. The regime tau >~ 2.5 on this protocol is
      numerically inaccessible by brute force (2048^3 would buy ~0.2 in tau); settling it
      needs a reformulation (packet in a co-moving rescaled frame) or acceptance of the tau
      boundary. The tau <~ 2 physics (K-scaling exponent decaying with accumulated strain) is
      the trustworthy part and already answers the Phase 2 question.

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
      Files: packet_results_N512_h4_K{16,32}_ell0.6_frozen.npz / .png.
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
      by T). Files: packet_results_N512_h4_K32_ell0.3.npz / .png. Output tags now carry ell
      (`_N{N}_h{h}_K{K}_ell{ell}[_frozen]`); the K32/ell0.6 unfrozen data file was overwritten by
      this run and regenerated as job 11717923 (table bit-identical to job 11716720).
- [x] Pressure-closure diagnostic (2026-09-15, jobs 11718220-22: 512^3 K=16, K=32, K=16 frozen).
      At the fixed point the packet gradient obeys the EXACT equation
      dG' = -(M dG + dG M) - dH, dH = Hess p(0) increment (u(0) = w(0) = 0 by oddness: no
      advection, no parent-curvature term, and the Lagrangian shear IS the origin shear, so
      "redefine the shear" was never a candidate). The modulation ODE is this equation with the
      plane-wave closure dH_wkb = -2 m m^T (m.M dG m)/|m|^4 as its ONLY approximation.
      packet_experiment.py now records Hess p(0) every chunk and prints |dH| vs |dH_wkb|, their
      alignment, the m m^T fraction of dH, the parent's shear-uniformity scale
      L_par = sqrt(|M|/|grad^3 u(0)|) (make_origin_curvature) and the WKB parameter K|m| L_par.
      RESULT: the departure is the closure, and the closure fails because scale separation
      between the packet and the parent collapses at the strip rate.
        * L_par at the origin decays like the analyticity strip: 1.02 (t=0.06) -> 0.076 (t=0.8),
          rate 3.5/time unit vs delta ~ exp(-3.4 t). K|m| meanwhile dips (16 -> 8.5 at t=0.7 for
          K=16 as the ray turns), so K|m| L_par drops below 5 at t=0.36 (K=16) and t=0.58 (K=32)
          -- 0.22 apart = ln 2 / 3.4 -- and below 1 by t~0.8 for both.
        * Closure error |dH - dH_wkb|/|dH|: K=32 holds to t~0.3 (0.02 at t=0, 0.23 at 0.29,
          0.59 at 0.40, 0.85 at 0.57); K=16 never holds (0.25 at t=0, 0.82 at 0.23, 0.95 at 0.40).
          From t~0.5 the measured dH is 1.5-2x the closure, rotated off m m^T (cos 0.3-0.6),
          and comparable to the local term (|dH| 5.3 vs |MdG+dGM| 3.7 at t=0.57, K=16), i.e. a
          dominant term of the gradient equation is wrong -> the ~0.3 departure. Once
          K|m| L_par < 1 both K are equally wrong, which is why the late departure is K- and
          ell-independent. Linear in alpha throughout (dH2/dH1 = 1.99-2.00).
        * Frozen K=16 control: L_par = infinite (shear uniform to 4th order), yet the closure
          error still grows 0.25 -> 0.97 by t=0.7 because the parent shear squeezes the packet
          envelope (ell_eff ~ ell exp(-2t), K ell_eff ~ 2.4 at t=0.7); the finite-K envelope
          correction of the frozen runs. The pressure term is subdominant there (|dH|/|local|
          ~ 0.4), which is why the frozen amplitude departure stays small and vanishes with K.
        * Closure residual at t=0 scales like (K ell)^-4: 0.25 at K ell=9.6, 0.016 at 19.2.
      VERDICT: nothing to fix in the shear. The one-step cascade on this parent is WKB-valid only
      while K|m| L_par(t) >~ 5, and L_par(t) ~ exp(-3.4 t) so each K doubling buys 0.2 time units
      (same logarithmic wall as the resolution). x(T) = 0.54 vs the paper's x_tar >= 2 cannot be
      reached by raising K on a self-steepening parent; the frozen (forced) parent is the regime
      where the step is quantitatively right, which is exactly the forced-construction setting.
      Files: packet_results_N512_h4_K{16,32}_ell0.6.npz, packet_results_N512_h4_K16_ell0.6_frozen.npz
      (regenerated with the closure table; main tables identical to the earlier runs).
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

# Packet-on-parent report: renormalization-step data across (K, eps)

512^3, a=1, beta=0.05, R=1.2, alpha=0.05. ODE = modulation ODE driven by the recorded parent gradient M(t) at the origin. eps = sqrt(a/h). Frozen = parent held by the static force.

## Departure |meas - ODE| / ODE and alignment

| parent | h | eps | K | ell | K ell | dep t=0.3 | dep t=0.5 | dep t=0.7 | dep t=1.0 | align t=0.3 | align t=0.5 | align t=0.7 | align t=1.0 | t_res | t_wkb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| evolving | 2 | 0.707 | 32 | 0.6 | 19.2 |  0.001 |  0.006 |  0.040 |  0.229 |  1.000 |  1.000 |  0.999 |  0.923 |  1.20 |  0.98 |
| evolving | 4 | 0.500 | 16 | 0.6 | 9.6 |  0.038 |  0.187 |  0.315 |  0.512 |  0.999 |  0.954 |  0.707 |  0.626 |  0.80 |  0.40 |
| evolving | 4 | 0.500 | 32 | 0.3 | 9.6 |  0.035 |  0.188 |  0.294 |  0.697 |  0.999 |  0.953 |  0.661 |  0.587 |  0.80 | ----- |
| evolving | 4 | 0.500 | 32 | 0.6 | 19.2 |  0.004 |  0.071 |  0.276 |  0.505 |  1.000 |  0.996 |  0.862 |  0.723 |  0.80 |  0.63 |
| evolving | 8 | 0.354 | 32 | 0.6 | 19.2 |  0.070 |  0.402 |  0.851 |  0.984 |  0.995 |  0.772 |  0.369 | -0.029 |  0.46 |  0.37 |
| frozen | 2 | 0.707 | 16 | 0.6 | 9.6 |  0.010 |  0.028 |  0.060 |  0.134 |  1.000 |  0.999 |  0.997 |  0.984 |  1.20 | ----- |
| frozen | 2 | 0.707 | 32 | 0.6 | 19.2 |  0.001 |  0.003 |  0.008 |  0.031 |  1.000 |  1.000 |  1.000 |  0.999 |  1.20 | ----- |
| frozen | 4 | 0.500 | 16 | 0.6 | 9.6 |  0.020 |  0.063 |  0.137 |  0.258 |  1.000 |  0.997 |  0.982 |  0.897 |  1.20 | ----- |
| frozen | 4 | 0.500 | 32 | 0.6 | 19.2 |  0.002 |  0.010 |  0.036 |  0.126 |  1.000 |  1.000 |  0.999 |  0.986 |  1.20 | ----- |
| frozen | 8 | 0.354 | 16 | 0.6 | 9.6 |  0.048 |  0.155 |  0.281 |  0.317 |  0.998 |  0.977 |  0.897 |  0.597 |  1.20 | ----- |
| frozen | 8 | 0.354 | 32 | 0.6 | 19.2 |  0.007 |  0.049 |  0.148 |  0.286 |  1.000 |  0.998 |  0.982 |  0.838 |  1.20 | ----- |

t_res: parent strip >= 2 dx (from the log). t_wkb: first time K|m| L_par < 5, L_par = sqrt(|M|/|grad^3 u(0)|); the plane-wave pressure closure fails from about there.

## Frame transfer (paper's (4.10)/(4.11)) at t_eval

| parent | h | K | ell | t_eval | x(t_eval) | a2/a ODE | a2/a meas | beta2 ODE | beta2 meas | p2.Mp2 ODE | p2.Mp2 meas | angle(p2,n) ODE | meas | p2.p2 | q2.q2 | rank-1 defect |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| evolving | 2 | 32 | 0.6 | 0.80 | 0.25 | 0.759 | 0.669 | -0.172 | -0.345 | 0.977 | 1.012 | 10.4 | 9.0 | 0.9997 | 0.9994 | 0.104 |
| evolving | 4 | 16 | 0.6 | 0.80 | 0.36 | 2.998 | 0.642 | 0.526 | 0.832 | -2.812 | -5.316 | 54.8 | 83.1 | 0.8811 | 0.7461 | 0.472 |
| evolving | 4 | 32 | 0.3 | 0.80 | 0.36 | 2.998 | 0.367 | 0.526 | 0.865 | -2.812 | -5.367 | 54.8 | 86.0 | 0.8556 | 0.7017 | 0.336 |
| evolving | 4 | 32 | 0.6 | 0.80 | 0.36 | 2.998 | 2.067 | 0.526 | 0.689 | -2.812 | -4.224 | 54.8 | 66.6 | 0.9789 | 0.9299 | 0.543 |
| evolving | 8 | 32 | 0.6 | 0.46 | 0.29 | 4.904 | 4.623 | 0.498 | 0.508 | -0.340 | -2.974 | 36.9 | 47.6 | 0.9827 | 0.9446 | 0.698 |
| frozen | 2 | 16 | 0.6 | 1.20 | 0.38 | 0.217 | 0.179 | -0.394 | -1.217 | -0.030 | -0.020 | 7.4 | 5.9 | 0.9996 | 0.9985 | 0.294 |
| frozen | 2 | 32 | 0.6 | 1.20 | 0.38 | 0.217 | 0.197 | -0.394 | -0.641 | -0.030 | -0.024 | 7.4 | 6.6 | 0.9999 | 0.9998 | 0.071 |
| frozen | 4 | 16 | 0.6 | 1.20 | 0.54 | 0.457 | 0.510 | -0.046 | -0.745 | -0.152 | -0.270 | 14.9 | 20.4 | 0.9954 | 0.9836 | 0.767 |
| frozen | 4 | 32 | 0.6 | 1.20 | 0.54 | 0.457 | 0.349 | -0.046 | -0.864 | -0.152 | -0.093 | 14.9 | 11.4 | 0.9981 | 0.9964 | 0.303 |
| frozen | 8 | 16 | 0.6 | 1.20 | 0.76 | 0.901 | 0.085 | -0.030 | 0.822 | -1.069 | -2.786 | 36.6 | 87.1 | 0.6366 | 0.4391 | 0.422 |
| frozen | 8 | 32 | 0.6 | 1.20 | 0.76 | 0.901 | 0.589 | -0.030 | 0.344 | -1.069 | -2.242 | 36.6 | 62.3 | 0.9015 | 0.7896 | 0.782 |

a2 = p2.M q2, beta2 = (n2.M q2)/a2 with (p2, q2, n2) the next generation's frame: from the ODE (m/|m|, v/|v|) and from the leading singular pair of the measured dG. angle(p2, n) = how far the ray turned from n toward p. The paper's asymptotics assume x_tar >= 2. Conditioning: a2 and beta2 are bilinear in the frame vectors and M has the entry h, so a frame error of angle theta moves a2 by ~h theta and beta2 (a ratio of two small numbers) by more; p2.p2 and q2.q2 are the robust measures of the frame transfer, the a2/beta2 columns are only meaningful where those are ~1.

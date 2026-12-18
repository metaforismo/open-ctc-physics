# Certified Results — Authoritative Reference

This document is the single source of truth for all numerical and analytical results
reported in the papers of this repository. Every number below was produced by a real,
completed Python (NumPy) run during the research sessions, or is an exact closed-form
derivation checked against those runs. Unverified speculation and superseded intermediate
values are excluded.

Repository: `github.com/metaforismo/open-ctc-physics` — December 2026.

---

## Part A — Noisy P-CTC discrimination (Paper 1)

### A.1 Optimal P-CTC discriminator for |0> vs |+>

Linear operator L = [[1, -1], [0, sqrt(2)]], mapping |0> -> |0>, |+> -> |1>.
Singular values: s_max = sqrt(2+sqrt(2)), s_min = sqrt(2-sqrt(2)).
cos(theta) = s_min/s_max = sqrt(2) - 1;  sin^2(theta) = 2(sqrt(2)-1).

SVD: L = W diag(s_max, s_min) V^dagger. Define
  U0 = W diag(1, e^{+i theta}) V^dagger,  U1 = W diag(1, e^{-i theta}) V^dagger,
  U_AB = U0 ⊗ |0><0|_B + U1 ⊗ |1><1|_B.

Noiseless P-CTC (K_0 = I): M_0 = (U0+U1)/2 = L/s_max, perfect (100%) discrimination,
post-selection P_post(0) = 1/s_max^2 = (2 - sqrt(2))/2 = 1 - 1/sqrt(2) ~ 29.29%
(this coincides with the Ivanovic-Dieks-Peres non-ambiguous discrimination limit).

### A.2 Depolarizing noise D_p: exact results

Kraus: K_0 = sqrt(1-3p/4) I, K_1 = sqrt(p/4) X, K_2 = sqrt(p/4) Y, K_3 = sqrt(p/4) Z.
Because U_AB is diagonal in the Z basis of B: M_1 = 0 and M_2 = 0 identically
(bit-flip X and Y errors on the CTC wire are annihilated by post-selection).
Only Z errors pass, through a rank-1 operator M_3 proportional to sin(theta)|w1><v1|.

Exact results (verified numerically to <= 2.2e-16):
- P_post(p) = (2 - sqrt(2))/2 - p (3 - 2 sqrt(2))/4
- Trace distance D_P-CTC(p) = 1/2 ||rho_out(0) - rho_out(+)||_1 = (4 - 3p)/(4 + (sqrt(2)-2) p)
- Threshold to beat the Helstrom bound (D > 1/sqrt(2)):
      p_c^{P-CTC} = (6 - 2 sqrt(2))/7 ~ 45.31%

Numerical certificate table (run: pctc discrimination script):

| p      | err(P_post) | D (numeric) | D (analytic) |
|--------|-------------|-------------|--------------|
| 0.0    | 1.67e-16    | 1.000000    | 1.000000     |
| 0.1    | 2.22e-16    | 0.938748    | 0.938748     |
| 0.25   | 1.11e-16    | 0.843377    | 0.843377     |
| 0.45308| 1.67e-16    | 0.707107    | 0.707107     |
| 0.7    | 1.11e-16    | 0.529255    | 0.529255     |
| 1.0    | 1.39e-16    | 0.292893    | 0.292893     |

Note: at p = 1 the CTC wire is cut and the surviving probability equals the
overlap of the maximally entangled state with I/4: P_post(1) = 1/4 (exact).

### A.3 Comparison thresholds (1 qubit CTC, depolarizing D_p)

| Architecture                              | Threshold p_c            |
|-------------------------------------------|--------------------------|
| D-CTC, reading register B after the noise | 3 - 2 sqrt(2) ~ 17.16%   |
| D-CTC, reading register A before noise    | sqrt(2) - 1   ~ 41.42%   |
| P-CTC (Z-controlled U_AB)                 | (6-2 sqrt(2))/7 ~ 45.31% |

### A.4 Purely classical P-CTC and the k-bit theorem

U_AB = SWAP_AB[(XH)_A ⊗ |0><0|_B + I_A ⊗ |1><1|_B] with complete dephasing in the
loop (K_0 = |0><0|, K_1 = |1><1|). Using Tr_B[(I⊗K) SWAP (P⊗Q)] = QKP:
  M_0 = (1/2) |0><-|,  M_1 = (1/2) |1><1|.
Then M_0|+> = 0 and M_1|0> = 0: perfect discrimination with a fully classical P-CTC.

k parallel wires with binary symmetric noise BSC(q), odd repetition code,
q_eff(k) = sum_{w>k/2} C(k,w) q^w (1-q)^{k-w}:
- Naive post-selection on all k wires: P_post(k) = 2^{-k} (1/2 + q_eff(k)),
  P_succ(k) = (1 + q_eff)/(1 + 2 q_eff) -> 1 as k -> infinity.
- Encoded (decode by majority before post-selection, post-select 1 logical bit):
  P_post(k) = 1/4 + q_eff(k)/2 -> 1/4 (O(1)), P_succ(k) -> 1.
Conclusion: a physical P-CTC has no non-trivial noise threshold (any channel
capacity > 0 suffices with error correction); a simulated P-CTC must post-select
Omega(n) logical bits and pays P_post = 2^{-Omega(n)}.

---

## Part B — Thermodynamics of open CTCs (Paper 1)

### B.1 Open D-CTC circuit vs Gavassino (2024)

Circuit: registers A (input), M (permanent memory), E (bath), B (CTC).
Lab unitary U_CR on (A,M,E,B): C-(XH) on A by B; CNOT A->M (copy to memory);
SWAP E<->B (discharge noisy B(0) into bath E, inject fresh |0>_E); CNOT A->B
(copy new bit into the wormhole). Wormhole: BSC(q) channel, fixed point
alpha_0 = 1/(1+2q), P_0 = (1+q)/(1+2q).

Numerical certificate table (run: open D-CTC script; identity error <= 2.2e-16):

| q     | dS_wormhole (= S_B0 - S_Btau) | I(X:M)  | Holevo chi |
|-------|-------------------------------|---------|------------|
| 0.020 | +0.09809 (>0)                 | 0.8629  | 0.6009     |
| 0.050 | +0.17273 (>0)                 | 0.7332  | 0.6009     |
| 0.094 | +0.23102 (>0)                 | 0.6009  | 0.6009     |
| 0.150 | +0.26340 (>0)                 | 0.4841  | 0.6009     |
| 0.300 | +0.25822 (>0)                 | 0.3038  | 0.6009     |

- S_B(0) = H2(1/(1+2q)); S_B(tau) = H2((1+q)/(1+2q)); H2 strictly decreasing on (1/2,1)
  implies dS_wormhole > 0 for every 0 < q < 1/2: inside the wormhole the thermodynamic
  arrow of time never reverses. The loop periodicity closes on the lab segment
  [0, tau] because the chronological lab acts as a Landauer refrigerator,
  discharging the noisy bit B(0) into E and re-injecting a more ordered bit.
- Exact entropy identity (verified to 1e-16):
    dS_CR = dS_wormhole + I(CR_out : B_tau)
- Memory M is never erased and correlates with X:
    I(X:M) = 1 - H2(q/(1+2q)).
  Holevo bound for the ensemble {(1/2,|0>), (1/2,|+>)}:
    chi = H2((2 - sqrt(2))/4) ~ 0.6009 bits.
  I(X:M) exceeds chi for q < 9.4% (single wire), and approaches 1 bit for any
  q < 50% with a k-wire repetition code.

### B.2 Thermodynamic separation: Open D-CTC vs Open P-CTC

Same gate U_AB = CZ = diag(1,1,1,-1), same input rho_in = I/2, no external bath:
- Open D-CTC: rho_out = I/2; dS_CR = +0.000000 bits.
- Open P-CTC: M = (1/2) Tr_B(CZ) = (I+Z)/2 = |0><0|;
  rhotilde = (1/2)|0><0|, P_post = 1/2, rho_out = |0><0|;
  dS_CR = -1.000000 bits.
A P-CTC cools a qubit from T = infinity to T = 0 with no external bath; the
thermodynamic price is the post-selection rarity, -ln P_post.

### B.3 Universal sub-unitality (any CPTP channel, any U_AB)

Theorem: Phi(I_A) = sum_mu M_mu M_mu^dagger <= I_A for every unitary U_AB and every
CPTP channel N_B = sum_mu K_mu . K_mu^dagger.
Proof: Stinespring projection on the maximally entangled state (|Phi+><Phi+| <= I),
cyclicity Tr_B(sum K K^dagger) = d_B.
Consequence (min-entropy bound):  H_min(rho_out) >= H_min(rho_in) + log2 P_post.
Note: the naive von Neumann bound dS >= log2 P_post can fail on non-uniform states;
min-entropy is the protected quantity.

Numerical certificate (200 random non-unital channels, d_A = 3, d_B = 2):
- max eig(N_B(I_B)) = 1.970292 > 1  (channels genuinely non-unital)
- max eig(Phi(I_A)) = 0.481078945644 <= 1
- min margin H_min(rho_out) - (H_min(rho_in) + log2 P_post) = +1.680 >= 0

### B.4 Master weighted contraction inequality (no detailed balance needed)

Let sigma_A, sigma_B > 0 and assume the product-symmetry
    (sigma_A^{-1/2} ⊗ sigma_B^{-1/2}) U_AB (sigma_A^{1/2} ⊗ sigma_B^{1/2}) = U_AB.
Then
    sigma_A^{-1/2} Phi(sigma_A) sigma_A^{-1/2}
        <= [ (1/d_B) Tr_B( sigma_B^{-1} N_B(sigma_B) ) ] I_A.
Corollaries:
1) sigma = I: universal sub-unitality (B.3).
2) sigma_A = tau_W, sigma_B = tau_B with N_B(tau_B) = tau_B (Gibbs-preserving,
   WITHOUT detailed balance): Phi(tau_W) <= tau_W, hence the single-shot law
    D_max(rho_out || tau_W) <= D_max(rho_in || tau_W) - ln P_post.
Numerical certificate (100 random 3-level Gibbs-preserving channels with cyclic
asymmetric flow; detailed balance violated in every sample):
- min DB violation = 0.00506 > 0
- eig_max in [0.155440, 0.303299], all <= 1
- exact saturation for N = identity, U = I:  eig_max = 1.000000000000 (machine exact)

### B.5 First Law shift and exact Carnot-Sagawa-Ueda theorem

Assume [U_AB, H_A + H_B] = 0 and jump operators with [H_B, K_mu] = dE_mu K_mu.
Then [H_A, M_mu] = dE_mu M_mu (every jump mu changes E_A by dE_mu and deposits
Q_W(mu) = -dE_mu in the wormhole bath).

Theorem B1 (modified first law):
    dE_A = Q_from_W + dE_post,
    dE_post = Tr(H_A rho_A Phi^dagger(I_A)) / P_post - Tr(H_A rho_A).
Numerical certificate (200 random GAD channels + random energy-preserving U_AB):
- max |dE_A - (Q_from_W + dE_post)| = 3.33e-16
- max |dE_post| = 0.6254  (selection energy is large and real)

Theorem B2 (exact Carnot-Sagawa-Ueda bound, zero anomaly):
    W_ext <= (1 - T_A/T_W) Q_from_W + T_A (-ln P_post).
Proof in 4 lines: common eigenbasis of rho_out and H_A; conditional heat-jump
distribution q(mu|k); Jensen applied to exp(-x) with the thermal sub-invariance
R(beta_W) <= I_A (a corollary of the Master Inequality).
Numerical certificate (200 random channels above):
- max [ beta_A W_ext - (beta_A - beta_W) Q_from_W + ln P_post ] = -4.986e-09 <= 0
- saturation for CZ: LHS = +5.551e-17 (exact zero)
- exact identity beta*dF + ln P_post = sum_k mu_k ln f_k verified to < 1e-12;
  on 200 test channels max (beta*dF + ln P_post) = -8.461e-01.

Saturation of B2 happens when R(beta_W) is a projector and every level k receives a
single jump value dE (zero Jensen variance). There is NO Carnot anomaly: the
post-selection cost -ln P_post covers the selection-energy shift dE_post exactly.

---

## Part C — Optimal control and nonlinearity detection (Paper 2)

Model: Bloch equations with deterministic nonlinearity eps and dephasing gamma = 1/T2
(gamma = 1 units), relaxation alpha = T2/T1:
  dx/dt = -2 eps z y - gamma x
  dy/dt =  2 eps z x - 2 w(t) z - gamma y
  dz/dt =  2 w(t) y - alpha gamma z
Ensemble-average signal: delta(t) = half-difference of the two branches (+r0, -r0),
computed with RK4 (2 substeps) at eps = 1e-5; signals reported as ||delta||/eps.

### C.1 Exact free solution and ideal separatrix

- Ideal resonance w = eps/2 (no decoherence): x(t) = tanh^2(eps t).
  RK4 certificate: max error 2.37e-14 over t in [0, 4/eps]; x(4/eps) = 0.998659.
- Free decay at +-45 deg bases (orthogonal pair n± = (x +- z)/sqrt(2)):
  Delta_free(alpha) = 2 (1+alpha)^{-(1 + 1/alpha)} (peak at t = ln(1+alpha)/alpha).
  Values: alpha = 0: 2/e = 0.73575888; 0.05: 0.71788473; 0.20: 0.66979595;
  0.50: 16/27 = 0.59259259; 1.00: 0.50000000.  (Exact formula, matches all runs.)
- Single ensemble, free +45 deg: 1/e = 0.367879.

### C.2 Optimal 1D control (exact Pontryagin) and Zeno-detuned pumping

- Exact Pontryagin control (pure dephasing): w*(t) = (1/2 T2) sech((T - t)/T2),
  giving x(T)/eps = (1 - e^{-2T/T2})/2 -> 1/2.
  RK4 certificate (rel. errors ~ 5e-11):
    T=0.5: 0.31606028; T=1.0: 0.43233236; T=2.0: 0.49084218; T=4.0: 0.49983227.
- Constant-drive saturated protocol (population readout <sigma_z>, detuning Delta):
  delta_z(t) = -[8 Delta T2/(1 + 4 Delta^2 T2^2)] eps T2 (e^{-Gamma t} - e^{-2 Gamma t}),
  Gamma = 4 w^2/(1 + 4 Delta^2), peak at t* = ln 2 / (2 w^2 T2).
  Certificate (Delta = 0.5/T2, w = 0.04/T2): |delta_z|max = 0.499204 at t = 217.6 T2;
  control ensemble (+-45 deg input) gives only -0.000397.
- Constant-drive (w, Delta) global sweep (fine grid, scalar engine):
  best single-ensemble ||delta_EZ|| = 0.501882 (w = 0.350, Delta = 0.500);
  best 2-ensemble contrast ||delta_EZ - delta_EX|| = 0.555622 (w = 0.700, Delta = 1.200).
- Fixed-drive dephasing sweep (u = 4w/gamma, gamma = 1/T2; script 07):
  u = 1 (critical): 0.470496 (matches the closed form (3+sqrt6)e^{-sqrt6} = 0.470496);
  u = sqrt(2): 0.481637 (t_opt = 1.895 T2); global optimum u_opt = 1.300 (w = 0.325/T2):
  0.482362 at t = 2.022 T2. Fixed-drive protocols stay well below the 1D
  Pontryagin bound 0.500.

### C.3 Strong-drive secular limit and magic angle

Secular formula (Omega = 2 sqrt(w^2 + Delta^2) >> 1/T2), with x = sin^2(alpha),
tan(alpha) = w/Delta:
  |delta_2|max(x) = [2 sqrt(x(1-x)) |2 - 3x| / (2 + x)] *
                   ((2-x)/(2+x))^{ (2-x)/(2x) } eps T2.
Global maximum of the constant-drive protocol in this limit is ~ 0.20 eps T2 near x ~ 0.24
(so large detuning dies: the constant-drive optimum sits at Omega ~ O(1/T2)).
Magic angle: 3 cos^2(alpha) - 1 = 0 at sin^2(alpha) = 2/3, alpha = 54.74 deg,
w = sqrt(2) Delta: the nonlinearity is cancelled to first order.
Certificate at Omega = 40 (midpoint RK2 certificate at T = 8, dt = 0.002, as in
the original run; RK4 agrees to ~0.3%): x = 0.25: 0.21000 (numeric) vs 0.19964 (secular);
x = 2/3: 0.03150 vs 0.00000; x = 0.85: 0.08032 vs 0.07459.
Sign inversion: for the E_X ensemble delta points opposite to E_Z (detuned regime),
which is why contrasts can exceed single-ensemble signals.

### C.4 3D control: ceiling, bootstrap tax, GRAPE results

- Universal 3D ceiling (pure dephasing): ||delta(T)|| <= (1/sqrt(2)) sqrt(1 - r(T)^4)
  <= 1/sqrt(2) eps T2 ~ 0.707107 eps T2.
- Bootstrap tax: saturating delta_z^2 -> 1/2 requires entering the saturation
  manifold with u_0 = sqrt(1.25) - 1 ~ 0.118 (delta_z ~ 0.344 at r = 1) — impossible
  from delta(0) = 0. Hence the true 3D supremum C* lies strictly inside
  (0.546..., 0.7071...) for any real protocol.
- GRAPE (scalar-engine, adjoint-gradient; self-check of gradient vs finite
  differences: 4.20e-05):
  - P1 single ensemble: best nonlinear value 0.557891 (T = 7.0; two-engine
    agreement: linear 0.557854 vs nonlinear 0.557891, gap 3.7e-5).
    Also: T = 4.0: 0.546245 (lab-frame RK4 verification: 0.546250); T = 2.5: 0.519377 (RK4: 0.519388).
    => +11.6% over the 1D Pontryagin bound 0.500, +51.6% over free 1/e.
  - P2 2-ensemble contrast: free +-45 deg = 0.735759 (exact 2/e);
    1D Omega_x(t) optimum = 0.740436 (T = 3.0; +0.64% over free);
    full 3D optimum on +-45 deg = 0.740161 (T = 5.5);
    full 3D on (Z,X) = 0.563474 (nonlinear; ignore the linearized 6.288 artifact,
    see C.6).
- Quadratic analysis of small constant drive on P2:
  ||D(T)||^2 = 4 T^2 e^{-2T} + u0^2 c2(T),
  c2(T) = 4(1 - (1+T)e^{-T})^2 - 8 T e^{-T}(1 - 2T e^{-T} - e^{-2T}).
  c2(1.0) = -0.10008 < 0 (drive hurts at T = 1);
  c2(1.5) = +0.03015 > 0 (drive helps for T >~ 0.6).
  Mechanism: the free D_y(t) = 2 t e^{-t} exceeds the minimum-dissipation ridge
  e^{-t} after t > 0.5 T2; a weak drive parks some D_y into the non-decaying D_z.

### C.5 Teorema C2: free +-45 deg is a strict local maximum (any 1D control)

For any 1D control Omega_y(t) in the xz plane (alpha = 0), the first-order
correction to the contrast vanishes identically, D_y^(1)(T) = 0, and the
second-order correction is
  D_y^(2)(T) = -4 e^{-T} < g, (I - K_T) g >,
where K_T is the integral operator with Green kernel K_T(t,tau) = e^{-|t-tau|}
on [0,T] and g(t) = e^t f(t).
Eigenvalue problem: (K_T g)'' = K_T g - 2 g with g'(0) = g(0), g'(T) = -g(T);
max eigenvalue lambda_max(T) = 2/(1+k^2) with k the smallest positive root of
  k tan(k T / 2) = 1.
At T = T2 = 1: k = 1.30654, lambda_max(1) = 0.7388 < 1, so
D_y^(2)(1) <= -(1.045/e) ||g||_2^2 < 0: the free decay is a strict local max.
Instability onset only at T_c = pi/2 ~ 1.5708 (lambda_max = 1), long after the
free peak 2 T e^{-T} has decayed to 0.653.
Numerical check: max eigenvalue of the discretized K_T kernel on [0,1]
(N = 400, rectangle sum): 0.740154 vs analytic 0.738811 (O(1/N) discretization gap).

### C.6 T1 finite: isotropy theorem and survival table

- Isotropic limit theorem (alpha = 1): for ANY 3D control, ||delta|| <= 1/4 eps T2
  (single ensemble) and ||delta_1 - delta_2|| <= 1/2 eps T2 (contrast); free +-45 deg
  saturates 100% of the contrast bound at alpha = 1.
- Survival table (scalar-engine GRAPE, T optimized per alpha):
  alpha | Free +-45 | P1-1D(EZ) | P1-3D(EZ) | P2-3D(+-45)
  0.00  | 0.73576    | 0.49977   | 0.55273   | 0.74012
  0.05  | 0.71788    | 0.43710   | 0.44971   | 0.71951
  0.20  | 0.66980    | 0.35873   | 0.36015   | 0.66982
  0.50  | 0.59259    | 0.29279   | 0.29536   | 0.59361
  1.00  | 0.50000    | 0.23370   | 0.23757   | 0.50153*
  (*) the 0.50153 entry is the linearized (RK2) forward model of the optimizer; it
  sits 3e-3 above the exact bound 1/2 due to RK2 rotation instability
  |R_RK2(i theta)|^2 = 1 + theta^4/4 (see C.7). The exact bound 0.5 holds; nonlinear
  verification stays within it. In every row P2-3D >= Free (required, since Omega = 0
  is an admissible control).
- The advantage of 3D control over free +-45 deg exists only for T1 > T2 (anisotropic
  decoherence opens a slowly-decaying z-memory); at alpha = 1 the free +-45 deg protocol
  is already globally optimal.

### C.7 Numerical integrity notes (must be stated in the paper)

1. RK2 (midpoint) propagation is unconditionally unstable for pure rotations:
   |R_RK2(i theta)|^2 = 1 + theta^4/4 > 1. This produced one impossible raw optimizer
   value (lin = 6.288071 in the (Z,X) 3D contrast); the physical nonlinear RK4 value
   of the same control problem is 0.563474. All headline numbers above were
   re-verified with RK4 (2 substeps) on the full nonlinear Bloch equations
   (agreement to <= 1e-4 where both engines apply).
2. For publication-quality figures, replace RK2 with an exact Rodrigues (Strang
   splitting) propagator: exact rotation exp([Omega x] dt) plus exact diagonal damping
   diag(e^{-dt}, e^{-dt}, e^{-alpha dt}); then ||R|| = 1 to machine precision for any
   ||Omega||.
3. The tabulated K_T eigenvalue differs from the analytic 0.7388 by +0.0013 solely due
   to the rectangular Riemann sum over N = 400 points (O(1/N)).

### C.8 Experimental reach (Schrodinger-Newton scenario)

Detection scaling for P1 amplification (signal 0.482 eps T2 at 5 sigma over shot noise
1/sqrt(N)):  eps_min ~ 5/(0.482 T2 sqrt(N)) ~ 10.4/(T2 sqrt(N)).
For the P2 passive protocol (2/e baseline): eps_min ~ 6.8/(T2 sqrt(N)).

| Sphere radius R | mass m        | eps_SN/2pi? (rate)    | signal (T2=1s)        | N for 5 sigma |
|-----------------|---------------|------------------------|------------------------|---------------|
| 100 nm          | 8.4e-18 kg    | 4.5e-4 rad/s          | 2.2e-4                | ~5e8          |
| 230 nm          | 1.0e-16 kg    | 2.8e-2 rad/s          | 1.3e-2 (~1.3%)        | ~1.4e5        |
| 500 nm          | 1.0e-15 kg    | 1.3 rad/s             | non-perturbative      | <100          |

(eps_SN/hbar = G m^2/(hbar R), scaling ~ R^5 at fixed density; note eps_SN/2pi
column reported as angular rate in the source material.)

---

## External literature to cite (from the source conversation)

- M. S. Morris, K. S. Thorne, U. Yurtsever, PRL 61, 1446 (1988)
- D. Deutsch, PRD 44, 3197 (1991) (D-CTC)
- S. Lloyd et al., PRL 106, 040403 (2011) (P-CTC); Lloyd, PRL 105, 100502 (2010)
- G. Svetlichny, arXiv:0902.4898
- L. Gavassino, Class. Quantum Grav. (2024) — memory erasure on a CTC
- K. Ji, M. M. Wilde, S. Lloyd (2026) — bandwidth of noisy backward-in-time channels
- D. R. M. Arvidsson-Shukur, A. G. McConnell, N. Yunger Halpern, PRL (2023) — P-CTC metrology
- S. N. Morapakula, K. Ikeda, arXiv:2607.27473 — CTC decoding on quantum hardware
- D. Angulo, K. Thompson, A. Steinberg et al., PRL (2026) — negative weak values for time
- N. Gisin, Phys. Lett. A 143, 1 (1990); J. Polchinski, PRL 66, 397 (1991)
- S. Weinberg, PRL 62, 485 (1989); Ann. Phys. 194, 336 (1989)
- L. S. Pontryagin et al., The Mathematical Theory of Optimal Processes (1962)
- N. Khaneja et al., J. Magn. Reson. 172, 296 (2005) (GRAPE)
- C. W. Helstrom (1976); I. D. Ivanovic (1987); D. Dieks (1988); A. Peres (1988)
- T. Sagawa, M. Ueda, PRL 100, 080403 (2008); PRL 104, 090602 (2010)
- S. W. Hawking, PRD 46, 603 (1992) (chronology protection)
- M. M. Wilde, Quantum Information Theory (CUP 2017)
- M. A. Nielsen, I. L. Chuang (CUP 2000)

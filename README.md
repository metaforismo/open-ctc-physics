# Open CTC Physics

Independent research repository containing two papers and the full numerical
verification suite on (i) the thermodynamics of open, noisy closed timelike
curves — D-CTC vs P-CTC separation, memory preservation, and an exact second
law — and (ii) optimal control limits for detecting quantum nonlinearities
under decoherence — the Pontryagin bound, 3D control, and two-ensemble
contrast.

## Repository layout

```
open-ctc-physics/
├── papers/
│   ├── 01-open-ctc-thermodynamics/
│   └── 02-nonlinearity-detection/
├── code/
│   └── verification/
└── docs/
    └── CERTIFIED_RESULTS.md
```

## Papers

### 01 — The Thermodynamics of Open, Noisy Closed Timelike Curves: Memory Preservation, an Exact Second Law, and D-CTC/P-CTC Separation

Establishes that open D-CTC circuits preserve a permanent memory register that
is never erased, and that inside the wormhole the thermodynamic arrow of time
never reverses. Derives a universal sub-unitality theorem, a master weighted
contraction inequality that needs no detailed balance, a modified first law,
and an exact Carnot–Sagawa–Ueda bound with zero anomaly, separating D-CTC
(0 bit) from P-CTC (−1 bit) thermodynamically.

Source: [papers/01-open-ctc-thermodynamics/main.tex](papers/01-open-ctc-thermodynamics/main.tex) — prebuilt [main.pdf](papers/01-open-ctc-thermodynamics/main.pdf) included (22 pages)

### 02 — Optimal Control Limits for Detecting Quantum Nonlinearities under Anisotropic Decoherence

Solves the optimal-control problem for detecting a deterministic nonlinear
modification of quantum mechanics in a decohering two-level probe: the exact
1D Pontryagin control, the 3D GRAPE protocol that beats it by +11.6%, the
strict-local-maximum theorem for the free two-ensemble contrast, and the
isotropy theorem at T1 = T2. Includes experimental reach estimates for a
Schrödinger–Newton scenario.

Source: [papers/02-nonlinearity-detection/main.tex](papers/02-nonlinearity-detection/main.tex) — prebuilt [main.pdf](papers/02-nonlinearity-detection/main.pdf) included (20 pages)

## Key certified results

All numbers below are certified in [docs/CERTIFIED_RESULTS.md](docs/CERTIFIED_RESULTS.md).

- **P-CTC noise threshold** `p_c = (6 − 2√2)/7 ≈ 45.31%` — the P-CTC
  discriminator beats the Helstrom bound up to this depolarizing level,
  benefiting from exact X/Y error annihilation (`M_1 = M_2 = 0`).
- **D-CTC thresholds** `3 − 2√2 ≈ 17.16%` (reading register B after the
  noise) and `√2 − 1 ≈ 41.42%` (reading register A before the noise).
- **Perfect discrimination with a purely classical P-CTC** (complete
  dephasing in the loop, classical gates only).
- **Open D-CTC beats Gavassino memory erasure**: `dS_wormhole > 0` for all
  `0 < q < 1/2`; Holevo violation `I(X:M) > 0.6009` bits for `q < 9.4%`;
  exact entropy identity verified to `1e-16`.
- **Thermodynamic separation**: open D-CTC `dS_CR = 0` bit vs open P-CTC
  `dS_CR = −1` bit (with `P_post = 1/2`).
- **Universal sub-unitality** `Φ(I) ≤ I` for all CPTP channels and any
  `U_AB` (certificate: `0.481078945644 ≤ 1`).
- **Master weighted contraction inequality** without detailed balance
  (min detailed-balance violation `0.00506`; saturation exactly
  `1.000000000000` for the identity channel).
- **Modified first law** `dE_A = Q + dE_post` (error `3.33e-16`, max
  `|dE_post| = 0.6254`) **and exact Carnot–Sagawa–Ueda bound with zero
  anomaly** (max LHS `−4.986e-09`; saturation `5.551e-17`).
- **Exact 1D Pontryagin control**
  `w*(t) = (1/2 T2) sech((T − t)/T2)` giving `0.5 ε T2`
  (RK4 certificate `~5e-11`).
- **3D GRAPE breaks the 1D bound**: `0.557891 ε T2` (+11.6%).
- **Free ±45° two-ensemble contrast** `2/e = 0.73575888` with a
  strict-local-maximum theorem (`K_T` spectrum `0.7388 < 1`) and a
  `T1`-finite survival table.
- **Isotropy theorem** (T1 = T2): `1/4 ε T2` single-ensemble and
  `1/2 ε T2` contrast, saturated by the free ±45° protocol.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r code/verification/requirements.txt
python3 code/verification/<script>.py
```

The tests need NumPy only. Total runtime of the full suite is a few minutes;
some GRAPE scripts take tens of seconds.

## Script map

| Script | Purpose | Certified results |
|---|---|---|
| `01_pctc_noise_discrimination.py` | Optimal P-CTC discriminator under depolarizing noise (thresholds, classical P-CTC, k-bit code) | [Part A](docs/CERTIFIED_RESULTS.md#part-a--noisy-p-ctc-discrimination-paper-1) |
| `02_open_dctc_thermodynamics.py` | Open D-CTC circuit: wormhole entropy, memory mutual information, Holevo bound | [Part B.1-B.2](docs/CERTIFIED_RESULTS.md#part-b--thermodynamics-of-open-ctcs-paper-1) |
| `03_master_inequality_and_formulas.py` | Master weighted contraction without detailed balance + analytic formulas (free contrast, K_T, separatrix, secular/magic angle) | [B.4](docs/CERTIFIED_RESULTS.md#b4-master-weighted-contraction-inequality-no-detailed-balance-needed) + [C.1-C.3](docs/CERTIFIED_RESULTS.md#part-c--optimal-control-and-nonlinearity-detection-paper-2) |
| `04_grape_p1_p2_t1.py` | GRAPE optimal control: P1 single ensemble, P2 two-ensemble contrast, T1 survival table | [C.4, C.6](docs/CERTIFIED_RESULTS.md#part-c--optimal-control-and-nonlinearity-detection-paper-2) |
| `05_grape_heavy_sections.py` | Heavy reruns of the P2 contrasts and the T1 survival table | [C.4, C.6](docs/CERTIFIED_RESULTS.md#part-c--optimal-control-and-nonlinearity-detection-paper-2) |
| `06_p1_two_engine_check.py` | Two-engine cross-check of P1: linear vs nonlinear propagation agreement | [C.4](docs/CERTIFIED_RESULTS.md#c4-3d-control-ceiling-bootstrap-tax-grape-results) |
| `07_subunitality_and_second_law.py` | D-CTC/P-CTC separation, universal sub-unitality, single-shot βΔF second law, drive sweep | [B.2-B.4](docs/CERTIFIED_RESULTS.md#part-b--thermodynamics-of-open-ctcs-paper-1) |
| `08_pontryagin_and_zeno.py` | Exact 1D Pontryagin control, Zeno-detuned pumping, constant-drive 2D sweep | [C.2-C.3](docs/CERTIFIED_RESULTS.md#part-c--optimal-control-and-nonlinearity-detection-paper-2) |
| `09_b1_b2_carnot.py` | Modified first law (B1) and exact Carnot-Sagawa-Ueda bound (B2) | [B.5](docs/CERTIFIED_RESULTS.md#b5-first-law-shift-and-exact-carnot-sagawa-ueda-theorem) |

See [code/verification/README.md](code/verification/README.md) for expected
outputs and runtimes.

## Numerical integrity

All headline numbers are re-verified with RK4 (2-substep) nonlinear
propagation. One reported optimizer artifact (`lin = 6.288071`) is explained
by the unconditional RK2 rotation instability `|R_RK2|² = 1 + θ⁴/4`; the
physical value is `0.563474`. See
[docs/CERTIFIED_RESULTS.md, C.7](docs/CERTIFIED_RESULTS.md#c7-numerical-integrity-notes-must-be-stated-in-the-paper).

## Citation

If you use this repository, please cite it using [CITATION.cff](CITATION.cff).

## License

Two-license scheme (see [LICENSES.md](LICENSES.md)): code is MIT
([LICENSE](LICENSE)); papers and documentation are CC BY 4.0,
© 2026 Francesco Giannicola.

## Author

Francesco Giannicola (GitHub: [metaforismo](https://github.com/metaforismo)),
December 2026.

This research was developed with AI assistance (models: DeepSeek V4.1 Flash
and GLM 5.3 via Regolo/OpenCode) with machine-verified numerical certificates.

**Disclaimer:** Independent research. Not peer-reviewed.

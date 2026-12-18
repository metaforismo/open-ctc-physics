# Verification suite

Numerical verification of the certified results reported in
[../../docs/CERTIFIED_RESULTS.md](../../docs/CERTIFIED_RESULTS.md).
Every script is self-contained, uses NumPy only, and prints its certificate
tables directly. All outputs below were reproduced by running the scripts in
this directory.

## Requirements

- Python >= 3.10
- NumPy is the only dependency: `pip install -r requirements.txt`

## How to run

```bash
python3 <script>.py
```

| Script | Covers | Key expected outputs | Runtime |
|---|---|---|---|
| `01_pctc_noise_discrimination.py` | Paper 1, A.1–A.4: noisy P-CTC discrimination, classical P-CTC, k-bit code | `P_post(p)`, `D(p)` and threshold `p_c = (6−2√2)/7 ≈ 45.31%` (agree to ≤ 2.2e-16); `M_1 = M_2 = 0` exact; classical P-CTC perfect discrimination; `P_succ(k) → 1` | ~1 s |
| `02_open_dctc_thermodynamics.py` | Paper 1, B.1: open D-CTC vs Gavassino | `dS_wormhole > 0` for all q (e.g. `+0.09809` at q = 0.020); entropy identity error ≤ 2.2e-16; `I(X:M)` vs Holevo `0.6009` (e.g. `0.8629` at q = 0.02) | ~2 s |
| `03_master_inequality_and_formulas.py` | Paper 1, B.4 (Master inequality) + Paper 2, C.1–C.3 formulas | `eig_max ∈ [0.155440, 0.303299] ≤ 1` on 100 non-DB channels, saturation `1.000000000000`; `Δfree(α)` values (`0.73575888` … `0.50000000`); `K_T` max eig `0.740154`; separatrix RK4 error `2.37e-14`; secular checks at Ω = 40 (magic angle `0.03145` vs `0.00000`) | ~1 s |
| `04_grape_p1_p2_t1.py` | Paper 2, C.4 & C.6: GRAPE P1/P2 + T1 table | P1 3D `0.543808` nonlinear (linear `0.576410`, T = 5); free ±45° `0.735759`; 1D `0.740436`; 3D ±45° `0.740161`; Z/X `0.563474` (ignore linearized `6.288` artifact); full T1 survival table | ~18 s |
| `05_grape_heavy_sections.py` | Paper 2, C.4 & C.6: heavy reruns | Same P2/T1 numbers as 04 (independent rerun) | ~15 s |
| `06_p1_two_engine_check.py` | Paper 2, C.4: two-engine agreement | Master check `0.308900944430`; P1 linear `0.557854` vs nonlinear `0.557891` (gap 3.7e-5, T = 7); free ±45° `0.735759` | ~1–2 min |
| `07_subunitality_and_second_law.py` | Paper 1, B.2–B.4: separation, sub-unitality, β ΔF law; Paper 2 C.2 (drive sweep) | CZ: D-CTC `0.000000` vs P-CTC `−1.000000` bit; `max eig(Φ(I)) = 0.481078945644 ≤ 1`; min Hmin margin `+1.680`; `max(βΔF + ln P_post) = −0.8461`; drive sweep `0.470496 / 0.481637 / 0.482362` | ~5 s |
| `08_pontryagin_and_zeno.py` | Paper 2, C.2–C.3: Pontryagin 1D, Zeno detuned, 2D sweep | `T=0.5…4.0`: `0.31606028, 0.43233236, 0.49084218, 0.49983227` (rel. err ~5e-11); Zeno `−0.499204` at `t = 217.6 T2` (control `−0.000397`); sweep `0.502125` at (0.325, 0.5) | ~20 s |
| `09_b1_b2_carnot.py` | Paper 1, B.5: Theorems B1 and B2 | `B1` error `3.33e-16` (max `|ΔE_post| = 0.6254`); `B2` max LHS `−4.986e-09 ≤ 0`; CZ saturation `+5.551e-17` | ~1 s |

## Numerical integrity

All headline numbers are re-verified with RK4 (2-substep) nonlinear
propagation. One reported optimizer artifact (`lin = 6.288071` in the (Z,X)
3D contrast) is explained by the unconditional RK2 rotation instability
`|R_RK2(iθ)|² = 1 + θ⁴/4`; the physical value is `0.563474`. See
[C.7 in CERTIFIED_RESULTS.md](../../docs/CERTIFIED_RESULTS.md).

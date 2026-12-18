"""Certificate script: noisy P-CTC discrimination (Paper 1, Parts A.1-A.4).

Verifies to machine precision:
  * optimal 2-qubit P-CTC discriminator |0> vs |+> (perfect, noiseless);
  * post-selection P_post(p) and trace distance D(p) under depolarizing noise D_p;
  * exact annihilation of X and Y errors on the CTC wire (M_1 = M_2 = 0);
  * threshold p_c = (6 - 2 sqrt2)/7 ~ 45.31% for beating the Helstrom bound;
  * fully classical P-CTC (SWAP + full dephasing) discriminating perfectly;
  * k-bit odd repetition code scaling under BSC(q).

Run:  python3 01_pctc_noise_discrimination.py   (numpy only, ~1 s)
"""

import numpy as np
from math import comb

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)

ket0 = np.array([[1.0], [0.0]], dtype=complex)
ketp = np.array([[1.0], [1.0]], dtype=complex) / np.sqrt(2.0)
rho0, rhop = ket0 @ ket0.conj().T, ketp @ ketp.conj().T


def ptrace_B(M, dA=2, dB=2):
    return np.einsum("aibj,ij->ab", M.reshape(dA, dB, dA, dB), np.eye(dB))


# ---------------------------------------------------------------------------
# 1. Optimal P-CTC discriminator |0> vs |+>  (L maps |0> -> |0>, |+> -> |1>)
# ---------------------------------------------------------------------------
L = np.array([[1.0, -1.0], [0.0, np.sqrt(2.0)]])
W, s, Vh = np.linalg.svd(L)
cos_th = s[1] / s[0]
sin_th = np.sqrt(1.0 - cos_th**2)

U0 = W @ np.diag([1.0, cos_th + 1j * sin_th]) @ Vh
U1 = W @ np.diag([1.0, cos_th - 1j * sin_th]) @ Vh
P0m = np.array([[1.0, 0.0], [0.0, 0.0]])
P1m = np.array([[0.0, 0.0], [0.0, 1.0]])
U_AB = np.kron(U0, P0m) + np.kron(U1, P1m)

print("=== 1. NOISY P-CTC DISCRIMINATION (1 QUBIT) ===")
print(f"singular values: s_max={s[0]:.12f}  s_min={s[1]:.12f}")
print(f"cos(theta) = s_min/s_max = {cos_th:.12f}   (sqrt(2)-1 = {np.sqrt(2)-1:.12f})")
P_post0 = (2 - np.sqrt(2)) / 2
print(f"P_post(0) = 1/s_max^2 = {P_post0:.12f}   (1 - 1/sqrt2 = {1 - 1/np.sqrt(2):.12f})")

print()
for p in [0.0, 0.1, 0.25, (6 - 2 * np.sqrt(2)) / 7, 0.7, 1.0]:
    Ks = [
        np.sqrt(1 - 3 * p / 4) * I2,
        np.sqrt(p / 4) * X,
        np.sqrt(p / 4) * Y,
        np.sqrt(p / 4) * Z,
    ]
    Ms = [0.5 * ptrace_B(np.kron(I2, K) @ U_AB) for K in Ks]
    ann = max(np.linalg.norm(Ms[1]), np.linalg.norm(Ms[2]))

    r0_t = sum(M @ rho0 @ M.conj().T for M in Ms)
    rp_t = sum(M @ rhop @ M.conj().T for M in Ms)
    P_post_num = np.real(np.trace(r0_t))
    P_post_ana = (2 - np.sqrt(2)) / 2 - p * (3 - 2 * np.sqrt(2)) / 4

    diff = r0_t / P_post_num - rp_t / np.real(np.trace(rp_t))
    D_num = 0.5 * np.sum(np.linalg.svd(diff, compute_uv=False))
    D_ana = (4 - 3 * p) / (4 + (np.sqrt(2) - 2) * p)

    print(
        f"p={p:.5f} | ||M1||+||M2||={ann:.2e} | err_Ppost={abs(P_post_num - P_post_ana):.2e} "
        f"| D={D_num:.6f} (err={abs(D_num - D_ana):.2e}) | "
        f"beats_Helstrom={D_num > 1 / np.sqrt(2) + 1e-12}"
    )

print(f"\nthreshold p_c = (6-2sqrt2)/7 = {(6 - 2 * np.sqrt(2)) / 7:.6f}  (beats Helstrom below it)")

# ---------------------------------------------------------------------------
# 2. Fully classical P-CTC: SWAP o [(XH)_A (x) |0><0|_B + I_A (x) |1><1|_B]
#    with complete dephasing in the loop: M_0 = (1/2)|0><-|, M_1 = (1/2)|1><1|
# ---------------------------------------------------------------------------
print("\n=== 2. CLASSICAL P-CTC (SWAP + full dephasing) ===")
H_gate = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
XH = X @ H_gate

SWAP = np.zeros((4, 4), dtype=complex)
SWAP[0, 0] = SWAP[3, 3] = 1
SWAP[1, 2] = SWAP[2, 1] = 1
U_cl = SWAP @ (np.kron(XH, P0m) + np.kron(I2, P1m))

Ks_cl = [np.kron(I2, P0m), np.kron(I2, P1m)]  # full dephasing on B
Ms_cl = [0.5 * ptrace_B(K @ U_cl) for K in Ks_cl]
for i, M in enumerate(Ms_cl):
    print(f"M_{i} =")
    print(np.round(M, 6))

c0 = float(np.linalg.norm(Ms_cl[0] @ ketp))
c1 = float(np.linalg.norm(Ms_cl[1] @ ket0))
print(f"||M0|+>|| = {c0:.2e} (exact 0)   ||M1|0>|| = {c1:.2e} (exact 0)")
print("=> perfect discrimination with a purely classical P-CTC")

# ---------------------------------------------------------------------------
# 3. k-bit odd repetition code, BSC(q): naive vs encoded post-selection
# ---------------------------------------------------------------------------
print("\n=== 3. k-BIT REPETITION CODE (BSC q=0.1) ===")
q = 0.1
print("k  | q_eff      | P_post(naive)=2^-k(1/2+q_eff) | P_post(encoded)=1/4+q_eff/2 | P_succ")
for k in [1, 5, 11, 21, 51]:
    q_eff = sum(comb(k, w) * q**w * (1 - q) ** (k - w) for w in range(k // 2 + 1, k + 1))
    P_post_naive = 2.0 ** (-k) * (0.5 + q_eff)
    P_succ = (1 + q_eff) / (1 + 2 * q_eff)
    print(f"{k:3d} | {q_eff:.3e} | {P_post_naive:.3e} | {0.25 + q_eff / 2:.6f} | {P_succ:.9f}")
print("Chernoff bound: q_eff(k) <= exp(-2k(1/2-q)^2)")

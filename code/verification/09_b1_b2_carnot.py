"""Certificate script: modified first law and the exact Carnot-Sagawa-Ueda
theorem for open P-CTCs (Paper 1, Part B.5).

Theorem B1: dE_A = Q_from_W + dE_post (selection-energy shift);
            max error 3.33e-16 over 200 random channels, max |dE_post| = 0.6254.
Theorem B2: beta_A W_ext - (beta_A - beta_W) Q_from_W + ln P_post <= 0, with the
            exact identity  LHS = sum_k mu_k ln R_kk ;  max LHS = -4.986e-09 <= 0.
Exact saturation for the CZ gate: LHS = +5.55e-17 (zero to machine precision).

Measured channels: amplitude-damping (GAD) family with detailed balance at beta_W,
random energy-preserving U_AB (block-diagonal in H_A + H_B), 200 random trials.

Run:  python3 09_b1_b2_carnot.py   (numpy only, ~1 s)
"""
import numpy as np


def vn_entropy_nats(rho):
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-15]
    return float(-np.sum(ev * np.log(ev)))


def ptrace_B(M, dA=2, dB=2):
    return np.einsum("aibj,ij->ab", M.reshape(dA, dB, dA, dB), np.eye(dB))


def random_unitary(d, rng):
    Z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    return Q * (np.diag(R) / np.abs(np.diag(R)))


# ---------------------------------------------------------------------------
# 1. Theorems B1 and B2 on 200 random GAD channels
# ---------------------------------------------------------------------------
print("=== FRONTE B: MODIFIED FIRST LAW & CARNOT-SAGAWA-UEDA ===")
rng = np.random.default_rng(123)
omega_E = 1.0
H_A = np.diag([0.0, omega_E])
max_B1_err = 0.0
max_dE_post = 0.0
max_B2_gap = -1e9
max_B2_rhs = -1e9
for trial in range(200):
    beta_A = rng.uniform(0.5, 3.0)
    beta_W = rng.uniform(0.05, 3.0)
    gamma_gad = rng.uniform(0.1, 1.0)
    f_W = 1.0 / (np.exp(beta_W * omega_E) + 1.0)
    f_A = 1.0 / (np.exp(beta_A * omega_E) + 1.0)
    rho_A = np.diag([1.0 - f_A, f_A]).astype(complex)
    Ks = [
        (np.sqrt(1 - f_W) * np.diag([1.0, np.sqrt(1 - gamma_gad)]), 0.0),
        (np.sqrt((1 - f_W) * gamma_gad) * np.array([[0, 1], [0, 0]], dtype=complex), -omega_E),
        (np.sqrt(f_W) * np.diag([np.sqrt(1 - gamma_gad), 1.0]), 0.0),
        (np.sqrt(f_W * gamma_gad) * np.array([[0, 0], [1, 0]], dtype=complex), +omega_E),
    ]
    # random energy-preserving U_AB: block-diagonal in H_A + H_B (blocks 1, 2, 1)
    U_AB = np.zeros((4, 4), dtype=complex)
    U_AB[0, 0] = np.exp(1j * rng.uniform(0, 2 * np.pi))
    U_AB[3, 3] = np.exp(1j * rng.uniform(0, 2 * np.pi))
    U_AB[1:3, 1:3] = random_unitary(2, rng)

    Ms = [(0.5 * ptrace_B(np.kron(np.eye(2), K) @ U_AB, 2, 2), dE) for K, dE in Ks]
    rho_tilde = sum(M @ rho_A @ M.conj().T for M, _ in Ms)
    P_post = float(np.real(np.trace(rho_tilde)))
    if P_post < 1e-10:
        continue
    rho_out = rho_tilde / P_post

    # Theorem B1: dE_A == Q_from_W + dE_post
    dE_A = float(np.real(np.trace(H_A @ (rho_out - rho_A))))
    Q_from_W = sum(dE * float(np.real(np.trace(M @ rho_A @ M.conj().T))) for M, dE in Ms) / P_post
    Phi_dag_I = sum(M.conj().T @ M for M, _ in Ms)
    dE_post = float(np.real(np.trace(H_A @ rho_A @ Phi_dag_I))) / P_post \
        - float(np.real(np.trace(H_A @ rho_A)))
    max_B1_err = max(max_B1_err, abs(dE_A - (Q_from_W + dE_post)))
    max_dE_post = max(max_dE_post, abs(dE_post))

    # Theorem B2: beta_A W_ext - (beta_A - beta_W) Q_from_W + ln P_post <= sum mu_k ln R_kk <= 0
    dS_A = vn_entropy_nats(rho_out) - vn_entropy_nats(rho_A)
    beta_Wext = beta_A * dE_A - dS_A
    lhs_B2 = beta_Wext - (beta_A - beta_W) * Q_from_W + np.log(P_post)

    R_bW = sum(np.exp(beta_W * dE) * (M @ M.conj().T) for M, dE in Ms)
    muk = np.real(np.diag(rho_out))
    rk = np.real(np.diag(R_bW))
    rhs_B2 = float(np.sum(muk[rk > 1e-15] * np.log(rk[rk > 1e-15])))
    max_B2_gap = max(max_B2_gap, lhs_B2 - rhs_B2)
    max_B2_rhs = max(max_B2_rhs, rhs_B2)

print(f"Theorem B1 |dE_A - (Q + dE_post)| max err: {max_B1_err:.2e} "
      f"(max |dE_post| = {max_dE_post:.4f})")
print(f"Theorem B2 max (LHS - sum mu_k ln R_kk) [<= 0]: {max_B2_gap:+.3e}")
print(f"Theorem B2 max (sum mu_k ln R_kk) [<= 0]:       {max_B2_rhs:+.3e}")

# ---------------------------------------------------------------------------
# 2. exact B2 saturation for CZ (dE_post != 0, zero Jensen variance)
# ---------------------------------------------------------------------------
beta_A, beta_W = 2.0, 0.8
f_W = 1.0 / (np.exp(beta_W * omega_E) + 1.0)
f_A = 1.0 / (np.exp(beta_A * omega_E) + 1.0)
rho_A = np.diag([1.0 - f_A, f_A]).astype(complex)

# single-jump projection via an iSWAP-like energy-preserving gate
U_sat = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, -1]], dtype=complex)
Ks_sat = [
    (np.sqrt(1 - f_W) * np.array([[1, 0], [0, 0]], dtype=complex), 0.0),
    (np.sqrt(1 - f_W) * np.array([[0, 1], [0, 0]], dtype=complex), -omega_E),
    (np.sqrt(f_W) * np.array([[0, 0], [0, 1]], dtype=complex), 0.0),
    (np.sqrt(f_W) * np.array([[0, 0], [1, 0]], dtype=complex), +omega_E),
]
Ms_sat = [(0.5 * ptrace_B(np.kron(np.eye(2), K) @ U_sat, 2, 2), dE) for K, dE in Ks_sat]

# CZ control (no heat exchange): exact saturation expected (LHS = 0)
CZ = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)
M_cz = 0.5 * ptrace_B(CZ, 2, 2)
r_t = M_cz @ rho_A @ M_cz.conj().T
Pp = float(np.real(np.trace(r_t)))
r_o = r_t / Pp
lhs_cz = beta_A * float(np.real(np.trace(H_A @ (r_o - rho_A)))) \
    - (vn_entropy_nats(r_o) - vn_entropy_nats(rho_A)) + np.log(Pp)
print(f"Exact B2 saturation (CZ, dE_post != 0): LHS = {lhs_cz:+.3e} (exact 0)")

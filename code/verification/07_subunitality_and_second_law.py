"""Certificate script: thermodynamic separation, universal sub-unitality, and
the open P-CTC second law (Paper 1, Parts B.2-B.4; plus the dephasing sweep
referenced in Paper 2).

Part 1: separation D-CTC vs P-CTC with U_AB = CZ on rho = I/2, no external bath.
Part 2: sub-unitality Phi(I_A) <= I_A on 200 random NON-UNITAL channels
        (d_A = 3, d_B = 2) plus the min-entropy margin certificate.
Part 3: single-shot second law  beta*dF + ln P_post <= 0  with the exact identity
        beta*dF + ln P_post = sum_k mu_k ln f_k on 200 random energy-preserving channels.
Part 4: fixed-drive dephasing sweep (gamma = 1/T2): exact analytic checks at
        u = 4 w / gamma = 1 and sqrt(2), plus the global optimum scan.

Run:  python3 07_subunitality_and_second_law.py   (numpy only, ~5 s)
"""
import numpy as np


def vn_entropy_bits(rho):
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-14]
    return float(-np.sum(ev * np.log2(ev)))


def hmin_bits(rho):
    ev = np.linalg.eigvalsh(rho)
    return float(-np.log2(np.max(ev)))


def ptrace_B(M, dA, dB):
    return np.einsum("aibj,ij->ab", M.reshape(dA, dB, dA, dB), np.eye(dB))


def random_unitary(d, rng):
    Z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph


def random_nonunital_kraus(dB, rng):
    # mix of (a) a random Stinespring channel and (b) explicit reset bias to |0>
    dE = dB
    V = random_unitary(dB * dE, rng)[:, :dB]
    Ks = [V[e * dB:(e + 1) * dB, :] for e in range(dE)]
    p_res = rng.uniform(0.3, 0.95)
    K_res = [np.sqrt(1 - p_res) * np.eye(dB, dtype=complex)]
    for j in range(dB):
        E0j = np.zeros((dB, dB), dtype=complex)
        E0j[0, j] = np.sqrt(p_res)
        K_res.append(E0j)
    out = [Kr @ K for Kr in K_res for K in Ks]
    assert np.allclose(sum(K.conj().T @ K for K in out), np.eye(dB), atol=1e-12)
    return out


rng = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# 1. separation D-CTC vs P-CTC on CZ with rho_in = I/2, no bath
# ---------------------------------------------------------------------------
print("=== 1. SEPARATION D-CTC vs P-CTC (CZ on rho = I/2) ===")
CZ = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)
M_cz = 0.5 * ptrace_B(CZ, 2, 2)
rho_max = 0.5 * np.eye(2, dtype=complex)
rho_p_tilde = M_cz @ rho_max @ M_cz.conj().T
P_post_cz = float(np.real(np.trace(rho_p_tilde)))
rho_p_out = rho_p_tilde / P_post_cz
rho_d_out = ptrace_B(CZ @ np.kron(rho_max, rho_max) @ CZ.conj().T, 2, 2)
print(f"Open D-CTC (CZ, no bath): dS = {vn_entropy_bits(rho_d_out) - 1.0:+.6f} bit")
print(f"Open P-CTC (CZ, no bath): dS = {vn_entropy_bits(rho_p_out) - 1.0:+.6f} bit (P_post={P_post_cz:.4f})")

# ---------------------------------------------------------------------------
# 2. sub-unitality & min-entropy on 200 random non-unital channels
# ---------------------------------------------------------------------------
print("\n=== 2. SUB-UNITALITY & MIN-ENTROPY (200 RANDOM NON-UNITAL CHANNELS) ===")
max_eig_Phi_I = 0.0
max_nonunital_N = 0.0
min_hmin_margin = 1e9
for trial in range(200):
    dA, dB = 3, 2
    U_AB = random_unitary(dA * dB, rng)
    Ks = random_nonunital_kraus(dB, rng)
    N_I = sum(K @ K.conj().T for K in Ks)
    max_nonunital_N = max(max_nonunital_N, float(np.max(np.linalg.eigvalsh(N_I))))
    Ms = [(1.0 / dB) * ptrace_B(np.kron(np.eye(dA), K) @ U_AB, dA, dB) for K in Ks]
    Phi_I = sum(M @ M.conj().T for M in Ms)
    max_eig_Phi_I = max(max_eig_Phi_I, float(np.max(np.linalg.eigvalsh(Phi_I))))
    W = rng.normal(size=(dA, dA)) + 1j * rng.normal(size=(dA, dA))
    rho_in = W @ W.conj().T
    rho_in /= np.trace(rho_in)
    rho_tilde = sum(M @ rho_in @ M.conj().T for M in Ms)
    P_post = float(np.real(np.trace(rho_tilde)))
    if P_post < 1e-12:
        continue
    rho_out = rho_tilde / P_post
    margin = hmin_bits(rho_out) - (hmin_bits(rho_in) + np.log2(P_post))
    min_hmin_margin = min(min_hmin_margin, margin)
print(f"Max eig(N_B(I_B)) [non-unital!]: {max_nonunital_N:.6f} (> 1)")
print(f"Max eig(Phi(I_A)) [MUST be <= 1]: {max_eig_Phi_I:.12f}")
print(f"Min margin Hmin_out - (Hmin_in + log2 P_post) [>= 0]: {min_hmin_margin:+.3e}")

# ---------------------------------------------------------------------------
# 3. single-shot second law beta*dF + ln P_post <= 0 (energy-preserving case)
# ---------------------------------------------------------------------------
print("\n=== 3. SECOND LAW OF OPEN P-CTC (beta*dF + ln P_post <= 0) ===")
E_vals = np.array([0.0, 0.7, 1.9])
beta = 1.3
p_th = np.exp(-beta * E_vals)
p_th /= np.sum(p_th)
rho_beta = np.diag(p_th).astype(complex)
H_A = np.diag(E_vals)
F_in = -np.log(np.sum(np.exp(-beta * E_vals))) / beta
max_violation_2nd = -1e9
max_identity_err = 0.0
for trial in range(200):
    dA, dB = 3, 2
    U_AB = np.zeros((dA * dB, dA * dB), dtype=complex)
    for a in range(dA):
        Ua = random_unitary(dB, rng)
        U_AB[a * dB:(a + 1) * dB, a * dB:(a + 1) * dB] = Ua
    Ks = random_nonunital_kraus(dB, rng)
    Ms = [(1.0 / dB) * ptrace_B(np.kron(np.eye(dA), K) @ U_AB, dA, dB) for K in Ks]
    rho_tilde = sum(M @ rho_beta @ M.conj().T for M in Ms)
    P_post = float(np.real(np.trace(rho_tilde)))
    rho_out = rho_tilde / P_post
    S_out_nat = vn_entropy_bits(rho_out) * np.log(2)
    E_out = float(np.real(np.trace(rho_out @ H_A)))
    F_out = E_out - S_out_nat / beta
    beta_dF = beta * (F_out - F_in)
    Phi_I = sum(M @ M.conj().T for M in Ms)
    fk = np.real(np.diag(Phi_I))
    muk = np.real(np.diag(rho_out))
    rhs_exact = np.sum(muk[fk > 1e-15] * np.log(fk[fk > 1e-15]))
    max_identity_err = max(max_identity_err, abs((beta_dF + np.log(P_post)) - rhs_exact))
    max_violation_2nd = max(max_violation_2nd, beta_dF + np.log(P_post))
print(f"Max (beta*dF + ln P_post) over 200 tests [<= 0]: {max_violation_2nd:+.3e}")
print(f"Exact identity |(beta*dF + ln P_post) - sum mu_k ln f_k| max err: {max_identity_err:.2e}")

# ---------------------------------------------------------------------------
# 4. fixed-drive dephasing sweep (Paper 2 context)
# ---------------------------------------------------------------------------
print("\n=== 4. FIXED-DRIVE DEPHASING SWEEP (u = 4 w / gamma) ===")
gamma = 1.0
eps = 1e-3
eta = eps / gamma


def simulate_damped(u, T=8.0, dt=1e-3):
    w = 0.25 * u * gamma

    def rhs(v):
        x, y, z = v
        return np.array([-2 * eps * z * y - gamma * x,
                         2 * eps * z * x - 2 * w * z - gamma * y,
                         2 * w * y])

    v = np.array([0.0, 0.0, 1.0])
    x_max, t_max = 0.0, 0.0
    steps = int(T / dt)
    xs = np.empty(steps + 1)
    ts = np.linspace(0.0, T, steps + 1)
    for i in range(steps + 1):
        xs[i] = v[0]
        if v[0] > x_max:
            x_max, t_max = v[0], ts[i]
        k1 = rhs(v)
        k2 = rhs(v + 0.5 * dt * k1)
        k3 = rhs(v + 0.5 * dt * k2)
        k4 = rhs(v + dt * k3)
        v = v + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return x_max, t_max, ts, xs


xm1, tm1, ts1, xs1 = simulate_damped(1.0)
tau1 = 0.5 * gamma * ts1
x_ana1 = 2 * eta * (tau1 ** 2) * (1 + (2 / 3) * tau1) * np.exp(-2 * tau1)
print(f"u=1.000 (crit): x_max/eta={xm1 / eta:.6f} "
      f"(ana={(3 + np.sqrt(6)) * np.exp(-np.sqrt(6)):.6f}) | "
      f"max_rel_err={np.max(np.abs(xs1 - x_ana1)) / xm1:.2e}")

xm2, tm2, ts2, xs2 = simulate_damped(np.sqrt(2))
tau2 = 0.5 * gamma * ts2
x_ana2 = np.sqrt(2) * eta * np.exp(-2 * tau2) * (2 * tau2 + 1 - np.sin(2 * tau2) - np.cos(2 * tau2))
print(f"u=1.414 (rt2):  x_max/eta={xm2 / eta:.6f} (t_opt={tm2:.3f}*T2) | "
      f"max_rel_err={np.max(np.abs(xs2 - x_ana2)) / xm2:.2e}")

best_u, best_val, best_t = 0.0, 0.0, 0.0
for u in np.linspace(0.2, 4.0, 77):
    xm, tm, _, _ = simulate_damped(u, T=6.0, dt=2e-3)
    if xm / eta > best_val:
        best_u, best_val, best_t = u, xm / eta, tm

print(f"GLOBAL OPTIMUM: u_opt={best_u:.3f} (w_opt={0.25 * best_u:.4f}/T2) -> "
      f"x_max/eta={best_val:.6f} at t={best_t:.3f}*T2")

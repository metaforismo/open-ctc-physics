"""Certificate script: P1 two-engine cross-check (Paper 2, Part C.4).

The same 3D GRAPE optimization for the single-ensemble signal is run with the
np.cross-based forward model; the best control is then re-simulated with the
full nonlinear Bloch equations (RK4, 2 substeps). Two independent engines agree:
  linear = 0.557854   nonlinear = 0.557891   (gap 3.7e-05)
Reference values: Pontryagin 1D bound 0.5, free decay 1/e = 0.367879,
universal 3D ceiling 1/sqrt(2) = 0.707107.

Note: this is the slower np.cross engine. Sections 3B/3C/4 of the original run
are covered by the faster scalar-engine scripts 04 and 05.

Run:  python3 06_p1_two_engine_check.py   (numpy only, ~2-4 min)
"""

import numpy as np

def ptrace_B(M, dA, dB):
    return np.einsum("aibj,ij->ab", M.reshape(dA, dB, dA, dB), np.eye(dB))

def random_unitary(d, rng):
    Z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    return Q * (np.diag(R) / np.abs(np.diag(R)))

def non_db_gibbs(p_vec, rng):
    eps_c = rng.uniform(0.1, 0.45) * min(p_vec)
    T = np.eye(3)
    T[1, 0] += eps_c / p_vec[0]; T[0, 0] -= eps_c / p_vec[0]
    T[2, 1] += eps_c / p_vec[1]; T[1, 1] -= eps_c / p_vec[1]
    T[0, 2] += eps_c / p_vec[2]; T[2, 2] -= eps_c / p_vec[2]
    Ks = []
    for j in range(3):
        for i in range(3):
            if T[j,i] > 1e-15:
                K = np.zeros((3,3), dtype=complex)
                K[j,i] = np.sqrt(T[j,i])
                Ks.append(K)
    return Ks, eps_c

print("=== 1. FRONT B: MASTER INEQUALITY ===")
rng = np.random.default_rng(77)
E3 = np.array([0.0, 0.7, 1.8])
max_eig_master = 0.0
for _ in range(100):
    beta_W = rng.uniform(0.3, 1.8)
    pW = np.exp(-beta_W * E3); pW /= pW.sum()
    tau = np.diag(pW).astype(complex)
    inv_sqrt_tau = np.diag(1.0 / np.sqrt(pW)).astype(complex)
    Ks, _ = non_db_gibbs(pW, rng)
    U_AB = np.zeros((9, 9), dtype=complex)
    sums = [E3[a] + E3[b] for a in range(3) for b in range(3)]
    used = set()
    for i in range(9):
        if i in used: continue
        grp = [j for j in range(9) if abs(sums[j] - sums[i]) < 1e-12]
        for j in grp:
            used.add(j)
        local_U = random_unitary(len(grp), rng)
        for ii, gi in enumerate(grp):
            for jj, gj in enumerate(grp):
                U_AB[gi, gj] = local_U[ii, jj]
    Ms = [(1.0/3.0) * ptrace_B(np.kron(np.eye(3), K) @ U_AB, 3, 3) for K in Ks]
    Phi_tau = sum(M @ tau @ M.conj().T for M in Ms)
    weighted = inv_sqrt_tau @ Phi_tau @ inv_sqrt_tau
    max_eig_master = max(max_eig_master, float(np.max(np.linalg.eigvalsh(weighted))))

print(f"Max eig <= 1.0: {max_eig_master:.12f}")

def sim_nonlinear(O, T, r0, eps=1e-5, a=0.0):
    N = len(O); dt = T/N
    D = np.array([1.0, 1.0, a])
    rp, rm = np.array(r0, dtype=float), -np.array(r0, dtype=float)
    def rhs(r, Om):
        return np.cross(Om, r) - D*r + np.array([-2*eps*r[2]*r[1], 2*eps*r[2]*r[0], 0.0])
    h = dt/2
    for k in range(N):
        Om = O[k]
        for r in (rp, rm):
            for _ in range(2):
                k1 = rhs(r, Om)
                k2 = rhs(r + 0.5*h*k1, Om)
                k3 = rhs(r + 0.5*h*k2, Om)
                k4 = rhs(r + h*k3, Om)
                r[:] = r + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    return 0.5*(rp+rm)/eps, rp

def forward_lin(O, T, r0, a=0.0):
    N = len(O); dt = T/N
    D = np.array([1.0, 1.0, a])
    R = np.zeros((N+1, 3)); DL = np.zeros((N+1, 3))
    Rm = np.zeros((N, 3)); Dm = np.zeros((N, 3))
    R[0] = r0
    for k in range(N):
        Om = O[k]
        r, d = R[k], DL[k]
        Rm[k] = r + dt*0.5*(np.cross(Om, r) - D*r)
        Dm[k] = d + dt*0.5*(np.cross(Om, d) - D*d + np.array([-2*r[2]*r[1], 2*r[2]*r[0], 0.0]))
        R[k+1] = r + dt*(np.cross(Om, Rm[k]) - D*Rm[k])
        DL[k+1] = d + dt*(np.cross(Om, Dm[k]) - D*Dm[k] + np.array([-2*Rm[k][2]*Rm[k][1], 2*Rm[k][2]*Rm[k][0], 0.0]))
    return R, DL, Rm, Dm

def backward_grad(O, T, Rm, Dm, p, a=0.0):
    N = len(O); dt = T/N
    D = np.array([1.0, 1.0, a])
    pr = np.zeros(3); pd = np.array(p, dtype=float)
    g = np.zeros((N, 3))
    for k in range(N-1, -1, -1):
        Om = O[k]; rm, dm = Rm[k], Dm[k]
        def dp_val(prv, pdv):
            J = np.array([2*rm[2]*pdv[1], -2*rm[2]*pdv[0], -2*rm[1]*pdv[0] + 2*rm[0]*pdv[1]])
            return np.cross(Om, prv) + D*prv - J, np.cross(Om, pdv) + D*pdv
        dpr1, dpd1 = dp_val(pr, pd)
        prm, pdm = pr - dt*0.5*dpr1, pd - dt*0.5*dpd1
        g[k] = (np.cross(rm, prm) + np.cross(dm, pdm)) * dt
        dpr2, dpd2 = dp_val(prm, pdm)
        pr -= dt * dpr2; pd -= dt * dpd2
    return g

def grape_op(r0_1, r0_2=None, T=4.0, N=160, iters=320, a=0.0, mask=(1,1,1), seed=0):
    rng = np.random.default_rng(seed)
    mask_arr = np.array(mask)
    Om = rng.normal(0.0, 0.8, (N, 3)) * mask_arr
    m = np.zeros_like(Om); v = np.zeros_like(Om)
    best_val, best_O = -1.0, None
    for it in range(1, iters + 1):
        R, D1, Rm1, Dm1 = forward_lin(Om, T, r0_1, a)
        if r0_2 is None:
            diff = D1[-1]
            val = float(np.linalg.norm(diff))
            grad = backward_grad(Om, T, Rm1, Dm1, diff / max(val, 1e-12), a)
        else:
            R, D2, Rm2, Dm2 = forward_lin(Om, T, r0_2, a)
            diff = D1[-1] - D2[-1]
            val = float(np.linalg.norm(diff))
            grad = backward_grad(Om, T, Rm1, Dm1, diff/max(val, 1e-12), a)
            grad -= backward_grad(Om, T, Rm2, Dm2, diff/max(val, 1e-12), a)
        if val > best_val:
            best_val, best_O = val, Om.copy()
        grad *= mask_arr
        b1, b2, lr = 0.9, 0.999, 0.12
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * (grad ** 2)
        step = lr * (0.35 if it > 220 else 1.0)
        Om = np.clip(Om + step * m / ((1 - b1 ** it) * (np.sqrt(v / (1 - b2 ** it)) + 1e-8)), -25, 25)
    return best_val, best_O

print("\n=== 2. P1: SINGLE ENSEMBLE SUPREMUM ===")
best_val1, best_T1, best_O1 = 0.0, 0.0, None
for Ts in [3.0, 5.0, 7.0]:
    for s in [1, 2]:
        v, O = grape_op([0, 0, 1], None, T=Ts, N=180, iters=350, a=0.0, mask=(1,1,1), seed=s)
        if v > best_val1:
            best_val1, best_T1, best_O1 = v, Ts, O
d_nl, r_nl = sim_nonlinear(best_O1, best_T1, [0, 0, 1])
c1_bound = np.sqrt(0.5 * (1 - np.linalg.norm(r_nl)**4))
print(f"P1 3D best: linear={best_val1:.6f} (T={best_T1})")
print(f"P1 nonlinear: {np.linalg.norm(d_nl):.6f} (bound={c1_bound:.6f})")

print("\n=== 3. P2: 2 ENSEMBLE CONTRAST ===")
n_p, n_m = np.array([1, 0, 1]) / np.sqrt(2), np.array([-1, 0, 1]) / np.sqrt(2)
f45, _ = sim_nonlinear(np.zeros((100, 3)), 1.0, n_p)
dm45, _ = sim_nonlinear(np.zeros((100, 3)), 1.0, n_m)
print(f"3A. FREE +-45°: {np.linalg.norm(f45 - dm45):.6f} (2/e={2/np.e:.6f})")

print("\n(3B/3C/4 of the original run are covered by scripts 04 and 05 with the faster scalar engine.)")

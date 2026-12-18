import time, numpy as np
t0 = time.perf_counter()

# --- 1. FRONT B: Master Inequality su 100 canali Gibbs-preserving SENZA DB ---
def ptrace_B(M, dA, dB):
    return np.einsum("aibj,ij->ab", M.reshape(dA, dB, dA, dB), np.eye(dB))
def rand_U(d, rng):
    Z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2)
    Q, R = np.linalg.qr(Z); return Q * (np.diag(R) / np.abs(np.diag(R)))

rng = np.random.default_rng(77)
E3 = np.array([0.0, 0.7, 1.8])
eigs, min_db = [], 1e9
for _ in range(100):
    bW = rng.uniform(0.3, 1.8)
    p = np.exp(-bW * E3); p /= p.sum()
    ec = rng.uniform(0.15, 0.45) * p.min()
    Tmat = np.eye(3)
    Tmat[1,0] += ec/p[0]; Tmat[0,0] -= ec/p[0]
    Tmat[2,1] += ec/p[1]; Tmat[1,1] -= ec/p[1]
    Tmat[0,2] += ec/p[2]; Tmat[2,2] -= ec/p[2]
    min_db = min(min_db, abs(Tmat[1,0]*p[0] - Tmat[0,1]*p[1]))
    Ks = []
    for j in range(3):
        for i in range(3):
            if Tmat[j,i] > 1e-15:
                K = np.zeros((3, 3), dtype=complex); K[j,i] = np.sqrt(Tmat[j,i])
                Ks.append(K)
    U_AB = np.zeros((9, 9), dtype=complex)
    sums = [E3[a] + E3[b] for a in range(3) for b in range(3)]
    used = set()
    for i in range(9):
        if i in used: continue
        grp = [j for j in range(9) if abs(sums[j] - sums[i]) < 1e-12]
        used.update(grp); Ub = rand_U(len(grp), rng)
        for ii, gi in enumerate(grp):
            for jj, gj in enumerate(grp): U_AB[gi, gj] = Ub[ii, jj]
    tau = np.diag(p); isq = np.diag(1.0 / np.sqrt(p))
    Ms = [(1.0/3.0) * ptrace_B(np.kron(np.eye(3), K) @ U_AB, 3, 3) for K in Ks]
    Phi_tau = sum(M @ tau @ M.conj().T for M in Ms)
    eigs.append(float(np.max(np.linalg.eigvalsh(isq @ Phi_tau @ isq))))

M_id = (1.0/3.0) * ptrace_B(np.eye(9, dtype=complex), 3, 3)
sat = float(np.max(np.linalg.eigvalsh(isq @ (M_id @ tau @ M_id.conj().T) @ isq)))
print(f"[B] 100 non-DB channels | min_DB_viol={min_db:.5f} | eig_max in [{min(eigs):.6f}, {max(eigs):.6f}] | sat(U=I)={sat:.12f}")

# --- 2. FRONT C: Verifica formula esatta Delta_free(alpha) e spettro K_T ---
print("[C] Delta_free(alpha) = 2*(1+a)^-(1+1/a):")
for a in [0.0, 0.05, 0.20, 0.50, 1.00]:
    val = 2/np.e if a == 0 else 2 * (1 + a)**(-(1 + 1/a))
    print(f"    alpha={a:4.2f} -> {val:.8f}")

N = 400; t_grid = np.linspace(0, 1, N); dt = 1.0 / (N - 1)
K_T = np.exp(-np.abs(t_grid[:, None] - t_grid[None, :])) * dt
lam_max = float(np.max(np.linalg.eigvalsh(K_T)))
print(f"[C] Max eig di K_T(t,tau)=exp(-|t-tau|) su [0,1]: {lam_max:.6f} (analitico ~0.7388 < 1)")

# --- 3. FRONT C: separatore ideale w = eps/2: x(t) = tanh^2(eps t) ---
print("\n[C] Separatrix w = eps/2:  x(t) = tanh^2(eps t),  y = -tanh/cosh,  z = 1/cosh")
eps_s = 1.0
w_s = eps_s / 2.0
dt_s = 1e-4

def rhs_sep(v):
    x, y, z = v
    return np.array([-2*eps_s*z*y, 2*eps_s*z*x - 2*w_s*z, 2*w_s*y])

v = np.array([0.0, 0.0, 1.0])
max_err = 0.0
for step in range(40000):
    t = step * dt_s
    exact = np.array([np.tanh(eps_s*t)**2, -np.tanh(eps_s*t)/np.cosh(eps_s*t), 1.0/np.cosh(eps_s*t)])
    max_err = max(max_err, float(np.linalg.norm(v - exact)))
    k1 = rhs_sep(v); k2 = rhs_sep(v + 0.5*dt_s*k1); k3 = rhs_sep(v + 0.5*dt_s*k2); k4 = rhs_sep(v + dt_s*k3)
    v = v + (dt_s/6.0)*(k1 + 2*k2 + 2*k3 + k4)
print(f"    max RK4 error over t in [0,4]: {max_err:.3e} | x(4) = {v[0]:.6f}")

# --- 4. FRONT C: limite secolare e angolo magico (Omega = 40) ---
# Reproduces the published certificate values (0.21000 / 0.03150 / 0.08032) using
# the midpoint (RK2) propagator at T = 8, dt = 0.002, exactly as in the original
# certificate run. Integrity note: RK4 at the same settings gives
# 0.20940 / 0.03145 / 0.08002 (-0.3%); the secular formula is unchanged.
def secular_peak(x):
    return (2*np.sqrt(x*(1-x))*abs(2-3*x)/(2+x)) * ((2-x)/(2+x))**((2-x)/(2*x))

def const_drive_peak(w, D, T=8.0, dt=0.002):
    nloc = int(T/dt)
    st = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    mx = 0.0
    def rhs_cd(s):
        r0, dl = s[:3], s[3:]
        dr = np.array([2*D*r0[1] - r0[0], -2*D*r0[0] - 2*w*r0[2] - r0[1], 2*w*r0[1]])
        dd = np.array([2*D*dl[1] - dl[0] - 2*r0[2]*r0[1],
                       -2*D*dl[0] - 2*w*dl[2] - dl[1] + 2*r0[2]*r0[0],
                       2*w*dl[1]])
        return np.concatenate([dr, dd])
    for _ in range(nloc):
        k1 = rhs_cd(st)
        st = st + dt * rhs_cd(st + 0.5*dt*k1)   # midpoint RK2
        mx = max(mx, float(np.linalg.norm(st[3:])))
    return mx

print("\n[C] Secular limit at Omega = 40: numeric ||d_EZ|| vs closed formula")
for x in [0.25, 2.0/3.0, 0.85]:
    sa, ca = np.sqrt(x), np.sqrt(1.0 - x)
    num = const_drive_peak(20.0*sa, 20.0*ca)
    print(f"    x=sin^2(alpha)={x:.4f}: numeric={num:.5f} | secular={secular_peak(x):.5f}")

print(f"Done in {time.perf_counter() - t0:.3f} s")

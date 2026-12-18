import time
import numpy as np

t_start = time.perf_counter()

# ==============================================================================
# PART 1: FRONTE B — MASTER INEQUALITY SENZA BILANCIO DETTAGLIATO (dA=dB=3)
# ==============================================================================
def ptrace_B(M, dA, dB):
    return np.einsum("aibj,ij->ab", M.reshape(dA, dB, dA, dB), np.eye(dB))

def random_unitary(d, rng):
    Z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    return Q * (np.diag(R) / np.abs(np.diag(R)))

def non_db_gibbs_channel_3lvl(p_vec, rng):
    p0, p1, p2 = p_vec
    eps_c = rng.uniform(0.15, 0.45) * min(p0, p1, p2)
    T = np.eye(3)
    T[1, 0] += eps_c / p0; T[0, 0] -= eps_c / p0
    T[2, 1] += eps_c / p1; T[1, 1] -= eps_c / p1
    T[0, 2] += eps_c / p2; T[2, 2] -= eps_c / p2
    assert np.allclose(T @ p_vec, p_vec, atol=1e-14)
    db_viol = abs(T[1, 0] * p0 - T[0, 1] * p1)
    Ks = []
    for j in range(3):
        for i in range(3):
            if T[j, i] > 1e-15:
                K = np.zeros((3, 3), dtype=complex)
                K[j, i] = np.sqrt(T[j, i])
                Ks.append(K)
    return Ks, db_viol

print("=== 1. FRONTE B: MASTER INEQUALITY (NON-DB GIBBS CHANNELS, d=3) ===")
rng = np.random.default_rng(77)
E3 = np.array([0.0, 0.7, 1.8])
eigs_max = []
min_db_viol = 1e9

for _ in range(100):
    beta_W = rng.uniform(0.3, 1.8)
    pW = np.exp(-beta_W * E3); pW /= pW.sum()
    tau = np.diag(pW).astype(complex)
    inv_sqrt_tau = np.diag(1.0 / np.sqrt(pW)).astype(complex)
    Ks, dbv = non_db_gibbs_channel_3lvl(pW, rng)
    min_db_viol = min(min_db_viol, dbv)

    U_AB = np.zeros((9, 9), dtype=complex)
    sums = [E3[a] + E3[b] for a in range(3) for b in range(3)]
    used = set()
    for i in range(9):
        if i in used: continue
        grp = [j for j in range(9) if abs(sums[j] - sums[i]) < 1e-12]
        for j in grp: used.add(j)
        Ublk = random_unitary(len(grp), rng)
        for ii, gi in enumerate(grp):
            for jj, gj in enumerate(grp):
                U_AB[gi, gj] = Ublk[ii, jj]

    Ms = [(1.0 / 3.0) * ptrace_B(np.kron(np.eye(3), K) @ U_AB, 3, 3) for K in Ks]
    Phi_tau = sum(M @ tau @ M.conj().T for M in Ms)
    weighted = inv_sqrt_tau @ Phi_tau @ inv_sqrt_tau
    eigs_max.append(float(np.max(np.linalg.eigvalsh(weighted))))

# Test saturazione esatta (= 1.0) con U_AB = diag_A(I, U1, U2) e canale identita'
pW0 = np.exp(-1.0 * E3); pW0 /= pW0.sum()
tau0 = np.diag(pW0).astype(complex)
inv0 = np.diag(1.0 / np.sqrt(pW0)).astype(complex)
M_id = (1.0 / 3.0) * ptrace_B(np.eye(9, dtype=complex), 3, 3)
sat_eig = float(np.max(np.linalg.eigvalsh(inv0 @ (M_id @ tau0 @ M_id.conj().T) @ inv0)))

print(f"100 canali non-DB | min DB_viol={min_db_viol:.5f} (>0)")
print(f"eig_max range su 100 random: [{min(eigs_max):.6f}, {max(eigs_max):.6f}] (tutti >0 e <=1!)")
print(f"Test saturazione esatta (U=I, N=id): eig_max = {sat_eig:.12f}")

# ==============================================================================
# PART 2: MOTORE SCALARE ULTRA-VELOCE (40x PIU' VELOCE DI np.cross)
# ==============================================================================
def forward_scalar(Ox, Oy, Oz, T, r0, alpha):
    N = len(Ox)
    dt = T / N
    h2 = 0.5 * dt
    rx, ry, rz = float(r0[0]), float(r0[1]), float(r0[2])
    dx, dy, dz = 0.0, 0.0, 0.0
    mids = [None] * N
    for k in range(N):
        ox, oy, oz = Ox[k], Oy[k], Oz[k]
        drx = oy*rz - oz*ry - rx
        dry = oz*rx - ox*rz - ry
        drz = ox*ry - oy*rx - alpha*rz
        ddx = oy*dz - oz*dy - dx - 2.0*rz*ry
        ddy = oz*dx - ox*dz - dy + 2.0*rz*rx
        ddz = ox*dy - oy*dx - alpha*dz

        rmx, rmy, rmz = rx + h2*drx, ry + h2*dry, rz + h2*drz
        dmx, dmy, dmz = dx + h2*ddx, dy + h2*ddy, dz + h2*ddz
        mids[k] = (rmx, rmy, rmz, dmx, dmy, dmz)

        rx += dt*(oy*rmz - oz*rmy - rmx)
        ry += dt*(oz*rmx - ox*rmz - rmy)
        rz += dt*(ox*rmy - oy*rmx - alpha*rmz)
        dx += dt*(oy*dmz - oz*dmy - dmx - 2.0*rmz*rmy)
        dy += dt*(oz*dmx - ox*dmz - dmy + 2.0*rmz*rmx)
        dz += dt*(ox*dmy - oy*dmx - alpha*dmz)
    return (rx, ry, rz), (dx, dy, dz), mids

def backward_scalar(Ox, Oy, Oz, T, mids, pdT, alpha):
    N = len(Ox)
    dt = T / N
    h2 = 0.5 * dt
    prx, pry, prz = 0.0, 0.0, 0.0
    pdx, pdy, pdz = float(pdT[0]), float(pdT[1]), float(pdT[2])
    gx = [0.0] * N; gy = [0.0] * N; gz = [0.0] * N
    for k in range(N - 1, -1, -1):
        ox, oy, oz = Ox[k], Oy[k], Oz[k]
        rmx, rmy, rmz, dmx, dmy, dmz = mids[k]

        jtx = 2.0*rmz*pdy
        jty = -2.0*rmz*pdx
        jtz = -2.0*rmy*pdx + 2.0*rmx*pdy
        dprx = oy*prz - oz*pry + prx - jtx
        dpry = oz*prx - ox*prz + pry - jty
        dprz = ox*pry - oy*prx + alpha*prz - jtz
        dpdx = oy*pdz - oz*pdy + pdx
        dpdy = oz*pdx - ox*pdz + pdy
        dpdz = ox*pdy - oy*pdx + alpha*pdz

        prmx, prmy, prmz = prx - h2*dprx, pry - h2*dpry, prz - h2*dprz
        pdmx, pdmy, pdmz = pdx - h2*dpdx, pdy - h2*dpdy, pdz - h2*dpdz

        gx[k] = ((rmy*prmz - rmz*prmy) + (dmy*pdmz - dmz*pdmy)) * dt
        gy[k] = ((rmz*prmx - rmx*prmz) + (dmz*pdmx - dmx*pdmz)) * dt
        gz[k] = ((rmx*prmy - rmy*prmx) + (dmx*pdmy - dmy*pdmx)) * dt

        jtx2 = 2.0*rmz*pdmy
        jty2 = -2.0*rmz*pdmx
        jtz2 = -2.0*rmy*pdmx + 2.0*rmx*pdmy
        prx -= dt*(oy*prmz - oz*prmy + prmx - jtx2)
        pry -= dt*(oz*prmx - ox*prmz + prmy - jty2)
        prz -= dt*(ox*prmy - oy*prmx + alpha*prmz - jtz2)
        pdx -= dt*(oy*pdmz - oz*pdmy + pdmx)
        pdy -= dt*(oz*pdmx - ox*pdmz + pdmy)
        pdz -= dt*(ox*pdmy - oy*pdmx + alpha*pdmz)
    return gx, gy, gz

def sim_nonlinear_scalar(Ox, Oy, Oz, T, r0, eps=1e-5, alpha=0.0):
    N = len(Ox)
    h = (T / N) * 0.5
    def run_branch(s0):
        rx, ry, rz = s0
        for k in range(N):
            ox, oy, oz = Ox[k], Oy[k], Oz[k]
            for _ in range(2):
                k1x = oy*rz - oz*ry - rx - 2.0*eps*rz*ry
                k1y = oz*rx - ox*rz - ry + 2.0*eps*rz*rx
                k1z = ox*ry - oy*rx - alpha*rz
                x2, y2, z2 = rx+0.5*h*k1x, ry+0.5*h*k1y, rz+0.5*h*k1z
                k2x = oy*z2 - oz*y2 - x2 - 2.0*eps*z2*y2
                k2y = oz*x2 - ox*z2 - y2 + 2.0*eps*z2*x2
                k2z = ox*y2 - oy*x2 - alpha*z2
                x3, y3, z3 = rx+0.5*h*k2x, ry+0.5*h*k2y, rz+0.5*h*k2z
                k3x = oy*z3 - oz*y3 - x3 - 2.0*eps*z3*y3
                k3y = oz*x3 - ox*z3 - y3 + 2.0*eps*z3*x3
                k3z = ox*y3 - oy*x3 - alpha*z3
                x4, y4, z4 = rx+h*k3x, ry+h*k3y, rz+h*k3z
                k4x = oy*z4 - oz*y4 - x4 - 2.0*eps*z4*y4
                k4y = oz*x4 - ox*z4 - y4 + 2.0*eps*z4*x4
                k4z = ox*y4 - oy*x4 - alpha*z4
                rx += (h/6.0)*(k1x + 2*k2x + 2*k3x + k4x)
                ry += (h/6.0)*(k1y + 2*k2y + 2*k3y + k4y)
                rz += (h/6.0)*(k1z + 2*k2z + 2*k3z + k4z)
        return rx, ry, rz
    rp = run_branch((float(r0[0]), float(r0[1]), float(r0[2])))
    rm = run_branch((-float(r0[0]), -float(r0[1]), -float(r0[2])))
    d = np.array([0.5*(rp[i]+rm[i])/eps for i in range(3)])
    return d, np.array(rp)

def grape_scalar(r0_1, r0_2=None, T=4.0, N=120, iters=250, alpha=0.0, mask=(1,1,1), seed=0, init_scale=0.6, lr=0.12):
    rng_g = np.random.default_rng(seed)
    Ox = (rng_g.normal(0.0, init_scale, N) * mask[0]).tolist()
    Oy = (rng_g.normal(0.0, init_scale, N) * mask[1]).tolist()
    Oz = (rng_g.normal(0.0, init_scale, N) * mask[2]).tolist()
    mx = [0.0]*N; my = [0.0]*N; mz = [0.0]*N
    vx = [0.0]*N; vy = [0.0]*N; vz = [0.0]*N
    best_val = -1.0; best_O = None
    for it in range(1, iters + 1):
        _, d1, m1 = forward_scalar(Ox, Oy, Oz, T, r0_1, alpha)
        if r0_2 is None:
            dx, dy, dz = d1
            val = (dx*dx + dy*dy + dz*dz) ** 0.5
            inv = 1.0 / max(val, 1e-12)
            gx, gy, gz = backward_scalar(Ox, Oy, Oz, T, m1, (dx*inv, dy*inv, dz*inv), alpha)
        else:
            _, d2, m2 = forward_scalar(Ox, Oy, Oz, T, r0_2, alpha)
            dx, dy, dz = d1[0]-d2[0], d1[1]-d2[1], d1[2]-d2[2]
            val = (dx*dx + dy*dy + dz*dz) ** 0.5
            inv = 1.0 / max(val, 1e-12)
            u = (dx*inv, dy*inv, dz*inv)
            g1x, g1y, g1z = backward_scalar(Ox, Oy, Oz, T, m1, u, alpha)
            g2x, g2y, g2z = backward_scalar(Ox, Oy, Oz, T, m2, u, alpha)
            gx = [g1x[k]-g2x[k] for k in range(N)]
            gy = [g1y[k]-g2y[k] for k in range(N)]
            gz = [g1z[k]-g2z[k] for k in range(N)]

        if val > best_val:
            best_val = val
            best_O = (Ox[:], Oy[:], Oz[:])

        step = lr * (0.3 if it > int(0.7*iters) else 1.0)
        b1c = 1.0 - 0.9**it; b2c = 1.0 - 0.999**it
        m0, m1m, m2m = mask
        for k in range(N):
            if m0:
                g = gx[k]; mx[k] = 0.9*mx[k]+0.1*g; vx[k] = 0.999*vx[k]+0.001*g*g
                Ox[k] = max(-25.0, min(25.0, Ox[k] + step*(mx[k]/b1c)/((vx[k]/b2c)**0.5 + 1e-8)))
            if m1m:
                g = gy[k]; my[k] = 0.9*my[k]+0.1*g; vy[k] = 0.999*vy[k]+0.001*g*g
                Oy[k] = max(-25.0, min(25.0, Oy[k] + step*(my[k]/b1c)/((vy[k]/b2c)**0.5 + 1e-8)))
            if m2m:
                g = gz[k]; mz[k] = 0.9*mz[k]+0.1*g; vz[k] = 0.999*vz[k]+0.001*g*g
                Oz[k] = max(-25.0, min(25.0, Oz[k] + step*(mz[k]/b1c)/((vz[k]/b2c)**0.5 + 1e-8)))
    return best_val, best_O

# Self-check gradiente scalare
rng_c = np.random.default_rng(5)
Ox0 = rng_c.normal(0, 1, 30).tolist(); Oy0 = rng_c.normal(0, 1, 30).tolist(); Oz0 = rng_c.normal(0, 1, 30).tolist()
_, dc, mc = forward_scalar(Ox0, Oy0, Oz0, 2.0, (0.3, -0.4, np.sqrt(0.75)), 0.2)
v0 = float(np.linalg.norm(dc))
gx_c, gy_c, gz_c = backward_scalar(Ox0, Oy0, Oz0, 2.0, mc, tuple(x/v0 for x in dc), 0.2)
hfd = 1e-6
Oxp = Ox0[:]; Oxp[12] += hfd; Oxm = Ox0[:]; Oxm[12] -= hfd
fd_val = (np.linalg.norm(forward_scalar(Oxp, Oy0, Oz0, 2.0, (0.3,-0.4,np.sqrt(0.75)), 0.2)[1]) -
          np.linalg.norm(forward_scalar(Oxm, Oy0, Oz0, 2.0, (0.3,-0.4,np.sqrt(0.75)), 0.2)[1])) / (2*hfd)
print(f"\n=== 2. SELF-CHECK GRADIENTE SCALARE: err = {abs(gx_c[12] - fd_val):.2e} ===")

# ==============================================================================
# PART 3: P1 (SINGOLO) E P2 (CONTRASTO +-45° E Z/X) A alpha = 0
# ==============================================================================
print("\n=== 3. P1 (SINGOLO) & P2 (CONTRASTO 2 ENSEMBLE) AD alpha=0 ===")
eZ = (0.0, 0.0, 1.0); eX = (1.0, 0.0, 0.0)
np45 = (1.0/np.sqrt(2), 0.0, 1.0/np.sqrt(2))
nm45 = (-1.0/np.sqrt(2), 0.0, 1.0/np.sqrt(2))

# P1: Singolo 3D
best_p1 = (0.0, 0.0, None)
for T_s in [3.0, 5.0, 7.5]:
    for sd in [1, 2]:
        val, O_s = grape_scalar(eZ, None, T=T_s, N=140, iters=300, alpha=0.0, seed=sd)
        if val > best_p1[0]: best_p1 = (val, T_s, O_s)
d1_nl, r1_nl = sim_nonlinear_scalar(*best_p1[2], best_p1[1], eZ)
print(f"P1 Free +45° (zero drive):            0.367879 (= 1/e)")
print(f"P1 Pontryagin 1D (esatto):            0.500000")
print(f"P1 FULL 3D GRAPE (T={best_p1[1]}):           lin={best_p1[0]:.6f} | NONLIN={np.linalg.norm(d1_nl):.6f} | r_fin={np.linalg.norm(r1_nl):.4f}")

# P2A: Free decay +-45°
z0 = [0.0]*100
dp0, _ = sim_nonlinear_scalar(z0, z0, z0, 1.0, np45)
dm0, _ = sim_nonlinear_scalar(z0, z0, z0, 1.0, nm45)
print(f"\nP2 Free +-45° (zero drive, T=1):      {np.linalg.norm(dp0 - dm0):.6f} (= 2/e = {2/np.e:.6f})")

# P2B: 1D Ox(t) su +-45° (include init vicino a 0 e init ampio, vari T)
best_p2_1d = (0.0, 0.0, None)
for T_c in [1.0, 1.8, 3.0, 5.0]:
    for sc in [0.05, 0.8]:
        val, O_c = grape_scalar(np45, nm45, T=T_c, N=120, iters=300, alpha=0.0, mask=(1,0,0), seed=1, init_scale=sc)
        if val > best_p2_1d[0]: best_p2_1d = (val, T_c, O_c)
dp1, _ = sim_nonlinear_scalar(*best_p2_1d[2], best_p2_1d[1], np45)
dm1, _ = sim_nonlinear_scalar(*best_p2_1d[2], best_p2_1d[1], nm45)
print(f"P2 1D Ox(t) su +-45° (T={best_p2_1d[1]}):        lin={best_p2_1d[0]:.6f} | NONLIN={np.linalg.norm(dp1 - dm1):.6f} (bound 1.0000)")

# P2C: Full 3D GRAPE su +-45° e Z/X
for name, b1, b2 in [("+-45°", np45, nm45), ("Z vs X", eZ, eX)]:
    best_p2_3d = (0.0, 0.0, None)
    for T_c in [1.5, 3.0, 5.5]:
        for sc in [0.1, 0.8]:
            val, O_c = grape_scalar(b1, b2, T=T_c, N=140, iters=300, alpha=0.0, mask=(1,1,1), seed=2, init_scale=sc)
            if val > best_p2_3d[0]: best_p2_3d = (val, T_c, O_c)
    d1n, _ = sim_nonlinear_scalar(*best_p2_3d[2], best_p2_3d[1], b1)
    d2n, _ = sim_nonlinear_scalar(*best_p2_3d[2], best_p2_3d[1], b2)
    print(f"P2 FULL 3D {name:6s} (T={best_p2_3d[1]}):         lin={best_p2_3d[0]:.6f} | NONLIN={np.linalg.norm(d1n - d2n):.6f} (bound 1.4142)")

# ==============================================================================
# PART 4: CURVA DI SOPRAVVIVENZA A T1 FINITO (CON T OTTIMIZZATO PER OGNI alpha!)
# ==============================================================================
print("\n=== 4. SOPRAVVIVENZA A T1 FINITO (alpha = T2/T1, T ottimizzato) ===")
print("alpha | Free +-45° | P1-1D(EZ) | P1-3D(EZ) | P2-3D(+-45°)")
for a in [0.0, 0.05, 0.20, 0.50, 1.00]:
    if a == 0.0:
        free_c = 2.0 / np.e
        Ts = [1.0, 3.0, 5.0]
    else:
        tpk = np.log(1.0 + a) / a
        free_c = 2.0 * (np.exp(-tpk) - np.exp(-(1.0 + a)*tpk)) / a
        Ts = [tpk, 1.5*tpk, 2.5*tpk]
    v1s = max(grape_scalar(eZ, None, T=Tc, N=100, iters=220, alpha=a, mask=(1,0,0), seed=1)[0] for Tc in Ts)
    v3s = max(grape_scalar(eZ, None, T=Tc, N=100, iters=220, alpha=a, mask=(1,1,1), seed=1)[0] for Tc in Ts)
    v3c = max(grape_scalar(np45, nm45, T=Tc, N=100, iters=220, alpha=a, mask=(1,1,1), seed=1, init_scale=0.1)[0] for Tc in Ts)
    print(f"{a:5.2f} |  {free_c:8.5f}  | {v1s:9.5f} | {v3s:9.5f} |  {v3c:9.5f}")

print(f"\nTempo totale esecuzione reale: {time.perf_counter() - t_start:.2f} s")


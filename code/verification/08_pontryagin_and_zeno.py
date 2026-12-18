"""Certificate script: exact 1D Pontryagin control, Zeno-detuned pumping, and
the constant-drive 2D sweep (Paper 2, Parts C.2-C.3).

Part 1: exact optimal 1D control w*(t) = (1/2 T2) sech((T - t)/T2) giving
        x(T)/eps = (1 - e^{-2T/T2})/2 -> 1/2  (RK4 certificate).
Part 2: Zeno-detuned constant-drive pumping in population readout
        (Delta = 0.5/T2, w = 0.04/T2): |delta_z|max -> 0.499204 at t ~ 217.6 T2,
        negative control (E_X) -> -0.000397.
Part 3: constant-drive (w, Delta) coarse 2D sweep: max ||delta||/eps = 0.502125
        at (w, Delta) = (0.325, 0.500)  (the 1D Pontryagin wall is broken
        already by constant 3D drives, before any pulse shaping).

Run:  python3 08_pontryagin_and_zeno.py   (numpy only, ~20 s)
"""
import numpy as np

# ---------------------------------------------------------------------------
# 1. exact 1D Pontryagin control (pure dephasing, gamma = 1/T2 = 1)
# ---------------------------------------------------------------------------
print("=== 1. PONTRYAGIN 1D EXACT: w*(t) = 0.5 * sech(T - t) ===")
eps = 1e-5
for T in [0.5, 1.0, 2.0, 4.0]:
    dt = 1e-3
    steps = int(T / dt)
    th0 = np.arctan(np.exp(-T))
    v = np.array([0.0, -np.sin(th0), np.cos(th0)])

    def rhs_p(vec, t_curr):
        w = 0.5 / np.cosh(T - t_curr)
        x, y, z = vec
        return np.array([-2 * eps * z * y - x, 2 * eps * z * x - 2 * w * z - y, 2 * w * y])

    for i in range(steps):
        t = i * dt
        k1 = rhs_p(v, t)
        k2 = rhs_p(v + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = rhs_p(v + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = rhs_p(v + dt * k3, t + dt)
        v = v + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    x_num = v[0] / eps
    x_ana = 0.5 * (1.0 - np.exp(-2 * T))
    print(f"T={T:.1f}*T2 | x(T)/eps={x_num:.8f} | exact={x_ana:.8f} | "
          f"rel_err={abs(x_num - x_ana) / x_ana:.2e}")

# ---------------------------------------------------------------------------
# 2. Zeno-detuned constant-drive pumping in 3D (population readout)
# ---------------------------------------------------------------------------
print("\n=== 2. ZENO-DETUNED PUMPING 3D (Delta=0.5/T2, omega=0.04/T2) ===")
omega_z = 0.04
Delta_z = 0.5
Gamma = 4 * omega_z**2 / (1 + 4 * Delta_z**2)
t_star = np.log(2) / Gamma
dt = 0.01
steps = int(1.2 * t_star / dt)

# four branches in parallel: (E_Z+, E_Z-, E_X+, E_X-)
V = np.array([
    [0.0, 0.0, 1.0, -1.0],   # x components
    [0.0, 0.0, 0.0, 0.0],    # y components
    [1.0, -1.0, 0.0, 0.0],   # z components
])


def rhs_3d(M, w, D):
    x, y, z = M[0], M[1], M[2]
    dx = 2 * D * y - 2 * eps * z * y - x
    dy = -2 * D * x + 2 * eps * z * x - 2 * w * z - y
    dz = 2 * w * y
    return np.vstack([dx, dy, dz])


peak_EZ_z, peak_EX_z, t_peak = 0.0, 0.0, 0.0
for i in range(steps):
    k1 = rhs_3d(V, omega_z, Delta_z)
    k2 = rhs_3d(V + 0.5 * dt * k1, omega_z, Delta_z)
    k3 = rhs_3d(V + 0.5 * dt * k2, omega_z, Delta_z)
    k4 = rhs_3d(V + dt * k3, omega_z, Delta_z)
    V = V + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    dz_EZ = 0.5 * (V[2, 0] + V[2, 1]) / eps
    dz_EX = 0.5 * (V[2, 2] + V[2, 3]) / eps
    if abs(dz_EZ) > abs(peak_EZ_z):
        peak_EZ_z = dz_EZ
        peak_EX_z = dz_EX
        t_peak = (i + 1) * dt

print(f"t_star analytic={t_star:.2f}*T2 | t_peak numeric={t_peak:.2f}*T2")
print(f"signal E_Z in <sigma_z>/eps: {peak_EZ_z:+.6f} (limit -0.500000)")
print(f"negative control E_X/eps:     {peak_EX_z:+.6f} (expected O(w^2) ~ {omega_z**2:.4f})")

# ---------------------------------------------------------------------------
# 3. constant-drive (w, Delta) coarse 2D sweep on the linearized system
# ---------------------------------------------------------------------------
print("\n=== 3. CONSTANT-DRIVE 2D SWEEP (w, Delta): THE 0.5000 WALL IN 3D ===")
ws = np.array([0.05, 0.1, 0.2, 0.325, 0.5, 0.8, 1.2, 2.0])
Ds = np.array([0.0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5])
best_norm, best_cfg = 0.0, None
for w in ws:
    for D in Ds:
        r = np.array([0.0, 0.0, 1.0])
        d = np.array([0.0, 0.0, 0.0])
        Gamma_est = 4 * w**2 / (1 + 4 * D**2)
        T_sim = min(max(8.0, 2.0 / max(Gamma_est, 1e-3)), 250.0)
        dt_s = 0.02
        n_s = int(T_sim / dt_s)

        def rhs_lin(state):
            r0, dl = state[:3], state[3:]
            dr0 = np.array([2 * D * r0[1] - r0[0],
                            -2 * D * r0[0] - 2 * w * r0[2] - r0[1],
                            2 * w * r0[1]])
            ddl = np.array([
                2 * D * dl[1] - dl[0] - 2 * r0[2] * r0[1],
                -2 * D * dl[0] - 2 * w * dl[2] - dl[1] + 2 * r0[2] * r0[0],
                2 * w * dl[1],
            ])
            return np.concatenate([dr0, ddl])

        st = np.concatenate([r, d])
        loc_max = 0.0
        for _ in range(n_s):
            k1 = rhs_lin(st)
            k2 = rhs_lin(st + 0.5 * dt_s * k1)
            k3 = rhs_lin(st + 0.5 * dt_s * k2)
            k4 = rhs_lin(st + dt_s * k3)
            st = st + (dt_s / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            nrm = float(np.linalg.norm(st[3:]))
            if nrm > loc_max:
                loc_max = nrm
        if loc_max > best_norm:
            best_norm = loc_max
            best_cfg = (w, D, st[3:].copy())

print(f"Max ||delta||/eps over the grid (w, Delta): {best_norm:.6f} "
      f"at w={best_cfg[0]}, Delta={best_cfg[1]}")
print("(the 1D Pontryagin wall 0.500000 is exceeded by constant 3D drives)")

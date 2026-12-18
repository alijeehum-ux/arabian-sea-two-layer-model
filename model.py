"""
Two-layer ocean model of Arabian Sea warming
--------------------------------------------
    C1 dT1/dt = F(t) - lam*T1 - gam*(T1 - T2)    (top / mixed layer, 50 m)
    C2 dT2/dt =                 gam*(T1 - T2)    (deep layer, 800 m)

T1, T2 : temperature anomaly relative to 1975 (deg C)
t      : time in years (t = 0 is 1975)
F(t)   : extra heat input at the surface (W/m^2)

Run:  python model.py          (saves figures to ./figures and shows them)
      python model.py --no-show
"""
import os, sys
import numpy as np
import matplotlib
if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------
# 1. Parameters
# ------------------------------------------------------------------
SEC_PER_YEAR = 3.156e7          # seconds in a year
rho, cp = 1025.0, 3990.0        # seawater density (kg/m^3), specific heat (J/kg/K)
h1, h2 = 50.0, 800.0            # layer depths (m)

C1 = rho * cp * h1 / SEC_PER_YEAR   # heat capacity of top layer  (W yr m^-2 K^-1)
C2 = rho * cp * h2 / SEC_PER_YEAR   # heat capacity of deep layer (W yr m^-2 K^-1)
lam = 1.3     # heat lost to the atmosphere per degree of warming (W m^-2 K^-1)
gam = 0.7     # heat exchange between layers per degree of difference (W m^-2 K^-1)

F0 = 3.7      # Case A: sudden constant forcing (W/m^2)
a = 0.0336    # Case B: forcing growth rate, fitted to NOAA ERSST v5 (W/m^2 per year)
A_s = 60.0    # Case C: seasonal heating amplitude (W/m^2)
w = 2 * np.pi # one seasonal cycle per year

# ------------------------------------------------------------------
# 2. Matrix form  T' = M T + b(t)   and its eigenvalues
# ------------------------------------------------------------------
M = np.array([[-(lam + gam) / C1, gam / C1],
              [gam / C2,         -gam / C2]])
r, V = np.linalg.eig(M)
r, V = r.real, V.real
order = np.argsort(r)[::-1]          # r[0] = slow mode, r[1] = fast mode
r, V = r[order], V[:, order]
V = V / V[0]                         # scale eigenvectors so the top entry is 1

# ------------------------------------------------------------------
# 3. Analytical (by-hand) solutions
# ------------------------------------------------------------------
# Case A: F = F0, T(0) = 0  ->  T = Tp + c1 v1 e^{r1 t} + c2 v2 e^{r2 t}
Tp_A = np.array([F0 / lam, F0 / lam])
c_A = np.linalg.solve(V, -Tp_A)
def T_caseA(t):
    t = np.atleast_1d(t)
    return Tp_A[:, None] + (V * c_A) @ np.exp(np.outer(r, t))

# Case B: F = a t, T(0) = 0  ->  Tp = u t + v
u_B = np.array([a / lam, a / lam])
v1 = -(C1 + C2) * a / lam**2
v_B = np.array([v1, v1 - C2 * a / (lam * gam)])
c_B = np.linalg.solve(V, -v_B)
def T_caseB(t):
    t = np.atleast_1d(t)
    return np.outer(u_B, t) + v_B[:, None] + (V * c_B) @ np.exp(np.outer(r, t))

# Case C (approximate): deep layer ignores the seasons, top layer behaves like
# C1 T1' = A sin(wt) - (lam+gam) T1   ->  amplitude and phase lag
amp_C = A_s / np.sqrt((lam + gam)**2 + (C1 * w)**2)
phi_C = np.arctan(C1 * w / (lam + gam))

# ------------------------------------------------------------------
# 4. Numerical solver
# ------------------------------------------------------------------
def simulate(F, t_end, t_eval, max_step=0.05):
    def rhs(t, T):
        T1, T2 = T
        return [(F(t) - lam * T1 - gam * (T1 - T2)) / C1,
                gam * (T1 - T2) / C2]
    sol = solve_ivp(rhs, (0, t_end), [0.0, 0.0], t_eval=t_eval,
                    max_step=max_step, rtol=1e-9, atol=1e-11)
    return sol.y

def simulate_one_layer(F, t_end, t_eval, max_step=0.05):
    sol = solve_ivp(lambda t, T: [(F(t) - lam * T[0]) / C1], (0, t_end), [0.0],
                    t_eval=t_eval, max_step=max_step, rtol=1e-9)
    return sol.y[0]

# ------------------------------------------------------------------
# 5. Figures
# ------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.titlesize": 11,
    "axes.grid": True, "grid.alpha": 0.3, "figure.figsize": (7, 4),
    "savefig.dpi": 200, "legend.fontsize": 8.5, "legend.framealpha": 0.9,
})
TOP, DEEP, ONE, GREY = "#c0392b", "#1f5fa8", "#e67e22", "#7f8c8d"

def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))

# Figure 1: Case A, analytical vs numerical
t1 = np.logspace(-1, 3, 600)
TA = T_caseA(t1)
NA = simulate(lambda t: F0, 1000, t1, max_step=1.0)
fig, ax = plt.subplots()
ax.semilogx(t1, TA[0], color=TOP, lw=3, label=r"Top layer $T_1$ (analytical)")
ax.semilogx(t1, NA[0], "k--", lw=1.2, label=r"Top layer $T_1$ (numerical)")
ax.semilogx(t1, TA[1], color=DEEP, lw=3, label=r"Deep layer $T_2$ (analytical)")
ax.semilogx(t1, NA[1], "k:", lw=1.4, label=r"Deep layer $T_2$ (numerical)")
ax.axhline(F0 / lam, color=GREY, ls="--", lw=1)
ax.text(0.12, F0 / lam - 0.18, r"equilibrium $F_0/\lambda$", color=GREY)
for rr, lab in [(r[1], "fast"), (r[0], "slow")]:
    ax.axvline(-1 / rr, color=GREY, ls=":", lw=1)
    ax.text(-1 / rr * 1.12, 0.15, rf"{lab}: $\tau\approx${-1/rr:.0f} yr", color="#444")
ax.set(xlabel="Years after the forcing is switched on (log scale)",
       ylabel="Temperature anomaly (°C)",
       title="Response to a sudden forcing $F_0 = 3.7$ W m$^{-2}$")
ax.legend(loc="upper left")
save(fig, "fig1_step_response.png")

# Figure 2: phase plane
fig, ax = plt.subplots(figsize=(5.6, 4.8))
ax.plot(TA[1], TA[0], color=TOP, lw=2.5, label="Trajectory $(T_2, T_1)$")
for i, (col, lab) in enumerate([("#27ae60", "slow eigenvector $\\mathbf{v}_1$"),
                                ("#8e44ad", "fast eigenvector $\\mathbf{v}_2$")]):
    v = V[:, i] / np.linalg.norm(V[:, i])
    ax.plot([Tp_A[1] - 3 * v[1], Tp_A[1] + 3 * v[1]],
            [Tp_A[0] - 3 * v[0], Tp_A[0] + 3 * v[0]], color=col, ls="--", lw=1.4, label=lab)
ax.plot(Tp_A[1], Tp_A[0], "ko", ms=6)
ax.annotate("equilibrium", (Tp_A[1], Tp_A[0]), (Tp_A[1] - 1.2, Tp_A[0] + 0.25))
ax.plot(0, 0, "ks", ms=6); ax.annotate("start (1975)", (0, 0), (0.08, -0.3))
ax.set(xlim=(-0.3, 3.3), ylim=(-0.5, 3.3),
       xlabel=r"Deep layer $T_2$ (°C)", ylabel=r"Top layer $T_1$ (°C)",
       title="Phase plane for the sudden-forcing case")
ax.legend(loc="lower right")
save(fig, "fig2_phase_plane.png")

# Figure 3: 1975-2025 with seasons
t3 = np.linspace(0, 50, 8000)
N3 = simulate(lambda t: a * t + A_s * np.sin(w * t), 50, t3, max_step=0.01)
TB3 = T_caseB(t3)
fig, ax = plt.subplots()
ax.plot(1975 + t3, N3[0], color=TOP, lw=0.6, alpha=0.75, label=r"Top layer $T_1$ (with seasons)")
ax.plot(1975 + t3, TB3[0], color="k", lw=1.8, label=r"Top layer trend (Case B, analytical)")
ax.plot(1975 + t3, N3[1], color=DEEP, lw=2.2, label=r"Deep layer $T_2$")
ax.set(xlabel="Year", ylabel="Temperature anomaly (°C)",
       title="Simulated history 1975–2025 with seasonal cycle")
ax.legend(loc="upper left")
save(fig, "fig3_history_seasons.png")

# Figure 4: future scenarios
t4 = np.linspace(0, 325, 4000)
stop = 2030 - 1975
F_stop = lambda t: a * min(t, stop)
N4 = simulate(F_stop, 325, t4, max_step=0.2)
t4b = t4[t4 <= 125]
N4b = simulate(lambda t: a * t, 125, t4b, max_step=0.2)
fig, ax = plt.subplots()
ax.plot(1975 + t4b, N4b[0], color=GREY, lw=1.8, label=r"Forcing keeps rising: top layer")
ax.plot(1975 + t4, N4[0], color=TOP, lw=2.5, label=r"Forcing frozen in 2030: top layer $T_1$")
ax.plot(1975 + t4, N4[1], color=DEEP, lw=2.5, label=r"Forcing frozen in 2030: deep layer $T_2$")
ax.axhline(a * stop / lam, color="k", ls="--", lw=1)
ax.text(2205, a * stop / lam + 0.05, "final equilibrium", fontsize=8.5)
ax.axvline(2030, color="k", ls=":", lw=1)
ax.text(2034, 0.08, "forcing\nfrozen", fontsize=8.5)
ax.set(xlabel="Year", ylabel="Warming since 1975 (°C)", ylim=(0, 2.6),
       title="Future scenarios to 2300")
ax.legend(loc="upper left")
save(fig, "fig4_future_scenarios.png")

# Figure 5: one-layer vs two-layer
one4 = simulate_one_layer(F_stop, 325, t4, max_step=0.2)
fig, ax = plt.subplots()
ax.plot(1975 + t4, one4, color=ONE, lw=2.5, ls="--", label="One-layer model")
ax.plot(1975 + t4, N4[0], color=TOP, lw=2.5, label="Two-layer model (top layer)")
ax.fill_between(1975 + t4, N4[0], one4, where=t4 > stop, color=ONE, alpha=0.12,
                label="Warming still to come in the two-layer model")
ax.axvline(2030, color="k", ls=":", lw=1)
ax.set(xlabel="Year", ylabel="Warming since 1975 (°C)", ylim=(0, 2.0),
       title="One-layer vs two-layer model (forcing frozen in 2030)")
ax.legend(loc="lower right")
save(fig, "fig5_one_vs_two_layer.png")

# ------------------------------------------------------------------
# 6. Key numbers
# ------------------------------------------------------------------
def at(year, arr): return arr[np.argmin(abs(t4 - (year - 1975)))]
print(f"C1 = {C1:.2f}, C2 = {C2:.1f}  (W yr m^-2 K^-1)")
print("Matrix M =\n", np.round(M, 5))
print(f"trace = {np.trace(M):.5f}, det = {np.linalg.det(M):.6f}")
print(f"eigenvalues r1 (slow) = {r[0]:.5f}, r2 (fast) = {r[1]:.5f}")
print(f"timescales: slow = {-1/r[0]:.1f} yr, fast = {-1/r[1]:.2f} yr")
print(f"eigenvectors: v1 = (1, {V[1,0]:.4f}), v2 = (1, {V[1,1]:.4f})")
print(f"Case A: Tp = {Tp_A[0]:.4f}, c1 = {c_A[0]:.4f}, c2 = {c_A[1]:.4f}")
print(f"Case B: u = {u_B[0]:.5f} C/yr, v = ({v_B[0]:.4f}, {v_B[1]:.4f}), c1 = {c_B[0]:.4f}, c2 = {c_B[1]:.4f}")
print(f"Case C: seasonal amplitude = {amp_C:.3f} C, lag = {np.degrees(phi_C):.1f} deg = {phi_C/w*12:.2f} months")
print(f"Max |analytical - numerical| (Case A) = {np.abs(TA - NA).max():.2e}")
print(f"Case B T1 at 2025 = {T_caseB(50)[0,0]:.3f} C; trend over 2015-2025 = {(T_caseB(50)[0,0]-T_caseB(40)[0,0])*10/10:.3f} C/decade")
print(f"Frozen-2030 scenario, top layer: 2030 {at(2030,N4[0]):.2f}, 2050 {at(2050,N4[0]):.2f}, "
      f"2100 {at(2100,N4[0]):.2f}, 2300 {at(2300,N4[0]):.2f}, equilibrium {a*stop/lam:.2f}")
print(f"Frozen-2030 one-layer: 2030 {at(2030,one4):.2f}, 2050 {at(2050,one4):.2f}, 2100 {at(2100,one4):.2f}")
print(f"Keeps-rising top layer 2100: {N4b[0][-1]:.2f}")

if "--no-show" not in sys.argv:
    plt.show()

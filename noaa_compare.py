"""
checks my two-layer model against real data
NOAA sea surface temps for the Arabian Sea, 1975-2025
also finds the value of a that fits best

first run downloads the data (~140MB), after that it's saved
"""
import os, sys, urllib.request
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

URL = "https://downloads.psl.noaa.gov/Datasets/noaa.ersst.v5/sst.mnmean.nc"
FILE = sys.argv[1] if len(sys.argv) > 1 else "sst.mnmean.nc"
os.makedirs("figures", exist_ok=True)

if not os.path.exists(FILE):
    print("Downloading NOAA ERSST v5 (one time, ~140 MB)...")
    urllib.request.urlretrieve(URL, FILE)

# ---------------- 1. Arabian Sea box average ----------------
ds = xr.open_dataset(FILE)
sst = ds["sst"].sortby("lat").sel(lat=slice(10, 25), lon=slice(55, 75))
weights = np.cos(np.deg2rad(sst["lat"]))
box = sst.weighted(weights).mean(("lat", "lon")).sel(time=slice("1971", "2025"))

# ---------------- 2. Remove seasons -> anomalies ----------------
clim = box.sel(time=slice("1971", "1980")).groupby("time.month").mean()
anom = box.groupby("time.month") - clim
annual = anom.groupby("time.year").mean().to_series()
annual = annual[(annual.index >= 1975) & (annual.index <= 2025)]
years = annual.index.values.astype(float)
smooth = annual.rolling(10, center=True).mean()
slope, intercept = np.polyfit(years, annual.values, 1)
print(f"Observed trend 1975-{int(years[-1])}: {slope*10:.3f} C per decade")

# ---------------- 3. Two-layer model, Case B ----------------
SEC = 3.156e7
C1, C2 = 1025 * 3990 * 50 / SEC, 1025 * 3990 * 800 / SEC
lam, gam, a0 = 1.3, 0.7, 0.04
A = np.array([[-(lam + gam) / C1, gam / C1], [gam / C2, -gam / C2]])
r, V = np.linalg.eig(A); r, V = r.real, V.real; V = V / V[0]
def T1_caseB(t, a):
    u = a / lam
    v1 = -(C1 + C2) * a / lam**2
    v = np.array([v1, v1 - C2 * a / (lam * gam)])
    c = np.linalg.solve(V, -v)
    return u * t + v[0] + (c * V[0]) @ np.exp(np.outer(r, t))

t = years - 1975
model0 = T1_caseB(t, a0)
obs = annual.values - annual.values[:5].mean()          # put the obs on the same 1975 start
a_fit = a0 * np.dot(obs, model0) / np.dot(model0, model0)  # least squares, model is linear in a
model_fit = T1_caseB(t, a_fit)
rmse = np.sqrt(np.mean((obs - model_fit) ** 2))
print(f"Best-fit forcing growth a = {a_fit:.4f} W/m^2/yr (report used {a0}), RMSE = {rmse:.3f} C")

# ---------------- 4. Plot ----------------
plt.rcParams.update({"font.family": "serif", "axes.grid": True, "grid.alpha": .3, "savefig.dpi": 200})
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(years, obs, "o-", color="#7f8c8d", ms=3, lw=1, label="NOAA ERSST v5, yearly anomaly")
ax.plot(years, smooth.values - annual.values[:5].mean(), color="k", lw=2, label="10-year moving average")
ax.plot(years, model0, color="#c0392b", lw=2, ls="--", label=f"Two-layer model, a = {a0}")
ax.plot(years, model_fit, color="#c0392b", lw=2.5, label=f"Two-layer model, best fit a = {a_fit:.3f}")
ax.set(xlabel="Year", ylabel="Warming since 1975 (°C)",
       title="Arabian Sea (10–25°N, 55–75°E): observations vs two-layer model")
ax.legend(fontsize=8.5, loc="upper left")
fig.tight_layout(); fig.savefig("figures/fig6_noaa_vs_model.png")
print("Saved figures/fig6_noaa_vs_model.png")
plt.show()

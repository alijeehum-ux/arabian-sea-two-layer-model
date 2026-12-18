# Committed Warming in the Arabian Sea: A Two-Layer Ocean Model

A differential-equations model of how the upper Arabian Sea warms when extra heat is added at the surface, and why it keeps warming long after the heating stops increasing. The model is **tested against 50 years of NOAA sea surface temperature data (1975–2025)**.

![Model vs NOAA observations](figures/fig6_noaa_vs_model.png)

## The model

The ocean is split into a thin **top layer** (50 m) that reacts fast and a much larger **deep layer** (800 m) that reacts slowly:

$$C_1 \frac{dT_1}{dt} = F(t) - \lambda T_1 - \gamma (T_1 - T_2)$$

$$C_2 \frac{dT_2}{dt} = \gamma (T_1 - T_2)$$

- $T_1, T_2$: warming of each layer since 1975 (°C)
- $F(t)$: extra heating at the surface (W/m²)
- $\lambda$: heat lost to the atmosphere, $\gamma$: heat passed from top to deep

This is a linear system $\mathbf{T}' = A\mathbf{T} + \mathbf{b}(t)$, solved **by hand with the eigenvalue method** and checked **numerically with `scipy.integrate.solve_ivp`**.

## Validation against NOAA data

`noaa_compare.py` downloads NOAA ERSST v5, averages the Arabian Sea box (10–25°N, 55–75°E), turns it into yearly anomalies since 1975 and fits the one uncertain parameter, the forcing growth rate $a$, by least squares.

| | |
|---|---|
| Observed trend, 1975–2025 | **0.16 °C per decade** |
| Fitted forcing growth rate | $a = 0.0336$ W/m²/yr (initial guess 0.04) |
| Model error (RMSE, yearly) | 0.20 °C |

The fitted model follows the 10-year moving average closely. What's left over is year-to-year natural variability (e.g. El Niño years 1998, 2010, 2024).

## Key results

- The eigenvalues of $A$ are $-0.311$ and $-0.0044$ per year, so the ocean has **two timescales: about 3 years and about 230 years**.
- After a sudden jump in heating, the top layer gets about **64% of its final warming within a decade**. The rest takes centuries, because the deep ocean keeps absorbing heat.
- Using the NOAA-fitted model, if the forcing stopped rising in 2030, the top layer would still warm from **0.9 °C (2030) to 1.1 °C (2100) to 1.3 °C (2300)**. This is **committed warming**. A one-layer model says warming stops by 2050 and misses it completely (about 0.4 °C).

## Files

| File | What it is |
|------|-----------|
| `report.pdf` | Written report: formulation, hand solution, NOAA validation, predictions |
| `model.py` | The model: analytical + numerical solutions, saves all figures |
| `model.ipynb` | Same thing as a step-by-step notebook with graphs inline |
| `noaa_compare.py` | Compares the model with real NOAA sea surface temperature data |
| `figures/` | All graphs |

## How to run

```bash
pip install -r requirements.txt
python model.py            # prints eigenvalues and predictions, saves figures/
python noaa_compare.py     # downloads NOAA ERSST v5 and compares with the model
```

## Next steps

- Fit $\lambda$ and $\gamma$ too (only $a$ is fitted now), and add a deep-layer check against subsurface data.
- Look at decadal variability in the observations that the model cannot explain (monsoon, Indian Ocean Dipole).

## Author

Muhammad Ali Humayun, BS Mathematics, IBA Karachi
Course project for *Introduction to Differential Equations* (Instructor: Ms. Shabana), December 2026.

# Membrane Reactor Digital Twin: Hybrid Physics + ML
**L'Oréal Sustainability Challenge (L'Oréal LEAN) | Process Intensification**

## Case Competition Poster
[![L'Oréal LEAN poster](loreal_poster.png)](loreal_poster.pdf)
*Click the poster to open the full-resolution PDF.*

## Problem
Batch reaction and separation in cosmetic manufacturing is equilibrium-limited and uses a lot of solvent, water and energy. The poster above proposes membrane reactors (EMR for high-value extraction, MBR for effluent treatment). This repository tests the concept with a Python digital twin.

## Simulation dashboard
![dashboard](dashboard.png)

## What's inside
1. **Process model:** ODE mass balances for a reversible enzymatic esterification (Arrhenius kinetics, water inhibition) in batch vs membrane reactor, with fouling-dependent permeability.
2. **ML surrogate + optimisation:** 1,500 Latin-hypercube simulated experiments, a gradient-boosting surrogate (R² 0.98), and differential-evolution optimisation, verified on the ODE model.
3. **Time-series ML (400 h simulated run):** physics-informed soft sensor for conversion (R² 0.93), 6 h-ahead flux forecast (MAE 0.041 vs 0.060 persistence baseline), and Isolation Forest fault detection (4/4 events caught, 1 false alarm).

## Results (simulated, per kg product vs batch at equal conditions)
| Energy | Solvent | Water |
|---|---|---|
| -42.6% | -72.4% | -69.3% |

## Assumptions and limits
Kinetic parameters and energy, solvent and water coefficients are illustrative, and the 400 h time series is synthetic. The next step is validation against real plant data (Phase 0 baseline in the poster's pilot plan).

## Run it
```bash
## How to run

### Google Colab (easiest, for beginners)
Open https://colab.research.google.com, create a new notebook, paste this into one cell and press the play button:

```python
!git clone https://github.com/Krishna-stack111/Loreal-Sustainability-Challenge-Membrane-reactor.git
%cd Loreal-Sustainability-Challenge-Membrane-reactor
!pip install -q -r requirements.txt
!python membrane_reactor_ml.py
```

### On your own computer (terminal)

```bash
git clone https://github.com/Krishna-stack111/Loreal-Sustainability-Challenge-Membrane-reactor.git
cd Loreal-Sustainability-Challenge-Membrane-reactor
pip install -r requirements.txt
python membrane_reactor_ml.py
```
```
Outputs: `dashboard.png`, `results.json`, `continuous_run_data.csv`.

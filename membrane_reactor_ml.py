"""
L'Oreal LEAN -- Membrane Reactor Digital Twin + ML
Author: K2 (Krishna Malode) | Run:  python membrane_reactor_ml.py

Pipeline
 1. Process model  : equilibrium-limited enzymatic esterification, A + B <-> C + W
                     Batch reactor vs Membrane reactor (water removal, fouling).
 2. DOE + Surrogate: 1500 simulated experiments -> Gradient Boosting surrogate (yield, energy).
 3. Optimisation   : differential evolution on the surrogate, verified on the ODE model.
 4. Time-series ML : 400 h continuous-run data (synthetic, noisy, with fouling + faults)
                     a) soft sensor for conversion   b) 6 h-ahead flux forecast
                     c) Isolation-Forest fault / fouling-event detection.
All cost/energy/solvent coefficients are ILLUSTRATIVE -> replace with Phase 0 baseline data.
"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import differential_evolution
from scipy.stats import qmc
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

OUT = "."
rng = np.random.default_rng(42)
KEQ, KI = 4.0, 2.0            # equilibrium constant, water inhibition

# ------------------------------------------------------------------ 1. PROCESS MODEL
def simulate(T, E, kp0, TMP, ratio, t_end, membrane=True, kf=0.004, traj=False):
    k = 0.08 * E * np.exp(-5500 * (1 / (T + 273.15) - 1 / 333.15))     # Arrhenius, E = enzyme g/L
    def f(t, y):
        A, B, C, W, F = y
        r = k * (A * B - C * W / KEQ) / (1 + KI * W)                   # reversible + water inhibition
        kp = kp0 / (1 + F) if membrane else 0.0                        # permeability decays with fouling
        return [-r, -r, r - 0.02 * kp * C, r - kp * W, kf * TMP * (1 + C) if membrane else 0]
    ts = np.linspace(0, t_end, 120)
    s = solve_ivp(f, (0, t_end), [1, ratio, 0, 0, 0], t_eval=ts, rtol=1e-6, atol=1e-9)
    yld = s.y[2, -1]
    # illustrative KPI model (per kg product)
    heat = 0.04 * (T - 25) * t_end / 8
    if membrane:
        energy = (heat + 0.06 * TMP * kp0 * t_end / 8 + 0.10) / max(yld, .05)
        solvent, water = 1.2 / max(yld, .05), 2.0 / max(yld, .05)
    else:
        energy = (heat + 0.90) / max(yld, .05)                         # + distillation / washing
        solvent, water = 4.0 / max(yld, .05), 6.0 / max(yld, .05)
    res = dict(yield_=yld, energy=energy, solvent=solvent, water=water)
    return (res, s) if traj else res

base_cfg = dict(T=60, E=5, kp0=0, TMP=0, ratio=1.0, t_end=8, membrane=False)
batch, s_b = simulate(**base_cfg, traj=True)
mem_cfg = dict(T=60, E=5, kp0=0.4, TMP=2, ratio=1.0, t_end=8, membrane=True)
mem, s_m = simulate(**mem_cfg, traj=True)

# ------------------------------------------------------------------ 2. DOE + SURROGATE
names = ["T", "E", "kp0", "TMP", "ratio", "t_end"]
lo, hi = [40, 1, 0.05, 0.5, 1.0, 4], [70, 10, 1.0, 4.0, 2.0, 12]
X = qmc.scale(qmc.LatinHypercube(d=6, seed=1).random(1500), lo, hi)
rows = [simulate(**dict(zip(names, x)), membrane=True) for x in X]
Y = pd.DataFrame(rows)
Xtr, Xte, ytr, yte = train_test_split(X, Y, test_size=0.2, random_state=0)
sur = {k: GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=0)
          .fit(Xtr, ytr[k]) for k in ["yield_", "energy"]}
sur_scores = {k: dict(R2=r2_score(yte[k], sur[k].predict(Xte)),
                      MAE=mean_absolute_error(yte[k], sur[k].predict(Xte))) for k in sur}
pi = permutation_importance(sur["yield_"], Xte, yte["yield_"], n_repeats=10, random_state=0)

# ------------------------------------------------------------------ 3. OPTIMISATION
def obj(x):
    x = np.atleast_2d(x)
    return float(-sur["yield_"].predict(x)[0] + 0.05 * sur["energy"].predict(x)[0])
de = differential_evolution(obj, list(zip(lo, hi)), seed=3, maxiter=60, tol=1e-6)
opt_cfg = dict(zip(names, de.x))
opt = simulate(**opt_cfg, membrane=True)     # verify on first-principles model
batch_fair = simulate(**{**opt_cfg, 'kp0': 0, 'TMP': 0}, membrane=False)   # same T,E,ratio,time -> apples-to-apples

# ------------------------------------------------------------------ 4. TIME-SERIES (continuous run)
N = 400
t = np.arange(N)
F, since, act = 0.0, 0, 1.0
J0, rec = 1.0, []
events = rng.choice(np.arange(60, N - 20), 5, replace=False)
is_event = np.zeros(N, int)
for i in t:
    F += 0.012 * (1 + 0.3 * np.sin(i / 20)) + rng.normal(0, 0.002)
    if i in events:
        F += rng.uniform(0.4, 0.8); is_event[i:i + 3] = 1               # feed contamination / pump fault
    flux = J0 / (1 + F)
    if flux < 0.6 * J0:                                                 # reactive backflush
        F *= 0.15; since = 0
    since += 1; act *= 0.998
    X_true = 0.93 * act * (flux / J0) ** 0.35
    rec.append(dict(t=i, flux=flux * (1 + rng.normal(0, .015)), TMP=2 + rng.normal(0, .05),
                    T=60 + rng.normal(0, .4), perm_water=0.25 * flux + rng.normal(0, .005),
                    pump_current=5 * (1 + 0.5 * F) + rng.normal(0, .08) + 1.5 * is_event[i],
                    feed_flow=1 + rng.normal(0, .02), since_bf=since,
                    conv=X_true + rng.normal(0, .008), event=is_event[i]))
d = pd.DataFrame(rec)

# (a) soft sensor: conversion from cheap online signals (lab sample only every ~8 h)
feats = ["flux", "TMP", "T", "perm_water", "pump_current", "feed_flow", "since_bf"]
cut = int(0.7 * N)                                                      # time-ordered split, no leakage
from sklearn.linear_model import Ridge
lin = lambda df: np.c_[np.log(df.flux.clip(.05)), df.t]                 # physics-informed: log X ~ a*log J + b*t (enzyme decay)
tr, te = d.loc[:cut - 1], d.loc[cut:]
ridge = Ridge(alpha=1e-3).fit(lin(tr), np.log(tr.conv))
res_m = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=0)
res_m.fit(tr[feats], tr.conv - np.exp(ridge.predict(lin(tr))))          # ML corrects the residual
p_ss = np.exp(ridge.predict(lin(te))) + res_m.predict(te[feats])
ss_sc = dict(R2=r2_score(te.conv, p_ss), MAE=mean_absolute_error(te.conv, p_ss))

# (b) 6 h-ahead flux forecast
H = 6
for l in (1, 3, 6):
    d[f"flux_l{l}"] = d.flux.shift(l)
d["slope"] = d.flux.diff(3)
d["target"] = d.flux.shift(-H)
ff = ["flux", "flux_l1", "flux_l3", "flux_l6", "slope", "pump_current", "since_bf"]
dd = d.dropna().reset_index(drop=True)
c2 = int(0.7 * len(dd))
fm = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0)
fm.fit(dd.loc[:c2 - 1, ff], dd.loc[:c2 - 1, "target"])
p_fc = fm.predict(dd.loc[c2:, ff])
naive = dd.loc[c2:, "flux"].values                                      # persistence baseline
fc_sc = dict(R2=r2_score(dd.target[c2:], p_fc), MAE=mean_absolute_error(dd.target[c2:], p_fc),
             MAE_persistence=mean_absolute_error(dd.target[c2:], naive))

# (c) fault / fouling-event detection (unsupervised)
af = ["flux", "pump_current", "perm_water"]
d["dflux"] = d.flux.diff().fillna(0); d["dpump"] = d.pump_current.diff().fillna(0)
af = ["dflux", "dpump"]
iso = IsolationForest(contamination=0.03, random_state=0).fit(d[af])
d["alarm"] = (iso.predict(d[af]) == -1).astype(int)
ev_idx = np.where(np.diff(np.r_[0, d.event]) == 1)[0]
detected = sum(d.alarm[i:i + 4].any() for i in ev_idx)
false_alarms = int(((d.alarm == 1) & (d.event.rolling(4, min_periods=1).max() == 0)).sum())

# ------------------------------------------------------------------ KPIs + FIGURE
kp = lambda k: 100 * (1 - mem[k] / batch[k]) if k != "yield_" else 100 * (mem[k] - batch[k]) / batch[k]
kpis = {"batch": batch, "membrane_baseline": mem, "membrane_ML_optimised": opt,
        "ML_optimum_setpoints": {k: round(float(v), 3) for k, v in opt_cfg.items()},
        "batch_same_conditions": batch_fair,
        "reduction_vs_batch_%": {k: round(100 * (1 - opt[k] / batch_fair[k]), 1) for k in ["energy", "solvent", "water"]}
                                 | {"yield_gain_%": round(100 * (opt["yield_"] - batch_fair["yield_"]) / batch_fair["yield_"], 1)},
        "surrogate": sur_scores, "soft_sensor": ss_sc, "flux_forecast_6h": fc_sc,
        "fault_detection": dict(events=len(ev_idx), detected=int(detected), false_alarms=false_alarms)}
json.dump(kpis, open(f"{OUT}/results.json", "w"), indent=2, default=float)
d.to_csv(f"{OUT}/continuous_run_data.csv", index=False)

fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
a = ax[0, 0]; a.plot(s_b.t, s_b.y[2], label="Batch (equilibrium-limited)", lw=2)
a.plot(s_m.t, s_m.y[2], label="Membrane reactor", lw=2); a.axhline(2 / 3, ls=":", c="grey")
a.set(title="1. Process model: yield vs time", xlabel="h", ylabel="Product (mol/mol A)"); a.legend()
a = ax[0, 1]; pr = sur["yield_"].predict(Xte); a.scatter(yte["yield_"], pr, s=6, alpha=.5)
a.plot([0, 1], [0, 1], "r--"); a.set(title=f"2. ML surrogate (R²={sur_scores['yield_']['R2']:.3f})",
                                      xlabel="ODE model", ylabel="Surrogate")
a = ax[0, 2]; o = np.argsort(pi.importances_mean); a.barh(np.array(names)[o], pi.importances_mean[o])
a.set(title="3. What drives yield? (permutation importance)")
a = ax[1, 0]; a.plot(d.t[cut:], d.conv[cut:], label="Lab/true", lw=1); a.plot(d.t[cut:], p_ss, label="Soft sensor", lw=1.5)
a.set(title=f"4. Soft sensor (test R²={ss_sc['R2']:.2f})", xlabel="h", ylabel="Conversion"); a.legend()
a = ax[1, 1]; a.plot(dd.t[c2:], dd.target[c2:], label=f"Actual flux (t+{H}h)", lw=1)
a.plot(dd.t[c2:], p_fc, label="Forecast", lw=1.5)
al = d[d.alarm == 1]; a.scatter(al.t[al.t >= dd.t[c2]], al.flux[al.t >= dd.t[c2]], c="r", s=25, label="Anomaly alarm", zorder=3)
a.set(title=f"5. Fouling forecast + fault alarms (MAE {fc_sc['MAE']:.3f})", xlabel="h", ylabel="Norm. flux"); a.legend()
a = ax[1, 2]; ks = ["energy", "solvent", "water"]; x = np.arange(3)
a.bar(x - .2, [100] * 3, .4, label="Batch = 100%"); a.bar(x + .2, [100 * opt[k] / batch_fair[k] for k in ks], .4, label="ML-optimised membrane")
a.set_xticks(x, ["Energy", "Solvent", "Water"]); a.set(title="6. KPIs per kg product (illustrative)", ylim=(0, 130)); a.legend()
plt.suptitle("L'Oréal LEAN — Membrane Reactor: Process Model + Machine Learning", fontsize=15, weight="bold")
plt.tight_layout(); plt.savefig(f"{OUT}/dashboard.png", dpi=140)

print(json.dumps(kpis, indent=2, default=float))

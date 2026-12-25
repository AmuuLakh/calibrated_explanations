"""
Probabilistic Factual Calibrated Explanations for Regression (PFCER)
Part 1 Reproduction (David) — aligned with team_project/repro_pccer.py:
  1. Group-compatible run (3 seeds) + Venn-Abers probability calibration checks
  2. Paper Table 2 protocol (100 runs, cal=500, test=10, threshold=0.5)
     using the authors' housing.csv (semicolon-delimited, float64).

Run from the repository root:
    uv run --active team_project/repro_PFCER.py
"""

import gc
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from calibrated_explanations import CalibratedExplainer

THRESHOLD = 0.5
N_RUNS = 100
N_CAL = 500
N_TEST = 10
PAPER_CSV = "team_project/reproduction/data/housing.csv"

os.makedirs("team_project", exist_ok=True)

# ---------------------------------------------------------------------
# 1. Data: exact same loading & normalization as repro_pccer.py
# ---------------------------------------------------------------------
if os.path.exists(PAPER_CSV):
    df = pd.read_csv(PAPER_CSV, delimiter=";", dtype=np.float64).dropna()
    X = df.drop("median_house_value", axis=1).to_numpy()
    y_raw = df["median_house_value"].to_numpy()
    data_source = "paper housing.csv"
else:
    data = fetch_california_housing(as_frame=True)
    X = data.data.to_numpy()
    y_raw = data.target.to_numpy()
    data_source = "sklearn fetch_california_housing"

y_norm = (y_raw - y_raw.min()) / (y_raw.max() - y_raw.min())
print(f"Data: {data_source} ({X.shape[0]} rows, {X.shape[1]} features)")


def compute_top_feature_variance(weight_matrix: np.ndarray) -> float:
    """Paper Section 4.2 metric: mean variance of the mode rank-1 feature's weight."""
    n_runs, n_test, _ = weight_matrix.shape
    variances = []
    for j in range(n_test):
        top = [int(np.argmax(np.abs(weight_matrix[r, j]))) for r in range(n_runs)]
        mode_feature = Counter(top).most_common(1)[0][0]
        variances.append(np.var(weight_matrix[:, j, mode_feature]))
    return float(np.mean(variances))


def pfcer_weights(explainer, x):
    """Run PFCER and return (weights, probs, lows, highs, elapsed_sec)."""
    t0 = time.perf_counter()
    exps = explainer.explain_factual(x, threshold=THRESHOLD)
    elapsed = time.perf_counter() - t0

    weights = np.array([e.feature_weights["predict"] for e in exps])
    probs = np.array([e.prediction["predict"] for e in exps])
    lows = np.array([e.prediction["low"] for e in exps])
    highs = np.array([e.prediction["high"] for e in exps])

    del exps
    gc.collect()
    return weights, probs, lows, highs, elapsed


# =====================================================================
# PART A: Group-compatible PFCER run (3 seeds) + probability checks
# =====================================================================
print("\n=== Part A: Group-compatible PFCER (3 seeds) ===")
group_results = []

for seed in [0, 1, 2]:
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_norm, test_size=0.4, random_state=seed
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed
    )
    X_cal_500, y_cal_500 = X_cal[:N_CAL], y_cal[:N_CAL]
    X_sample, y_sample = X_test[:50], y_test[:50]

    model = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
    model.fit(X_train, y_train)

    np.random.seed(seed)
    explainer = CalibratedExplainer(model, X_cal_500, y_cal_500, mode="regression", seed=seed)
    w, probs, lows, highs, runtime = pfcer_weights(explainer, X_sample)

    true_below = (y_sample <= THRESHOLD).astype(float)
    bounds_valid = bool(
        np.all((lows >= 0.0) & (lows <= probs + 1e-9) & (probs <= highs + 1e-9) & (highs <= 1.0))
    )
    brier_score = float(np.mean((probs - true_below) ** 2))

    group_results.append({
        "seed": seed,
        "threshold": THRESHOLD,
        "n_cal": len(X_cal_500),
        "n_explained": len(X_sample),
        "runtime_sec": round(runtime, 3),
        "runtime_per_instance_sec": round(runtime / len(X_sample), 4),
        "mean_abs_weight": round(float(np.mean(np.abs(w))), 4),
        "std_abs_weight": round(float(np.std(np.mean(np.abs(w), axis=1))), 4),
        "mean_P_y_le_t": round(float(np.mean(probs)), 4),
        "empirical_y_le_t": round(float(np.mean(true_below)), 4),
        "brier_score": round(brier_score, 4),
        "va_bounds_valid": bounds_valid,
    })
    print(
        f"Seed {seed} | {runtime:.2f}s ({runtime / len(X_sample):.4f}s/inst) | "
        f"mean P(y<=0.5)={np.mean(probs):.3f} vs empirical={np.mean(true_below):.3f} | "
        f"Brier={brier_score:.4f} | VA bounds OK={bounds_valid}"
    )

    del explainer
    gc.collect()

pd.DataFrame(group_results).to_csv("team_project/pfcer_results.csv", index=False)
print("Saved team_project/pfcer_results.csv")


# =====================================================================
# PART B: Paper Table 2 exact protocol (100 runs, cal=500, test=10)
# =====================================================================
print(f"\n=== Part B: Paper Table 2 Protocol (N_RUNS={N_RUNS}, cal={N_CAL}, test={N_TEST}) ===")
X_pool, X_test_fixed, y_pool, _ = train_test_split(
    X, y_norm, test_size=N_TEST, random_state=42
)

# --- Stability: fixed model & calibration set, explainer seed varies ---
X_tr_f, X_cal_f, y_tr_f, y_cal_f = train_test_split(
    X_pool, y_pool, test_size=N_CAL, random_state=42
)
fixed_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(X_tr_f, y_tr_f)

stab_w, stab_t = [], []
for run in range(N_RUNS):
    np.random.seed(run)
    explainer = CalibratedExplainer(fixed_model, X_cal_f, y_cal_f, mode="regression", seed=run)
    w, _, _, _, elapsed = pfcer_weights(explainer, X_test_fixed)
    stab_w.append(w)
    stab_t.append(elapsed / N_TEST)
    del explainer
    gc.collect()
    print(f"stability run {run + 1}/{N_RUNS}", end="\r", flush=True)
print()

# --- Robustness: new split & new model per run, fixed seed 42 ---
rob_w = []
for run in range(N_RUNS):
    X_tr_r, X_cal_r, y_tr_r, y_cal_r = train_test_split(
        X_pool, y_pool, test_size=N_CAL, random_state=run
    )
    model_r = RandomForestRegressor(n_estimators=100, random_state=run, n_jobs=-1).fit(X_tr_r, y_tr_r)
    np.random.seed(42)
    explainer_r = CalibratedExplainer(model_r, X_cal_r, y_cal_r, mode="regression", seed=42)
    w, _, _, _, _ = pfcer_weights(explainer_r, X_test_fixed)
    rob_w.append(w)
    del model_r, explainer_r
    gc.collect()
    print(f"robustness run {run + 1}/{N_RUNS}", end="\r", flush=True)
print()

table2_comparison = pd.DataFrame([
    {
        "method": "PFCER (Reproduced)",
        "data_source": data_source,
        "n_runs": N_RUNS,
        "stability_var": compute_top_feature_variance(np.array(stab_w)),
        "robustness_var": compute_top_feature_variance(np.array(rob_w)),
        "runtime_sec_per_instance": round(float(np.mean(stab_t)), 4),
    },
    {
        "method": "PFCER (Paper Table 2)",
        "data_source": "paper housing.csv",
        "n_runs": 100,
        "stability_var": 2.7e-3,
        "robustness_var": 3.5e-2,
        "runtime_sec_per_instance": 0.066,
    },
])
table2_comparison.to_csv("team_project/pfcer_table2_reproduction.csv", index=False)
print("\nTable 2 Comparison:")
print(table2_comparison.to_string(index=False))
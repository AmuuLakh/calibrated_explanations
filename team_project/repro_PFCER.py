"""
Probabilistic Factual Calibrated Explanations for Regression (PFCER)
Part 1 Reproduction:
  1. Group-compatible run (same 3 seeds structure as FCER)
  2. Paper Table 2 protocol (normalized y in [0, 1], threshold=0.5,
     500 calibration instances, 10 fixed test instances, stability,
     robustness, per-instance runtime, and threshold probability checks).
"""

import os
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from calibrated_explanations import CalibratedExplainer

os.makedirs("team_project", exist_ok=True)

# ---------------------------------------------------------------------
# 1. Load California Housing and normalize target y to [0, 1] (Sec 4.2)
# ---------------------------------------------------------------------
data = fetch_california_housing(as_frame=True)
X = data.data.to_numpy()
y_raw = data.target.to_numpy()
y_norm = (y_raw - y_raw.min()) / (y_raw.max() - y_raw.min())

THRESHOLD = 0.5  # Paper Section 4.2: midpoint of normalized target [0, 1]


def compute_top_feature_variance(weight_matrix: np.ndarray) -> float:
    """
    Paper Section 4.2 metric:
    weight_matrix has shape (n_runs, n_test, n_features).
    For each test instance, find the mode of the rank-1 feature (by |weight|)
    across runs, compute the variance of that feature's weights across runs,
    and return the mean variance over all test instances.
    """
    n_runs, n_test, _ = weight_matrix.shape
    variances = []
    for j in range(n_test):
        top_features = [int(np.argmax(np.abs(weight_matrix[r, j]))) for r in range(n_runs)]
        mode_feature = Counter(top_features).most_common(1)[0][0]
        w_series = weight_matrix[:, j, mode_feature]
        variances.append(np.var(w_series))
    return float(np.mean(variances))


# =====================================================================
# PART A: Group-compatible PFCER run (3 seeds, aligned with fcer_results)
# =====================================================================
print("=== Part A: Group-compatible PFCER (3 seeds) ===")
seeds = [0, 1, 2]
group_results = []

for seed in seeds:
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_norm, test_size=0.4, random_state=seed
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed
    )

    # Match paper's 500-instance calibration budget so Venn-Abers + CPS stays fast
    X_cal_500, y_cal_500 = X_cal[:500], y_cal[:500]
    X_sample, y_sample = X_test[:50], y_test[:50]

    model = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
    model.fit(X_train, y_train)

    np.random.seed(seed)
    explainer = CalibratedExplainer(model, X_cal_500, y_cal_500, mode="regression")

    # Measure explanation call only (per paper Section 4.2)
    t0 = time.perf_counter()
    explanations = explainer.explain_factual(X_sample, threshold=THRESHOLD)
    runtime = time.perf_counter() - t0

    avg_weights = []
    probs, lows, highs = [], [], []
    for exp in explanations:
        weights = exp.feature_weights["predict"]
        avg_weights.append(np.mean(np.abs(weights)))
        probs.append(exp.prediction["predict"])
        lows.append(exp.prediction["low"])
        highs.append(exp.prediction["high"])

    probs = np.array(probs)
    lows = np.array(lows)
    highs = np.array(highs)
    true_below = (y_sample <= THRESHOLD).astype(float)

    # Verify Venn-Abers probability bounds: 0 <= low <= predict <= high <= 1
    bounds_valid = bool(
        np.all((lows >= 0.0) & (lows <= probs + 1e-9) & (probs <= highs + 1e-9) & (highs <= 1.0))
    )
    brier_score = float(np.mean((probs - true_below) ** 2))
    empirical_rate = float(np.mean(true_below))
    mean_pred_prob = float(np.mean(probs))

    group_results.append({
        "seed": seed,
        "threshold": THRESHOLD,
        "n_cal": len(X_cal_500),
        "n_explained": len(X_sample),
        "runtime_sec": round(runtime, 3),
        "runtime_per_instance_sec": round(runtime / len(X_sample), 4),
        "mean_abs_weight": round(float(np.mean(avg_weights)), 4),
        "std_abs_weight": round(float(np.std(avg_weights)), 4),
        "mean_P_y_le_t": round(mean_pred_prob, 4),
        "empirical_y_le_t": round(empirical_rate, 4),
        "brier_score": round(brier_score, 4),
        "va_bounds_valid": bounds_valid,
    })
    print(
        f"Seed {seed} | {runtime:.2f}s ({runtime/len(X_sample):.4f}s/inst) | "
        f"mean P(y<=0.5)={mean_pred_prob:.3f} vs empirical={empirical_rate:.3f} | "
        f"Brier={brier_score:.4f} | VA bounds OK={bounds_valid}"
    )

df_group = pd.DataFrame(group_results)
df_group.to_csv("team_project/pfcer_results.csv", index=False)
print("\nSaved team_project/pfcer_results.csv")


# =====================================================================
# PART B: Paper Table 2 exact protocol (Stability, Robustness, Runtime)
# Increase N_RUNS to 20 or 100 when doing the final report run.
# =====================================================================
N_RUNS = 100  # Paper uses 100; start with 10 to test speed on laptop CPU
N_CAL = 500
N_TEST = 10

print(f"\n=== Part B: Paper Table 2 Protocol (N_RUNS={N_RUNS}, cal={N_CAL}, test={N_TEST}) ===")

# Fixed test set of 10 instances (drawn once with seed=42)
X_pool, X_test_fixed, y_pool, y_test_fixed = train_test_split(
    X, y_norm, test_size=N_TEST, random_state=42
)

# --- 1. STABILITY: fixed model & fixed calibration set, vary random seed ---
X_tr_fixed, X_cal_fixed, y_tr_fixed, y_cal_fixed = train_test_split(
    X_pool, y_pool, test_size=N_CAL, random_state=42
)
fixed_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
fixed_model.fit(X_tr_fixed, y_tr_fixed)

stability_weights = []
runtimes_per_inst = []

for run in range(N_RUNS):
    np.random.seed(run)
    explainer = CalibratedExplainer(fixed_model, X_cal_fixed, y_cal_fixed, mode="regression")

    t0 = time.perf_counter()
    exps = explainer.explain_factual(X_test_fixed, threshold=THRESHOLD)
    elapsed = time.perf_counter() - t0

    runtimes_per_inst.append(elapsed / N_TEST)
    run_w = np.array([e.feature_weights["predict"] for e in exps])
    stability_weights.append(run_w)

stability_var = compute_top_feature_variance(np.array(stability_weights))
avg_runtime_per_inst = float(np.mean(runtimes_per_inst))

# --- 2. ROBUSTNESS: fixed test set & seed=42, new train/cal split + new model ---
robustness_weights = []

for run in range(N_RUNS):
    X_tr_r, X_cal_r, y_tr_r, y_cal_r = train_test_split(
        X_pool, y_pool, test_size=N_CAL, random_state=run
    )
    model_r = RandomForestRegressor(n_estimators=100, random_state=run, n_jobs=-1)
    model_r.fit(X_tr_r, y_tr_r)

    np.random.seed(42)  # Paper Section 4.2: fixed seed=42 for robustness
    explainer_r = CalibratedExplainer(model_r, X_cal_r, y_cal_r, mode="regression")
    exps_r = explainer_r.explain_factual(X_test_fixed, threshold=THRESHOLD)

    run_w = np.array([e.feature_weights["predict"] for e in exps_r])
    robustness_weights.append(run_w)

robustness_var = compute_top_feature_variance(np.array(robustness_weights))

table2_comparison = pd.DataFrame([
    {
        "method": "PFCER (Reproduced)",
        "n_runs": N_RUNS,
        "stability_var": stability_var,
        "robustness_var": robustness_var,
        "runtime_sec_per_instance": round(avg_runtime_per_inst, 4),
    },
    {
        "method": "PFCER (Paper Table 2)",
        "n_runs": 100,
        "stability_var": 2.7e-3,
        "robustness_var": 3.5e-2,
        "runtime_sec_per_instance": 0.066,
    },
])
table2_comparison.to_csv("team_project/pfcer_table2_reproduction.csv", index=False)
print("\nTable 2 Comparison:")
print(table2_comparison.to_string(index=False))
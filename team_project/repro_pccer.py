"""
Probabilistic Counterfactual Calibrated Explanations for Regression (PCCER)
Part 1 Reproduction (Gabby):
  1. Group-compatible run (3 seeds, same structure as FCER / PFCER)
  2. Paper Table 2 + Table 3 protocol: stability, robustness and per-instance
     runtime of PCCER, with and without the 4 normalization difficulty
     estimators (Distance, Standard Deviation, Absolute Error, Variance).

Protocol (paper Section 4.2 + authors' published script):
  - Target y normalized to [0, 1], threshold = 0.5
  - 10 fixed test instances (seed 42), 500 calibration instances
  - Difficulty estimators fitted on the first 500 training instances
  - Stability: same model and calibration set, explainer seed varies per run
  - Robustness: new train/calibration split and new model per run, seed 42

Run from the repository root:
    python team_project/repro_pccer.py
"""

import gc
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
from crepes.extras import DifficultyEstimator
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from calibrated_explanations import CalibratedExplainer

THRESHOLD = 0.5
N_RUNS = 100  # paper uses 100; lower it (e.g. 10) for a quick test
N_CAL = 500
N_TEST = 10

# The paper uses the Kaggle version of California Housing (housing.csv, with
# ocean_proximity). scikit-learn's fetch_california_housing has different
# features, so the authors' file is used when it is available.
PAPER_CSV = "team_project/reproduction/data/housing.csv"

os.makedirs("team_project", exist_ok=True)

# ---------------------------------------------------------------------
# 1. Data: normalize target to [0, 1]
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


def fit_difficulty_estimators(model, x_train, y_train):
    """Same 4 estimators as the authors' script, fitted on 500 training rows."""
    xs, ys = x_train[:N_CAL], y_train[:N_CAL]
    return {
        "None": None,
        "Distance": DifficultyEstimator().fit(X=xs, scaler=True),
        "Standard Deviation": DifficultyEstimator().fit(X=xs, y=ys, scaler=True),
        "Absolute Error": DifficultyEstimator().fit(
            X=xs, residuals=ys - model.oob_prediction_[:N_CAL], scaler=True
        ),
        "Variance": DifficultyEstimator().fit(X=xs, learner=model, scaler=True),
    }


def compute_top_feature_variance(weight_matrix: np.ndarray) -> float:
    """Paper metric: weight_matrix has shape (n_runs, n_test, n_features).
    For each test instance, take the feature most often ranked 1st (by |weight|)
    across runs, compute the variance of its weight across runs, then average."""
    n_runs, n_test, _ = weight_matrix.shape
    variances = []
    for j in range(n_test):
        top = [int(np.argmax(np.abs(weight_matrix[r, j]))) for r in range(n_runs)]
        mode_feature = Counter(top).most_common(1)[0][0]
        variances.append(np.var(weight_matrix[:, j, mode_feature]))
    return float(np.mean(variances))


def pccer_weights(explainer, x):
    """Run PCCER and return (weights array (n_test, n_features), seconds)."""
    t0 = time.perf_counter()
    exps = explainer.explore_alternatives(x, threshold=THRESHOLD)
    elapsed = time.perf_counter() - t0
    weights = np.array([e.feature_weights["predict"] for e in exps])
    # Explanation objects hold reference cycles of several hundred MB that
    # Python does not free on its own fast enough: without this the memory
    # keeps growing until the script is killed.
    del exps
    gc.collect()
    return weights, elapsed


def new_rf(seed):
    # oob_score=True is needed for the Absolute Error estimator (authors' setup)
    return RandomForestRegressor(n_estimators=100, oob_score=True, random_state=seed, n_jobs=-1)


# =====================================================================
# PART A: Group-compatible PCCER run (3 seeds, aligned with FCER/PFCER)
# =====================================================================
print("\n=== Part A: Group-compatible PCCER (3 seeds) ===")
group_results = []
for seed in [0, 1, 2]:
    X_train, X_temp, y_train, y_temp = train_test_split(X, y_norm, test_size=0.4, random_state=seed)
    X_cal, X_test, y_cal, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=seed)
    X_cal_500, y_cal_500 = X_cal[:N_CAL], y_cal[:N_CAL]
    X_sample = X_test[:50]

    model = new_rf(seed).fit(X_train, y_train)
    explainer = CalibratedExplainer(model, X_cal_500, y_cal_500, mode="regression", seed=seed)
    w, runtime = pccer_weights(explainer, X_sample)

    group_results.append({
        "seed": seed,
        "threshold": THRESHOLD,
        "n_cal": len(X_cal_500),
        "n_explained": len(X_sample),
        "runtime_sec": round(runtime, 3),
        "runtime_per_instance_sec": round(runtime / len(X_sample), 4),
        "mean_abs_weight": round(float(np.mean(np.abs(w))), 4),
    })
    print(f"Seed {seed} | {runtime:.2f}s ({runtime / len(X_sample):.4f}s/inst)")

pd.DataFrame(group_results).to_csv("team_project/pccer_results.csv", index=False)
print("Saved team_project/pccer_results.csv")


# =====================================================================
# PART B: Paper Table 2 + Table 3 protocol, for each normalization
# =====================================================================
print(f"\n=== Part B: Table 2/3 protocol (N_RUNS={N_RUNS}, cal={N_CAL}, test={N_TEST}) ===")
X_pool, X_test_fixed, y_pool, _ = train_test_split(X, y_norm, test_size=N_TEST, random_state=42)
norm_names = ["None", "Distance", "Standard Deviation", "Absolute Error", "Variance"]

# --- Stability: fixed model and calibration set, explainer seed varies ---
X_tr, X_cal_f, y_tr, y_cal_f = train_test_split(X_pool, y_pool, test_size=N_CAL, random_state=42)
fixed_model = new_rf(42).fit(X_tr, y_tr)
estimators = fit_difficulty_estimators(fixed_model, X_tr, y_tr)

stab_w = {n: [] for n in norm_names}
stab_t = {n: [] for n in norm_names}
for run in range(N_RUNS):
    np.random.seed(run)
    # The seed must be passed to the explainer: np.random.seed alone does not
    # change it (default seed=42), which would make every run identical.
    explainer = CalibratedExplainer(fixed_model, X_cal_f, y_cal_f, mode="regression", seed=run)
    for n in norm_names:
        explainer.set_difficulty_estimator(estimators[n])
        w, elapsed = pccer_weights(explainer, X_test_fixed)
        stab_w[n].append(w)
        stab_t[n].append(elapsed / N_TEST)
    print(f"stability run {run + 1}/{N_RUNS}", end="\r", flush=True)
print()

# --- Robustness: new split and new model per run, fixed seed 42 (paper text) ---
rob_w = {n: [] for n in norm_names}
for run in range(N_RUNS):
    X_tr_r, X_cal_r, y_tr_r, y_cal_r = train_test_split(X_pool, y_pool, test_size=N_CAL, random_state=run)
    model_r = new_rf(run).fit(X_tr_r, y_tr_r)
    estimators_r = fit_difficulty_estimators(model_r, X_tr_r, y_tr_r)
    np.random.seed(42)
    explainer_r = CalibratedExplainer(model_r, X_cal_r, y_cal_r, mode="regression", seed=42)
    for n in norm_names:
        explainer_r.set_difficulty_estimator(estimators_r[n])
        w, _ = pccer_weights(explainer_r, X_test_fixed)
        rob_w[n].append(w)
    print(f"robustness run {run + 1}/{N_RUNS}", end="\r", flush=True)
print()

# --- Comparison with the paper ---
PAPER_RUNTIME = {  # Table 3, PCCER column (s per instance)
    "None": 0.094, "Distance": 0.178, "Standard Deviation": 0.255,
    "Absolute Error": 0.322, "Variance": 0.396,
}
PAPER_TABLE2 = {"stability_var": 2.6e-3, "robustness_var": 1.2e-2}  # PCCER, no normalization

rows = []
base_runtime = float(np.mean(stab_t["None"]))
for n in norm_names:
    runtime = float(np.mean(stab_t[n]))
    rows.append({
        "method": "PCCER",
        "normalization": n,
        "n_runs": N_RUNS,
        "stability_var": compute_top_feature_variance(np.array(stab_w[n])),
        "robustness_var": compute_top_feature_variance(np.array(rob_w[n])),
        "runtime_sec_per_instance": round(runtime, 4),
        "overhead_vs_none": round(runtime / base_runtime, 2),
        "paper_stability_var": PAPER_TABLE2["stability_var"] if n == "None" else np.nan,
        "paper_robustness_var": PAPER_TABLE2["robustness_var"] if n == "None" else np.nan,
        "paper_runtime_sec_per_instance": PAPER_RUNTIME[n],
        "paper_overhead_vs_none": round(PAPER_RUNTIME[n] / PAPER_RUNTIME["None"], 2),
    })

table = pd.DataFrame(rows)
table.to_csv("team_project/pccer_table3_reproduction.csv", index=False)
print("\nTable 2/3 comparison (PCCER):")
print(table.to_string(index=False))
print("\nSaved team_project/pccer_table3_reproduction.csv")
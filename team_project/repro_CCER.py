"""
Counterfactual Calibrated Explanations for Regression (CCER)
Part 1 Reproduction on California Housing, target normalised to [0, 1].

The current library calls counterfactuals "alternatives": we use
explore_alternatives() WITHOUT a threshold (with a threshold it would be PCCER).

  Part A: group-compatible run (seeds 0, 1, 2; 50 test instances; 500 calibration).
  Part B: paper Table 2 protocol (500 calibration, 10 fixed test instances,
          N runs): stability, robustness and runtime per instance.

Run from the repo root:
  python team_project/repro_CCER.py              # full run, 100 runs
  python team_project/repro_CCER.py --runs 10    # quick timing test
"""

import argparse
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from calibrated_explanations import CalibratedExplainer

parser = argparse.ArgumentParser()
parser.add_argument("--runs", type=int, default=100, help="number of runs in Part B (paper: 100)")
parser.add_argument("--out-dir", default="team_project", help="folder for the two CSV files")
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

# ---------------------------------------------------------------------
# 1. Load California Housing and normalise target y to [0, 1] (Sec 4.2)
# ---------------------------------------------------------------------
data = fetch_california_housing(as_frame=True)
X = data.data.to_numpy()
y_raw = data.target.to_numpy()
y_norm = (y_raw - y_raw.min()) / (y_raw.max() - y_raw.min())


def compute_top_feature_variance(weight_matrix: np.ndarray) -> float:
    """
    Paper Section 4.2 metric (same as the authors' Regression_Analysis.ipynb in v0.4.0):
    weight_matrix has shape (n_runs, n_test, n_features).
    For each test instance, find the mode of the rank-1 feature (by |weight|)
    across runs, compute the variance of that feature's weights across runs,
    and return the mean variance over all test instances.

    For alternatives we use feature_weights["predict"]: one value per feature,
    equal to (prediction - mean prediction of the alternative bins of that feature).
    This is the same quantity the authors stored for explain_counterfactual in v0.4.0,
    so no adaptation is needed even though one feature can have several rules.
    """
    n_runs, n_test, _ = weight_matrix.shape
    variances = []
    for j in range(n_test):
        top_features = [int(np.argmax(np.abs(weight_matrix[r, j]))) for r in range(n_runs)]
        mode_feature = Counter(top_features).most_common(1)[0][0]
        w_series = weight_matrix[:, j, mode_feature]
        variances.append(np.var(w_series))
    return float(np.mean(variances))


def alternative_weights(explanations) -> np.ndarray:
    """(n_test, n_features) matrix of per-feature alternative weights."""
    return np.array([e.feature_weights["predict"] for e in explanations])


# =====================================================================
# PART A: Group-compatible CCER run (3 seeds, aligned with fcer/pfcer results)
# =====================================================================
print("=== Part A: Group-compatible CCER (3 seeds) ===")
group_results = []

for seed in [0, 1, 2]:
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_norm, test_size=0.4, random_state=seed
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed
    )
    X_cal_500, y_cal_500 = X_cal[:500], y_cal[:500]
    X_sample, y_sample = X_test[:50], y_test[:50]

    model = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
    model.fit(X_train, y_train)
    # predict single-threaded (sklearn default, as in the authors' script):
    # with n_jobs=-1 the parallel sum over trees is not bit-for-bit repeatable
    model.set_params(n_jobs=1)

    explainer = CalibratedExplainer(model, X_cal_500, y_cal_500, mode="regression", seed=seed)

    # Measure the explanation call only (per paper Section 4.2)
    t0 = time.perf_counter()
    explanations = explainer.explore_alternatives(X_sample)  # no threshold -> CCER
    runtime = time.perf_counter() - t0

    weights = alternative_weights(explanations)
    avg_weights = np.mean(np.abs(weights), axis=1)
    n_rules = [len(e.get_rules()["rule"]) for e in explanations]

    # calibrated 90% interval (default low_high_percentiles=(5, 95)) coverage check
    lows = np.array([e.prediction["low"] for e in explanations])
    highs = np.array([e.prediction["high"] for e in explanations])
    coverage = float(np.mean((y_sample >= lows) & (y_sample <= highs)))

    group_results.append({
        "seed": seed,
        "n_cal": len(X_cal_500),
        "n_explained": len(X_sample),
        "runtime_sec": round(runtime, 3),
        "runtime_per_instance_sec": round(runtime / len(X_sample), 4),
        "mean_abs_weight": round(float(np.mean(avg_weights)), 4),
        "std_abs_weight": round(float(np.std(avg_weights)), 4),
        "mean_rules_per_instance": round(float(np.mean(n_rules)), 2),
        "min_rules": int(np.min(n_rules)),
        "max_rules": int(np.max(n_rules)),
        "interval_coverage_90": round(coverage, 4),
    })
    print(
        f"Seed {seed} | {runtime:.2f}s ({runtime/len(X_sample):.4f}s/inst) | "
        f"rules/inst {np.mean(n_rules):.2f} (min {np.min(n_rules)}, max {np.max(n_rules)}) | "
        f"90% interval coverage {coverage:.2f}"
    )

df_group = pd.DataFrame(group_results)
group_path = os.path.join(args.out_dir, "ccer_results.csv")
df_group.to_csv(group_path, index=False)
print(f"\nSaved {group_path}")



# =====================================================================
# PART B: Paper Table 2 protocol (Stability, Robustness, Runtime)
# Follows the authors' v0.4.0 script evaluation/regression/Regression_Experiment_stab_rob.py:
#   stability : fixed model + fixed calibration set, explainer seed = run
#   robustness: new train/cal split + new model per run, explainer seed = run
# Two variants are reported:
#   (a) authors' setup: RF predicts single-threaded (n_jobs=1, sklearn default as in
#       the authors' script) and the explainer's own `seed` changes every run.
#       The current library ignores np.random.seed; its randomness comes from the
#       explainer's `seed` argument (called `random_state` in v0.4.0).
#   (b) David-style (as in repro_PFCER.py): RF predicts with n_jobs=-1 and only
#       np.random.seed(run) changes; the explainer seed stays at its default 42.
# Models are always trained with n_jobs=-1 (training is deterministic given random_state).
# =====================================================================
N_RUNS = args.runs
N_CAL = 500
N_TEST = 10

print(f"\n=== Part B: Paper Table 2 Protocol (N_RUNS={N_RUNS}, cal={N_CAL}, test={N_TEST}) ===")
t_start = time.perf_counter()

# Fixed test set of 10 instances (drawn once with seed=42, as the authors)
X_pool, X_test_fixed, y_pool, y_test_fixed = train_test_split(
    X, y_norm, test_size=N_TEST, random_state=42
)


def explain_variant(model, X_cal_v, y_cal_v, variant, run, timings):
    """Run explore_alternatives (no threshold) for variant 'a' or 'b'; return weights."""
    if variant == "a":
        model.set_params(n_jobs=1)
        explainer = CalibratedExplainer(model, X_cal_v, y_cal_v, mode="regression", seed=run)
    else:
        model.set_params(n_jobs=-1)
        np.random.seed(run)
        explainer = CalibratedExplainer(model, X_cal_v, y_cal_v, mode="regression")
    t0 = time.perf_counter()
    exps = explainer.explore_alternatives(X_test_fixed)
    timings.append((time.perf_counter() - t0) / N_TEST)
    return alternative_weights(exps)


# --- 1. STABILITY: fixed model & fixed calibration set ---
X_tr_fixed, X_cal_fixed, y_tr_fixed, y_cal_fixed = train_test_split(
    X_pool, y_pool, test_size=N_CAL, random_state=42
)
fixed_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
fixed_model.fit(X_tr_fixed, y_tr_fixed)

stab_w = {"a": [], "b": []}
stab_t = {"a": [], "b": []}
for run in range(N_RUNS):
    for v in ["a", "b"]:
        stab_w[v].append(explain_variant(fixed_model, X_cal_fixed, y_cal_fixed, v, run, stab_t[v]))
stab_w = {v: np.array(w) for v, w in stab_w.items()}
stability_var = {v: compute_top_feature_variance(stab_w[v]) for v in stab_w}
for v in ["a", "b"]:
    max_diff = float(np.max(np.abs(stab_w[v] - stab_w[v][0])))
    print(f"  stability variant ({v}): largest weight difference from run 0 = {max_diff:.3e}")
print(f"Stability done ({time.perf_counter() - t_start:.1f}s so far)")

# --- 2. ROBUSTNESS: fixed test set, new train/cal split + new model per run ---
rob_w = {"a": [], "b": []}
rob_t = {"a": [], "b": []}
for run in range(N_RUNS):
    X_tr_r, X_cal_r, y_tr_r, y_cal_r = train_test_split(
        X_pool, y_pool, test_size=N_CAL, random_state=run
    )
    model_r = RandomForestRegressor(n_estimators=100, random_state=run, n_jobs=-1)
    model_r.fit(X_tr_r, y_tr_r)
    for v in ["a", "b"]:
        # variant (b) in repro_PFCER.py used np.random.seed(42) for robustness
        rob_w[v].append(explain_variant(model_r, X_cal_r, y_cal_r, v, run if v == "a" else 42, rob_t[v]))
robustness_var = {v: compute_top_feature_variance(np.array(rob_w[v])) for v in rob_w}
print(f"Robustness done ({time.perf_counter() - t_start:.1f}s total for Part B)")

# runtime per instance = mean over all stability + robustness explanation calls
runtime = {v: float(np.mean(stab_t[v] + rob_t[v])) for v in ["a", "b"]}

# Paper Table 2, CCER row, read from the published PDF
# (Machine Learning (2025) 114:100, doi 10.1007/s10994-024-06642-8, Table 2 on p. 29).
# The paper writes stability "0", meaning a mean variance below 1e-31 (p. 28).
PAPER_CCER = {"stability_var": 0.0, "robustness_var": 2.1e-3, "runtime_sec_per_instance": 0.063}

table2_comparison = pd.DataFrame([
    {
        "method": "CCER (Reproduced, authors' setup: RF n_jobs=1, explainer seed=run)",
        "n_runs": N_RUNS,
        "stability_var": stability_var["a"],
        "robustness_var": robustness_var["a"],
        "runtime_sec_per_instance": round(runtime["a"], 4),
    },
    {
        "method": "CCER (Reproduced, David-style: RF n_jobs=-1, np.random.seed only)",
        "n_runs": N_RUNS,
        "stability_var": stability_var["b"],
        "robustness_var": robustness_var["b"],
        "runtime_sec_per_instance": round(runtime["b"], 4),
    },
    {
        "method": "CCER (Paper Table 2)",
        "n_runs": 100,
        **PAPER_CCER,
    },
])
table2_path = os.path.join(args.out_dir, "ccer_table2_reproduction.csv")
table2_comparison.to_csv(table2_path, index=False)
print("\nTable 2 Comparison:")
print(table2_comparison.to_string(index=False))
print(f"\nSaved {table2_path}")

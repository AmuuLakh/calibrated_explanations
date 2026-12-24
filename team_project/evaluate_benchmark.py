"""
Unified evaluation of the Part 2 benchmark (Gabby).

Reads the local explanations saved by the team in team_project/outputs/
({prefix}_ce_weights.csv, {prefix}_shap_weights.csv, {prefix}_lime_weights.csv,
{prefix}_summary.csv) and compares CE, SHAP and LIME on each model:

  1. Faithfulness  - deletion and insertion curves: features are removed (or
                     added back) in the order of importance given by each
                     method; a faithful explanation moves the prediction fast.
                     Changes are summed over instances before normalizing, so
                     instances whose prediction is close to the baseline one
                     cannot blow up the average. A random feature order is the
                     reference to beat.
  2. Stability     - the paper's metric: each explainer is re-run with
                     N_SEEDS seeds on the same model and instances, with the
                     same settings as the team's scripts (CE seed, LIME
                     random_state, SHAP background sample and seed); for each
                     instance, variance of the weight of the top-ranked
                     feature, averaged over instances.
  3. Rank agreement - per instance, Spearman correlation between the |weights|
                     of two methods, and how often they pick the same top feature.
  4. Runtime       - seconds per instance (team's run + this script's re-runs).

Outputs (team_project/outputs/):
  benchmark_metrics.csv, benchmark_rank_agreement.csv,
  benchmark_curves.csv, benchmark_curves_<prefix>.png, benchmark_summary.png

Run from the repository root:
    python team_project/evaluate_benchmark.py
"""

import gc
import os
import time
import warnings
from collections import Counter

import joblib
import matplotlib

matplotlib.use("Agg")  # save plots to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from calibrated_explanations import CalibratedExplainer

DATA = "team_project/data"
OUT = "team_project/outputs"
METHODS = ["CE", "SHAP", "LIME"]
N_SEEDS = 5           # re-runs per explainer for the stability metric
N_RANDOM_ORDERS = 20  # random feature orders used as the faithfulness reference
EPS = 1e-9

# CE passes arrays without column names to the model: harmless, but noisy.
# crepes (loaded by CE) sets UserWarnings to "always" when it is first
# imported, so it is imported here first and the filter is added after it.
import crepes  # noqa: E402,F401
import crepes.extras  # noqa: E402,F401

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", message="`sklearn.utils.parallel.delayed` should be used")

# ---------------------------------------------------------------------
# Models of the benchmark.
# A model is loaded from team_project/outputs/<prefix>_model.joblib when that
# file exists (best option: exactly the teammate's model). Otherwise it is
# rebuilt with "build" and the shared training split (deterministic seeds).
# Model 2: fill in "build" (or save model2_model.joblib) once Assim's
# model2 outputs are pushed. A model whose weight files are missing is skipped.
# ---------------------------------------------------------------------
MODELS = [
    {
        "prefix": "model1",
        "name": "RandomForest",
        "build": lambda: RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "tree": True,  # SHAP TreeExplainer, as in model1_tree_xai.py
        "float_X": False,  # model1_tree_xai.py uses the CSV dtypes as they are
    },
    {
        "prefix": "model2",
        "name": "NeuralNetwork",
        "build": None,  # loaded from outputs/model2_model.joblib (saved by model2_mlp_xai.py)
        "tree": False,  # SHAP PermutationExplainer, as in model2_mlp_xai.py
        "float_X": True,  # model2_mlp_xai.py converts X to float
    },
]

# ---------------------------------------------------------------------
# Shared data splits (same for everyone, from prep_dataset.py)
# ---------------------------------------------------------------------
X_train_raw = pd.read_csv(f"{DATA}/X_train.csv")
y_train = pd.read_csv(f"{DATA}/y_train.csv").squeeze()
X_cal_raw = pd.read_csv(f"{DATA}/X_cal.csv")
y_cal = pd.read_csv(f"{DATA}/y_cal.csv").squeeze()
X_test = pd.read_csv(f"{DATA}/X_test.csv")
X_train, X_cal = X_train_raw, X_cal_raw  # switched to float per model below
feature_names = list(X_train.columns)
n_features = len(feature_names)

# Baseline used to "remove" a feature: the training median. With one-hot
# columns the median stays a valid value (0 or 1), unlike the mean.
baseline = X_train_raw.median().to_numpy(dtype=float)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def get_model(cfg):
    path = f"{OUT}/{cfg['prefix']}_model.joblib"
    if os.path.exists(path):
        print(f"  model loaded from {path}")
        return joblib.load(path)
    if cfg["build"] is None:
        return None
    print("  model rebuilt from the shared training split")
    return cfg["build"]().fit(X_train, y_train)


def load_weights(prefix):
    weights = {}
    for m in METHODS:
        path = f"{OUT}/{prefix}_{m.lower()}_weights.csv"
        if not os.path.exists(path):
            return None
        weights[m] = pd.read_csv(path)[feature_names].to_numpy(dtype=float)
    return weights


def predict(model, rows):
    return model.predict(pd.DataFrame(rows, columns=feature_names))


def changes_for_order(model, x, order):
    """For one instance and one feature order, returns three things:
    del_change[k] = |f(x) - f(x with its k most important features replaced
                    by the baseline)|,
    ins_gap[k]    = |f(x) - f(baseline with the k most important features of
                    x put back)|,
    full          = |f(x) - f(baseline)|."""
    deleted, inserted = [x.copy()], [baseline.copy()]
    for k in range(1, n_features + 1):
        d = x.copy()
        d[order[:k]] = baseline[order[:k]]
        deleted.append(d)
        ins = baseline.copy()
        ins[order[:k]] = x[order[:k]]
        inserted.append(ins)
    preds = predict(model, np.vstack(deleted + inserted))
    p_del, p_ins = preds[: n_features + 1], preds[n_features + 1:]
    fx, fb = p_del[0], p_ins[0]
    return np.abs(fx - p_del), np.abs(fx - p_ins), abs(fx - fb)


def faithfulness(model, X_sample, weights):
    """Deletion / insertion curves over all instances (importance = |weight|).
    Deletion[k]  = sum of del_change[k] / sum of full   (higher = better)
    Insertion[k] = 1 - sum of ins_gap[k] / sum of full  (higher = better)
    Summing before dividing keeps instances with a tiny |f(x) - f(baseline)|
    from dominating (dividing instance by instance made the curves explode
    for the neural network)."""
    del_sum = np.zeros(n_features + 1)
    ins_sum = np.zeros(n_features + 1)
    full_sum = 0.0
    for x, w in zip(X_sample, weights):
        order = np.argsort(-np.abs(w))
        d, i, full = changes_for_order(model, x, order)
        del_sum += d
        ins_sum += i
        full_sum += full
    full_sum = max(full_sum, EPS)
    return del_sum / full_sum, 1 - ins_sum / full_sum


def random_faithfulness(model, X_sample, rng):
    dels, inss = [], []
    for _ in range(N_RANDOM_ORDERS):
        d, i = faithfulness(model, X_sample, rng.random((len(X_sample), n_features)))
        dels.append(d)
        inss.append(i)
    return np.mean(dels, axis=0), np.mean(inss, axis=0)


def auc(curve):
    """Area under a curve sampled at k = 0..n_features, scaled to [0, 1] on k."""
    return float(np.trapezoid(curve, dx=1.0 / n_features))


def top_feature_variance(runs):
    """Paper metric. runs: array (n_runs, n_instances, n_features)."""
    variances = []
    for j in range(runs.shape[1]):
        top = [int(np.argmax(np.abs(runs[r, j]))) for r in range(runs.shape[0])]
        f = Counter(top).most_common(1)[0][0]
        variances.append(np.var(runs[:, j, f]))
    return float(np.mean(variances))


def explain(method, model, cfg, X_sample, seed):
    """Re-run one explainer with a given seed (same setups as the team's
    scripts). Returns (weights (n, n_features), seconds)."""
    t0 = time.perf_counter()
    if method == "CE":
        ce = CalibratedExplainer(model, X_cal, y_cal, mode="regression", seed=seed)
        exps = ce.explain_factual(pd.DataFrame(X_sample, columns=feature_names))
        w = np.array([e.feature_weights["predict"] for e in exps])
        del exps, ce
        gc.collect()
    elif method == "SHAP":
        if cfg["tree"]:
            w = shap.TreeExplainer(model).shap_values(pd.DataFrame(X_sample, columns=feature_names))
        else:
            # same setup as model2_mlp_xai.py (100 background rows, seeded)
            background = shap.utils.sample(X_train, 100, random_state=seed)
            explainer = shap.PermutationExplainer(model.predict, background, seed=seed)
            w = explainer(pd.DataFrame(X_sample, columns=feature_names)).values
        w = np.asarray(w)
    else:  # LIME
        lime = LimeTabularExplainer(
            X_train.values, feature_names=feature_names, mode="regression", random_state=seed
        )
        rows = []
        for x in X_sample:
            exp = lime.explain_instance(x, lambda a: predict(model, a), num_features=n_features)
            wm = dict(exp.local_exp[1]) if 1 in exp.local_exp else dict(exp.local_exp[0])
            rows.append([wm.get(j, 0.0) for j in range(n_features)])
        w = np.array(rows)
    return w, time.perf_counter() - t0


# ---------------------------------------------------------------------
# Main loop over models
# ---------------------------------------------------------------------
metric_rows, agreement_rows, curve_rows = [], [], []
rng = np.random.default_rng(0)

for cfg in MODELS:
    prefix = cfg["prefix"]
    print(f"\n=== {prefix} ({cfg['name']}) ===")
    weights = load_weights(prefix)
    if weights is None:
        print(f"  skipped: {prefix}_*_weights.csv not found yet")
        continue
    # same dtypes as the teammate's script (the explainers read X_train / X_cal)
    X_train = X_train_raw.astype(float) if cfg["float_X"] else X_train_raw
    X_cal = X_cal_raw.astype(float) if cfg["float_X"] else X_cal_raw

    model = get_model(cfg)
    if model is None:
        print("  skipped: no saved model and no build function in MODELS")
        continue

    n = len(weights["CE"])
    X_sample = X_test.iloc[:n].to_numpy(dtype=float)  # same rows as the team's scripts
    summary_path = f"{OUT}/{prefix}_summary.csv"
    team_runtime = (
        pd.read_csv(summary_path).set_index("method")["runtime_sec"] if os.path.exists(summary_path) else None
    )

    # 1. Faithfulness (team's saved explanations) + random reference
    rand_del, rand_ins = random_faithfulness(model, X_sample, rng)
    for k in range(n_features + 1):
        curve_rows.append({"model": cfg["name"], "method": "Random", "k": k,
                           "deletion": rand_del[k], "insertion": rand_ins[k]})
    curves = {"Random": (rand_del, rand_ins)}
    for m in METHODS:
        d, i = faithfulness(model, X_sample, weights[m])
        curves[m] = (d, i)
        for k in range(n_features + 1):
            curve_rows.append({"model": cfg["name"], "method": m, "k": k,
                               "deletion": d[k], "insertion": i[k]})

    # 2. Stability + 4. runtime of the re-runs
    for m in METHODS:
        runs, secs = [], []
        for seed in range(N_SEEDS):
            w, s = explain(m, model, cfg, X_sample, seed)
            runs.append(w)
            secs.append(s / n)
        runs = np.array(runs)
        # Sanity check: with seed 42 (the team's seed) the re-run must give
        # back the team's saved explanations
        w42, _ = explain(m, model, cfg, X_sample, 42)
        gap = np.max(np.abs(w42 - weights[m])) / (np.max(np.abs(weights[m])) + EPS)
        print(f"  check {m}: seed-42 re-run vs saved weights, max relative gap {gap:.1e}")
        stab = top_feature_variance(runs)
        top_abs = np.mean([np.max(np.abs(r)) for r in runs.reshape(-1, n_features)])
        metric_rows.append({
            "model": cfg["name"],
            "method": m,
            "n_instances": n,
            "deletion_auc": round(auc(curves[m][0]), 4),
            "insertion_auc": round(auc(curves[m][1]), 4),
            "random_deletion_auc": round(auc(rand_del), 4),
            "random_insertion_auc": round(auc(rand_ins), 4),
            "stability_var": stab,
            "stability_rel_std": round(float(np.sqrt(stab) / (top_abs + EPS)), 4),
            "runtime_sec_per_instance_team": (
                round(float(team_runtime[m]) / n, 4) if team_runtime is not None and m in team_runtime else np.nan
            ),
            "runtime_sec_per_instance_rerun": round(float(np.mean(secs)), 4),
        })
        print(f"  {m}: deletion AUC {auc(curves[m][0]):.3f} | insertion AUC {auc(curves[m][1]):.3f} | "
              f"stability var {stab:.3e} | {np.mean(secs):.4f}s/inst")
    print(f"  Random order: deletion AUC {auc(rand_del):.3f} | insertion AUC {auc(rand_ins):.3f}")

    # 3. Rank agreement between methods (team's saved explanations)
    for a_i, a in enumerate(METHODS):
        for b in METHODS[a_i + 1:]:
            rhos = [spearmanr(np.abs(wa), np.abs(wb)).statistic for wa, wb in zip(weights[a], weights[b])]
            same_top = np.mean([np.argmax(np.abs(wa)) == np.argmax(np.abs(wb))
                                for wa, wb in zip(weights[a], weights[b])])
            agreement_rows.append({
                "model": cfg["name"], "method_a": a, "method_b": b,
                "mean_spearman": round(float(np.nanmean(rhos)), 4),
                "same_top_feature_rate": round(float(same_top), 4),
            })

    # Plot: deletion and insertion curves for this model
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    k = np.arange(n_features + 1)
    for m, (d, i) in curves.items():
        style = {"linestyle": "--", "color": "grey"} if m == "Random" else {"marker": "o", "markersize": 3}
        axes[0].plot(k, d, label=m, **style)
        axes[1].plot(k, i, label=m, **style)
    axes[0].set(title=f"Deletion ({cfg['name']}) - higher is better",
                xlabel="features removed (most important first)", ylabel="share of prediction change")
    axes[1].set(title=f"Insertion ({cfg['name']}) - higher is better",
                xlabel="features added back (most important first)", ylabel="closeness to f(x)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/benchmark_curves_{prefix}.png", dpi=150)
    plt.close(fig)

# ---------------------------------------------------------------------
# Save tables and the summary plot
# ---------------------------------------------------------------------
metrics = pd.DataFrame(metric_rows)
agreement = pd.DataFrame(agreement_rows)
metrics.to_csv(f"{OUT}/benchmark_metrics.csv", index=False)
agreement.to_csv(f"{OUT}/benchmark_rank_agreement.csv", index=False)
pd.DataFrame(curve_rows).to_csv(f"{OUT}/benchmark_curves.csv", index=False)

if not metrics.empty:
    panels = [("deletion_auc", "Deletion AUC (higher = more faithful)"),
              ("insertion_auc", "Insertion AUC (higher = more faithful)"),
              ("stability_rel_std", "Relative std of top weight (lower = more stable)"),
              ("runtime_sec_per_instance_rerun", "Seconds per instance (lower = faster)")]
    model_names = list(metrics["model"].unique())
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    width = 0.8 / len(METHODS)
    for ax, (col, title) in zip(axes, panels):
        for j, m in enumerate(METHODS):
            vals = [metrics[(metrics.model == mn) & (metrics.method == m)][col].mean() for mn in model_names]
            ax.bar(np.arange(len(model_names)) + j * width, vals, width, label=m)
        ax.set_xticks(np.arange(len(model_names)) + width * (len(METHODS) - 1) / 2, model_names)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/benchmark_summary.png", dpi=150)
    plt.close(fig)

print("\nBenchmark metrics:")
print(metrics.to_string(index=False))
print("\nRank agreement:")
print(agreement.to_string(index=False))
print(f"\nSaved benchmark_metrics.csv, benchmark_rank_agreement.csv, benchmark_curves.csv and plots in {OUT}/")
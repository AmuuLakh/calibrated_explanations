"""
Part 2 Benchmark — Global Baselines (PDP + ICE & Permutation Importance)
and Fair Global Aggregation of Local Explanations (CE, SHAP, LIME).

Works immediately on Model 1 (Random Forest) using Amisha's saved local weights,
and is ready to run on Model 2 (MLP Regressor) once Assim pushes his script/outputs.
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kendalltau
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import (
    permutation_importance,
    partial_dependence,
    PartialDependenceDisplay,
)
from sklearn.metrics import mean_squared_error, r2_score

# Output directories
OUTPUT_DIR = "team_project/outputs"
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# 1. Load shared dataset splits (exact same splits as Amisha & Assim)
# ---------------------------------------------------------------------
X_train = pd.read_csv("team_project/data/X_train.csv").astype(float)
y_train = pd.read_csv("team_project/data/y_train.csv").squeeze()
X_test = pd.read_csv("team_project/data/X_test.csv").astype(float)
y_test = pd.read_csv("team_project/data/y_test.csv").squeeze()

feature_names = list(X_train.columns)


def run_global_baselines(
    model,
    model_tag: str,
    model_label: str,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    top_k_pdp: int = 4,
):
    """
    Runs Permutation Importance + PDP/ICE for a fitted regressor,
    aggregates saved local weights (CE, SHAP, LIME) into global rankings,
    computes rank agreement (Spearman & Kendall), and saves CSVs + plots.
    """
    print(f"\n================ {model_label} ({model_tag}) ================")

    # Verify predictive performance matches teammate's run
    preds = model.predict(X_eval)
    rmse = float(np.sqrt(mean_squared_error(y_eval, preds)))
    r2 = float(r2_score(y_eval, preds))
    print(f"Check performance -> RMSE: {rmse:.2f} | R2: {r2:.4f}")

    # -----------------------------------------------------------------
    # 2. Permutation Importance on full test set
    # -----------------------------------------------------------------
    t0 = time.perf_counter()
    perm = permutation_importance(
        model,
        X_eval,
        y_eval,
        scoring="neg_root_mean_squared_error",
        n_repeats=30,
        random_state=42,
        n_jobs=-1,
    )
    perm_time = time.perf_counter() - t0
    print(f"Permutation Importance done in {perm_time:.2f}s")

    perm_df = pd.DataFrame({
        "feature": feature_names,
        "perm_importance_mean": perm.importances_mean,
        "perm_importance_std": perm.importances_std,
    }).sort_values("perm_importance_mean", ascending=False)
    perm_df.to_csv(os.path.join(OUTPUT_DIR, f"{model_tag}_perm_importance.csv"), index=False)

    # -----------------------------------------------------------------
    # 3. PDP + ICE curves on top-k features (by Permutation Importance)
    # -----------------------------------------------------------------
    top_features = perm_df["feature"].head(min(top_k_pdp, len(feature_names))).tolist()

    t0 = time.perf_counter()
    # Compute numerical PDP range (max - min of average response) for every feature
    pdp_ranges = {}
    for feat in feature_names:
        pd_res = partial_dependence(
            model, X_eval, features=[feat], kind="average", grid_resolution=50
        )
        avg_curve = pd_res["average"][0]
        pdp_ranges[feat] = float(np.max(avg_curve) - np.min(avg_curve))

    # Generate clean PDP + ICE plot for the top-k features
    n_cols = 2
    n_rows = int(np.ceil(len(top_features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, 4.2 * n_rows), squeeze=False)
    flat_axes = axes.ravel()

    PartialDependenceDisplay.from_estimator(
        model,
        X_eval,
        features=top_features,
        kind="both",               # plots both ICE (thin) and PDP (thick)
        subsample=50,              # 50 ICE curves so the plot stays readable
        random_state=42,
        n_jobs=-1,
        ax=flat_axes[: len(top_features)],
        ice_lines_kw={"color": "steelblue", "alpha": 0.25, "linewidth": 0.8},
        pd_line_kw={"color": "crimson", "linewidth": 2.4},
    )
    # Hide unused subplots if top_k is odd
    for ax in flat_axes[len(top_features) :]:
        ax.axis("off")

    fig.suptitle(f"{model_label} — PDP & ICE Curves (Top {len(top_features)} Features)", fontsize=13)
    plt.tight_layout()
    pdp_plot_path = os.path.join(PLOT_DIR, f"{model_tag}_pdp_ice.png")
    plt.savefig(pdp_plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    pdp_time = time.perf_counter() - t0
    print(f"PDP + ICE done in {pdp_time:.2f}s -> saved {pdp_plot_path}")

    # -----------------------------------------------------------------
    # 4. Aggregate local explanations (CE, SHAP, LIME) for fair comparison
    #    Global importance = mean(|w_i|) across the explained test slice
    # -----------------------------------------------------------------
    comp = pd.DataFrame({"feature": feature_names})
    comp["perm_mean"] = perm.importances_mean
    comp["perm_std"] = perm.importances_std
    comp["pdp_range"] = [pdp_ranges[f] for f in feature_names]

    available_methods = ["perm_mean", "pdp_range"]
    method_labels = {"perm_mean": "Permutation", "pdp_range": "PDP_Range"}

    for short_name, pretty_name in [("ce", "CE"), ("shap", "SHAP"), ("lime", "LIME")]:
        weight_path = os.path.join(OUTPUT_DIR, f"{model_tag}_{short_name}_weights.csv")
        if os.path.exists(weight_path):
            w_df = pd.read_csv(weight_path)[feature_names]
            col_mean = f"{short_name}_mean_abs"
            comp[col_mean] = w_df.abs().mean(axis=0).values
            comp[f"{short_name}_std_abs"] = w_df.abs().std(axis=0).values
            available_methods.append(col_mean)
            method_labels[col_mean] = pretty_name
        else:
            print(f"[Info] {weight_path} not found yet — skipping {pretty_name} aggregation.")

    # Normalize each method to sum to 100% (relative importance share) + compute ranks
    for col in available_methods:
        total = comp[col].clip(lower=0).sum()
        comp[f"{col}_pct"] = (comp[col].clip(lower=0) / total * 100.0) if total > 0 else 0.0
        comp[f"{col}_rank"] = comp[col].rank(ascending=False, method="min").astype(int)

    comp = comp.sort_values("perm_mean", ascending=False).reset_index(drop=True)
    comp_path = os.path.join(OUTPUT_DIR, f"{model_tag}_global_comparison.csv")
    comp.to_csv(comp_path, index=False)
    print(f"Saved global comparison table -> {comp_path}")

    # -----------------------------------------------------------------
    # 5. Pairwise Rank Agreement (Spearman rho & Kendall tau)
    # -----------------------------------------------------------------
    corr_rows = []
    for i, m1 in enumerate(available_methods):
        for m2 in available_methods[i + 1 :]:
            rho, p_rho = spearmanr(comp[m1], comp[m2])
            tau, p_tau = kendalltau(comp[m1], comp[m2])
            corr_rows.append({
                "model": model_label,
                "method_1": method_labels[m1],
                "method_2": method_labels[m2],
                "spearman_rho": round(float(rho), 4),
                "spearman_p": round(float(p_rho), 4),
                "kendall_tau": round(float(tau), 4),
                "kendall_p": round(float(p_tau), 4),
            })

    corr_df = pd.DataFrame(corr_rows)
    corr_path = os.path.join(OUTPUT_DIR, f"{model_tag}_global_rank_correlations.csv")
    corr_df.to_csv(corr_path, index=False)
    print("\nRank Agreement (Global Baselines vs Aggregated Local Methods):")
    print(corr_df.to_string(index=False))

    # -----------------------------------------------------------------
    # 6. Normalized Global Importance Bar Chart (ready for slides/report)
    # -----------------------------------------------------------------
    plot_cols = [c for c in ["perm_mean", "ce_mean_abs", "shap_mean_abs", "lime_mean_abs"] if c in available_methods]
    plot_df = comp.head(10).set_index("feature")[[f"{c}_pct" for c in plot_cols]]
    plot_df.columns = [method_labels[c] for c in plot_cols]

    ax = plot_df.iloc[::-1].plot(kind="barh", figsize=(9.5, 5.2), width=0.78)
    ax.set_xlabel("Relative Global Feature Importance (%)")
    ax.set_ylabel("")
    ax.set_title(f"{model_label} — Global Importance: Permutation vs Aggregated CE / SHAP / LIME")
    ax.legend(title="Method", loc="lower right")
    plt.tight_layout()
    bar_plot_path = os.path.join(PLOT_DIR, f"{model_tag}_global_importance_comparison.png")
    plt.savefig(bar_plot_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved comparison chart -> {bar_plot_path}")

    # -----------------------------------------------------------------
    # 7. Runtime summary (same schema as Amisha's model1_summary.csv)
    # -----------------------------------------------------------------
    summary = pd.DataFrame([
        {"model": model_label, "method": "PermutationImportance", "rmse": round(rmse, 2), "r2": round(r2, 4), "runtime_sec": round(perm_time, 2)},
        {"model": model_label, "method": "PDP_ICE", "rmse": round(rmse, 2), "r2": round(r2, 4), "runtime_sec": round(pdp_time, 2)},
    ])
    summary.to_csv(os.path.join(OUTPUT_DIR, f"{model_tag}_global_summary.csv"), index=False)
    print(f"Saved runtime summary -> {os.path.join(OUTPUT_DIR, f'{model_tag}_global_summary.csv')}")
    return comp, corr_df


# =====================================================================
# Run on Model 1 (Random Forest — exact same hyperparameters as Amisha)
# =====================================================================
model1 = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
model1.fit(X_train, y_train)

run_global_baselines(
    model=model1,
    model_tag="model1",
    model_label="RandomForest",
    X_eval=X_test,
    y_eval=y_test,
    top_k_pdp=4,
)

# =====================================================================
# Model 2 (MLP Regressor) - exact same setup as model2_mlp_xai.py
# =====================================================================
import joblib
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model2_path = os.path.join(OUTPUT_DIR, "model2_model.joblib")
if os.path.exists(model2_path):
    model2 = joblib.load(model2_path)
    print(f"\nLoaded Model 2 from {model2_path}")
else:
    model2 = TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(128, 64),
                max_iter=500,
                early_stopping=True,
                random_state=42,
            ),
        ),
        transformer=StandardScaler(),
    )
    model2.fit(X_train, y_train)

run_global_baselines(
    model=model2,
    model_tag="model2",
    model_label="MLPRegressor",
    X_eval=X_test,
    y_eval=y_test,
    top_k_pdp=4,
)
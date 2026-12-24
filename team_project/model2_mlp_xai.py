# Part 2 - Model 2 (Neural Network / MLPRegressor) + CE, SHAP and LIME.
# Same shared train/cal/test splits and same 50 test rows as Model 1.
# Run from the repo root: python team_project/model2_mlp_xai.py

import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from calibrated_explanations import CalibratedExplainer
import shap
from lime.lime_tabular import LimeTabularExplainer

# make sure output folder exists
os.makedirs("team_project/outputs", exist_ok=True)

# load the shared splits (X converted to float for the neural network)
X_train = pd.read_csv("team_project/data/X_train.csv").astype(float)
y_train = pd.read_csv("team_project/data/y_train.csv").squeeze()
X_cal = pd.read_csv("team_project/data/X_cal.csv").astype(float)
y_cal = pd.read_csv("team_project/data/y_cal.csv").squeeze()
X_test = pd.read_csv("team_project/data/X_test.csv").astype(float)
y_test = pd.read_csv("team_project/data/y_test.csv").squeeze()

feature_names = list(X_train.columns)
X_sample = X_test.iloc[:50]  # same slice as Model 1, for all 3 explainers


# 1. candidate models
def make_david_mlp():
    # David's draft (bottom of benchmark_global_baselines.py)
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42),
    )


def make_scaled_target_mlp():
    # same network + scaled target + early stopping
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=500,
                         early_stopping=True, random_state=42),
        ),
        transformer=StandardScaler(),
    )


candidates = {
    "david_mlp": make_david_mlp,
    "scaled_target_mlp": make_scaled_target_mlp,
}

# 2. choose with 5-fold CV on the TRAINING set only (never cal or test)
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
cv_rmse = {}
for name, make_model in candidates.items():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        scores = cross_val_score(make_model(), X_train, y_train, cv=kfold,
                                 scoring="neg_root_mean_squared_error")
    n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    cv_rmse[name] = -scores.mean()
    print(f"CV {name}: RMSE {-scores.mean():.2f} (+/- {scores.std():.2f}) | "
          f"ConvergenceWarnings in 5 folds: {n_conv}")

best_name = min(cv_rmse, key=cv_rmse.get)
print(f"Chosen model (lowest CV RMSE): {best_name}")

# 3. train the chosen Model 2 on the full training set
model = candidates[best_name]()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", ConvergenceWarning)
    model.fit(X_train, y_train)
for w in caught:
    if issubclass(w.category, ConvergenceWarning):
        print(f"[ConvergenceWarning on final fit] {w.message}")

preds = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)
print(f"Model 2 (MLPRegressor) -> RMSE: {rmse:.2f} | R2: {r2:.4f}")
print("Model 1 (Random Forest) for comparison -> RMSE: 4836.78 | R2: 0.8492")

# 4. Calibrated Explanations (factual) - timed the same way as Model 1
t0 = time.time()
ce_explainer = CalibratedExplainer(model, X_cal, y_cal, mode="regression")
ce_exps = ce_explainer.explain_factual(X_sample)
ce_time = time.time() - t0

ce_weights = np.array([exp.feature_weights["predict"] for exp in ce_exps])
pd.DataFrame(ce_weights, columns=feature_names).to_csv(
    "team_project/outputs/model2_ce_weights.csv", index=False
)
print(f"CE done in {ce_time:.2f}s")

# 5. SHAP - model-agnostic PermutationExplainer (TreeExplainer does not
#    work on neural networks). Fixed background of 100 train rows, fixed seed.
#    Runtime is NOT directly comparable with Model 1's TreeSHAP.
t0 = time.time()
background = shap.utils.sample(X_train, 100, random_state=42)
shap_explainer = shap.PermutationExplainer(model.predict, background, seed=42)
shap_values = shap_explainer(X_sample).values
shap_time = time.time() - t0

pd.DataFrame(shap_values, columns=feature_names).to_csv(
    "team_project/outputs/model2_shap_weights.csv", index=False
)
print(f"SHAP done in {shap_time:.2f}s")

# 6. LIME (Tabular) - same settings as Model 1
t0 = time.time()
lime_explainer = LimeTabularExplainer(
    X_train.values,
    feature_names=feature_names,
    mode="regression",
    random_state=42,
)


def predict_np(rows):
    # LIME passes numpy arrays; wrap them so the model sees feature names
    return model.predict(pd.DataFrame(rows, columns=feature_names))


lime_rows = []
for i in range(len(X_sample)):
    exp = lime_explainer.explain_instance(
        X_sample.iloc[i].values,
        predict_np,
        num_features=len(feature_names),
    )
    # map lime weights back into original feature order
    weight_map = dict(exp.local_exp[1]) if 1 in exp.local_exp else dict(exp.local_exp[0])
    lime_rows.append([weight_map.get(j, 0.0) for j in range(len(feature_names))])
lime_time = time.time() - t0

pd.DataFrame(lime_rows, columns=feature_names).to_csv(
    "team_project/outputs/model2_lime_weights.csv", index=False
)
print(f"LIME done in {lime_time:.2f}s")

# save summary metrics + runtimes (same columns as model1_summary.csv)
summary = pd.DataFrame([
    {"model": "MLPRegressor", "method": "CE", "rmse": round(rmse, 2), "r2": round(r2, 4), "runtime_sec": round(ce_time, 2)},
    {"model": "MLPRegressor", "method": "SHAP", "rmse": round(rmse, 2), "r2": round(r2, 4), "runtime_sec": round(shap_time, 2)},
    {"model": "MLPRegressor", "method": "LIME", "rmse": round(rmse, 2), "r2": round(r2, 4), "runtime_sec": round(lime_time, 2)},
])
summary.to_csv("team_project/outputs/model2_summary.csv", index=False)

# 7. checks: 50 rows, same columns as Model 1, no missing values
for method in ["ce", "shap", "lime"]:
    m1 = pd.read_csv(f"team_project/outputs/model1_{method}_weights.csv")
    m2 = pd.read_csv(f"team_project/outputs/model2_{method}_weights.csv")
    assert len(m2) == 50, f"{method}: expected 50 rows, got {len(m2)}"
    assert list(m2.columns) == list(m1.columns), f"{method}: columns differ from Model 1"
    assert not m2.isna().any().any(), f"{method}: missing values found"
m1_sum = pd.read_csv("team_project/outputs/model1_summary.csv")
assert list(summary.columns) == list(m1_sum.columns), "summary columns differ from Model 1"
print("Checks passed: 50 rows, same columns as Model 1, no missing values.")

# save the exact fitted model so the evaluation script can load it
joblib.dump(model, "team_project/outputs/model2_model.joblib")

print("\nSaved all Model 2 outputs to team_project/outputs/")
print(summary)

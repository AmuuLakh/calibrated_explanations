import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from calibrated_explanations import CalibratedExplainer
import shap
from lime.lime_tabular import LimeTabularExplainer

# make sure output folder exists
os.makedirs("team_project/outputs", exist_ok=True)

# load the shared splits
X_train = pd.read_csv("team_project/data/X_train.csv")
y_train = pd.read_csv("team_project/data/y_train.csv").squeeze()
X_cal = pd.read_csv("team_project/data/X_cal.csv")
y_cal = pd.read_csv("team_project/data/y_cal.csv").squeeze()
X_test = pd.read_csv("team_project/data/X_test.csv")
y_test = pd.read_csv("team_project/data/y_test.csv").squeeze()

feature_names = list(X_train.columns)
X_sample = X_test.iloc[:50]  # same slice for all 3 explainers

# 1. train model 1 (Random Forest)
model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

preds = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)
print(f"Model 1 (Random Forest) -> RMSE: {rmse:.2f} | R2: {r2:.4f}")

# 2. Calibrated Explanations (factual)
t0 = time.time()
ce_explainer = CalibratedExplainer(model, X_cal, y_cal, mode="regression")
ce_exps = ce_explainer.explain_factual(X_sample)
ce_time = time.time() - t0

ce_weights = np.array([exp.feature_weights["predict"] for exp in ce_exps])
pd.DataFrame(ce_weights, columns=feature_names).to_csv(
    "team_project/outputs/model1_ce_weights.csv", index=False
)
print(f"CE done in {ce_time:.2f}s")

# 3. SHAP (TreeExplainer)
t0 = time.time()
shap_explainer = shap.TreeExplainer(model)
shap_values = shap_explainer.shap_values(X_sample)
shap_time = time.time() - t0

pd.DataFrame(shap_values, columns=feature_names).to_csv(
    "team_project/outputs/model1_shap_weights.csv", index=False
)
print(f"SHAP done in {shap_time:.2f}s")

# 4. LIME (Tabular)
t0 = time.time()
lime_explainer = LimeTabularExplainer(
    X_train.values,
    feature_names=feature_names,
    mode="regression",
    random_state=42,
)
lime_rows = []
for i in range(len(X_sample)):
    exp = lime_explainer.explain_instance(
        X_sample.iloc[i].values,
        model.predict,
        num_features=len(feature_names),
    )
    # map lime weights back into original feature order
    weight_map = dict(exp.local_exp[1]) if 1 in exp.local_exp else dict(exp.local_exp[0])
    lime_rows.append([weight_map.get(j, 0.0) for j in range(len(feature_names))])
lime_time = time.time() - t0

pd.DataFrame(lime_rows, columns=feature_names).to_csv(
    "team_project/outputs/model1_lime_weights.csv", index=False
)
print(f"LIME done in {lime_time:.2f}s")

# save summary metrics + runtimes for Gabby & report
summary = pd.DataFrame([
    {"model": "RandomForest", "method": "CE", "rmse": round(rmse, 2), "r2": round(r2, 4), "runtime_sec": round(ce_time, 2)},
    {"model": "RandomForest", "method": "SHAP", "rmse": round(rmse, 2), "r2": round(r2, 4), "runtime_sec": round(shap_time, 2)},
    {"model": "RandomForest", "method": "LIME", "rmse": round(rmse, 2), "r2": round(r2, 4), "runtime_sec": round(lime_time, 2)},
])
summary.to_csv("team_project/outputs/model1_summary.csv", index=False)
print("\nSaved all Model 1 outputs to team_project/outputs/")
print(summary)
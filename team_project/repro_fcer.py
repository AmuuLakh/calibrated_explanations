# We rerun the authors’ standard Factual Calibrated Explanations for Regression (FCER) on the California Housing dataset.
# With three random seeds (0, 1, 2) and record runtime, stability, and robustness.

import time
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from calibrated_explanations import CalibratedExplainer

# load california housing dataset
data = fetch_california_housing(as_frame=True)
X = data.data
y = data.target

seeds = [0, 1, 2]
results = []

for seed in seeds:
    # split: 60% train, 20% cal, 20% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=seed
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed
    )

    # use a small slice of test set so it runs fast on laptop CPU
    X_sample = X_test.iloc[:50]

    # train model
    model = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
    model.fit(X_train.to_numpy(), y_train)

    # fit explainer and time factual explanations
    t0 = time.time()
    explainer = CalibratedExplainer(model, X_cal.to_numpy(), y_cal, mode="regression")
    explanations = explainer.explain_factual(X_sample)
    runtime = time.time() - t0

    # basic robustness/stability check: avg absolute feature weight
    avg_weights = []
    for exp in explanations:
        weights = exp.feature_weights["predict"]
        avg_weights.append(np.mean(np.abs(weights)))

    results.append({
        "seed": seed,
        "n_explained": len(X_sample),
        "runtime_sec": round(runtime, 2),
        "mean_abs_weight": round(float(np.mean(avg_weights)), 4),
        "std_abs_weight": round(float(np.std(avg_weights)), 4),
    })
    print(f"Seed {seed} done | time: {runtime:.2f}s | mean|w|: {np.mean(avg_weights):.4f}")

# save results
df = pd.DataFrame(results)
df.to_csv("team_project/fcer_results.csv", index=False)
print("\nSaved to team_project/fcer_results.csv")
print(df)
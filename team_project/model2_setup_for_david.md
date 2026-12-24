# Model 2 setup for `benchmark_global_baselines.py`

Hi David, this is the exact Model 2 used in `team_project/model2_mlp_xai.py`.
Replace the commented "Model 2 (MLP Regressor)" block at the bottom of your
script with the code below. I did not edit your script.

```python
# =====================================================================
# Model 2 (MLP Regressor) - exact same setup as model2_mlp_xai.py
# =====================================================================
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model2 = TransformedTargetRegressor(
    regressor=make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=500,
                     early_stopping=True, random_state=42),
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
```

## Why this version and not your draft

Both were compared with 5-fold CV on the **training set only** (`KFold(5, shuffle=True, random_state=42)`):

| Version | CV RMSE | ConvergenceWarnings |
|---|---|---|
| Your draft (`make_pipeline(StandardScaler(), MLPRegressor(...))`) | 5936.57 (± 313.81) | 5 of 5 folds |
| Scaled target + early stopping (above) | 5105.50 (± 245.12) | 0 of 5 folds |

On the test set the chosen model gets **RMSE 4655.72, R² 0.8603**
(Model 1 Random Forest: RMSE 4836.78, R² 0.8492).

## Notes

- The exact fitted model is also saved as `team_project/outputs/model2_model.joblib`
  (`joblib.load(...)` gives RMSE 4655.72, R² 0.8603), if you prefer to load it instead of refitting.
- Your script already loads `X_train` / `X_test` with `.astype(float)`, which matches mine.
- The local weights `model2_ce_weights.csv`, `model2_shap_weights.csv` and
  `model2_lime_weights.csv` are already in `team_project/outputs/`, so your CE/SHAP/LIME
  aggregation will pick them up automatically.
- I checked that this model runs with `permutation_importance` and `partial_dependence`
  (quick test outside your script). I did not run your whole script, so `PartialDependenceDisplay`
  and the plots are untested: please check that they run.

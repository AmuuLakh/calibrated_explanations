# Assim's notes: CCER reproduction + Model 2 (Neural Network)

Every number below comes from a script that really ran:
`team_project/model2_mlp_xai.py`, `team_project/repro_CCER.py`, or a teammate's saved CSV
(named where used). Paper numbers are read from the **published** PDF, the version sent to the prof:
Löfström et al., *Calibrated explanations for regression*, Machine Learning (2025) 114:100,
doi 10.1007/s10994-024-06642-8 (revised 24 Aug 2024, published 21 Feb 2025, 34 pages).
Page numbers below are from that PDF.

**Warning about versions:** the arXiv preprint (2308.16245v3, 25 May 2024) has *different* Table 2 and Table 3 run times (e.g. CCER 0.400 s instead of 0.063 s, PFCER 0.614 s instead of 0.066 s), and some different stability/robustness values (e.g. PFCER 2.2e-3 / 3.4e-2 instead of 2.7e-3 / 3.5e-2). The CCER stability and robustness (0 and 2.1e-3) are the same in both versions. The Section 4.2 protocol text is the same in both versions. Always quote the published version.

Environment: Windows 11, Python 3.11.9, `calibrated_explanations` 1.1.4.dev0
(installed from the team fork at commit `be5964f2`, via `team_project/requirements.txt`),
scikit-learn 1.9.1, shap 0.51.0, lime 0.2.0.1, crepes 0.9.1, numpy 2.4.6.

---

## Section 3 – Claims & Hypothesis

**What the paper claims for regression**

1. Standard regression (FCER, CCER) gives "fast, reliable, stable, and robust explanations" (abstract, p. 1; contributions list, p. 3; Section 4.2, p. 20). The conclusion (p. 30) says "the proposed solution for standard regression is both fast, stable, and robust", and Section 5.2 (p. 29) says "All setups using Calibrated Explanations is faster than both LIME and SHAP".
2. "Reliable" means two things (Section 6, p. 30): (1) the underlying model's prediction is calibrated, and (2) there is uncertainty quantification: an interval for the prediction *and* for every feature weight.
3. Probabilistic regression (PFCER, PCCER) gives the probability that the target is below any threshold, using any ordinary regression model. The paper admits that it "does not share all the benefits seen for standard regression": it is less stable, and slower than standard regression ("Standard explanations are slightly less than twice as fast as probabilistic explanations", p. 29), though still "slightly faster than LIME" (p. 30).
4. The method is model-agnostic and gives easy-to-read conditional rules (abstract).
5. Counterfactual (alternative) rules also come with uncertainty quantification (contributions list).

**Paper protocol (Section 4.2, p. 20–21):** California Housing, RandomForestRegressor, target normalised to [0, 1], 500 calibration instances, 10 fixed test instances, 100 repetitions.
- Stability: same model, 100 runs with the iteration counter as random seed.
- Robustness: new train/calibration split and new model in each run.
- Metric: for each test instance take the "top feature" (the mode over runs of the feature with the largest |weight|), compute the variance of its weight over the runs, then average over the instances.
- Runtime: seconds per instance, explanation call only.

**What we expected**
- The paper says (Section 5.2, p. 28) that the standard-regression stability is "0 (i.e., less than 1e−31)". So we expected CCER stability ≈ 0, robustness of the same order as the paper's 2.1e-3, and a runtime similar to the paper's 0.063 s per instance (Table 2, p. 29; it depends on the hardware).
- On our insurance dataset we expected the neural network to be about as accurate as the Random Forest, or slightly worse. We also expected CE, SHAP and LIME to agree on the main features (smoker, age, BMI), because these clearly drive insurance charges.

---

## Section 5.2 – Models & Predictive Performance

The data are the shared insurance splits in `team_project/data/`: 802 train / 268 calibration / 268 test rows, 8 features after one-hot encoding (`prep_dataset.py`, seed 42). Both models are trained on the train split only. The calibration split is used only by CE. The test split is used only for the final scores and the explanations (first 50 rows).

| | Model 1 (Amisha) | Model 2 (Assim) |
|---|---|---|
| Model | `RandomForestRegressor(n_estimators=200, random_state=42)` | `TransformedTargetRegressor(make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=500, early_stopping=True, random_state=42)), transformer=StandardScaler())` |
| Test RMSE | 4836.78 | **4655.72** |
| Test R² | 0.8492 | **0.8603** |

**How Model 2 was chosen:** 5-fold CV (`KFold(5, shuffle=True, random_state=42)`) on the **training set only**, with no use of the calibration or test sets:

| Candidate | CV RMSE (mean ± std) | ConvergenceWarnings |
|---|---|---|
| David's draft: `make_pipeline(StandardScaler(), MLPRegressor((128, 64), max_iter=500, random_state=42))` | 5936.57 ± 313.81 | 5 of 5 folds |
| Same network + scaled target + early stopping | **5105.50 ± 245.12** | 0 of 5 folds |

Why scaling the target helps: insurance charges are in the thousands. Without scaling, the network starts with huge errors and hits the 500-iteration limit before converging (hence the warnings). Early stopping holds out 10% of the training data to decide when to stop.

Result: on this dataset the neural network is slightly *better* than the Random Forest on the test set.

---

## Section 8 – What Was Easy & Difficult / Repo Bugs

### Easy
- Installing: `pip install -r team_project/requirements.txt` worked on Windows with Python 3.11.9.
- The CE API is short: `CalibratedExplainer(model, X_cal, y_cal, mode="regression")`, then `explain_factual(x)` or `explore_alternatives(x)`. It worked unchanged on a scikit-learn pipeline with a transformed target.

### Difficult / repo findings (all checked in the code or the changelog)

1. **The paper's scripts are no longer in the repo.** `evaluation/regression/` contains only a `README.md`: "This folder is no longer maintained. The regression study has moved to github.com/kristinebergs/calibrated-explanations-studies/…". The original scripts still exist in the git history at the v0.4.0 release commit `7fa33bf0`:
   - `evaluation/regression/Regression_Experiment_stab_rob.py` (the experiment)
   - `Regression_Analysis.ipynb` (computes the metric)
   - result pickles

   We read them with `git show 7fa33bf0:<path>`. A teammate has since copied them, together with the authors' `housing.csv` and result pickles, into `team_project/reproduction/`.

2. **Counterfactual → alternatives renaming.** CHANGELOG v0.5.0 (lines 1941–1943):
   - `CounterfactualExplanation` was renamed `AlternativeExplanation`.
   - `explore_alternatives` was added "to be used instead of `explain_counterfactual`, as the name of the later is ambiguous".

   CHANGELOG lines 1247 and 1283: `explain_counterfactual` was **removed in v0.11.0**. In our version, `hasattr(explainer, "explain_counterfactual")` is `False`, so the authors' script cannot run unchanged.

3. **`random_state` → `seed`.** v0.4.0 took `CalibratedExplainer(..., random_state=i)`. Commit `e2be4aa7` (2024-09-28, "refactor: nomenclature update") renamed it to `seed`. Today, passing `random_state=` raises `ConfigurationError: ... unknown keyword arguments: ['random_state']`. This comes from fail-fast keyword checking (CHANGELOG line 875, ADR-038).

4. **A seed bug in v0.4.0.** `core.py` in v0.4.0 has `np.random.seed = self.random_state` (line 993). This *assigns* an int to `np.random.seed` instead of calling it, so the global NumPy seed was never set. The authors' robustness loop has the same mistake (`np.random.seed = i`). It was fixed in v0.5.0 (CHANGELOG line 1986: "Fixed incorrect use of `np.random.seed`"). The paper (p. 20–21) says the seed is used "to initialize the numpy.random.seed() and by the discretizers". Because of the bug, only the discretizer part was really seeded in v0.4.0.

5. **Since commit `a505818f` (2025-08-20) the explainer no longer touches the global NumPy random state.** It replaced `np.random.seed(self.seed)` with a private `np.random.default_rng(self.seed)`. Today all of CE's randomness comes from the explainer's own `seed` argument (default 42, `core/calibrated_explainer.py` line 396):
   - CPS fit (`calibration/interval_regressor.py` lines 85/88)
   - calibration-set split for probabilistic regression (`interval_regressor.py` line 382)
   - discretizer (`core/explain/orchestrator.py` line 453)

   So calling `np.random.seed(run)` before creating the explainer has no effect on CE.

6. **Paper text and authors' code disagree on the robustness seed.** The paper (p. 21) says that for robustness "the random seed was set to 42 in all experiments". The authors' script uses `random_state=i` in the robustness loop. For CCER it makes no difference (see 7), but we report both variants.

7. **Why David's PFCER stability is ~1.8e-32 instead of 2.7e-3, and what CCER shows.** Proven by small test scripts (run locally, not committed), on a fixed Random Forest and the fixed calibration set:
   - **PFCER:** with the same explainer seed, repeated calls give *exactly* identical weights (max difference 0). With `seed=0..3` the weights change by up to 0.16. `repro_PFCER.py` only calls `np.random.seed(run)` and never passes `seed=run`, so the explainer seed stays 42 in all 100 runs. The 100 explanations are identical, and 1.8e-32 is just floating-point rounding of a variance of identical numbers. **Cause proven** (by experiment + code line 382 above). The paper varied the seed in each run (Section 4.2) and got a non-zero 2.7e-3 (Table 2, p. 29).
   - **CCER (and FCER):** with a single-threaded model (`n_jobs=1`), the weights are *exactly identical* for every seed (max difference 0 for `seed=0..3`). CCER does not use the seed at all here, so its true stability is 0. This **matches the paper**, which reports 0 ("less than 1e−31", p. 28).
   - **A side effect we found:** with `RandomForestRegressor(n_jobs=-1)`, `model.predict` is **not bit-for-bit repeatable** (we checked: two calls on the same data give arrays that are not equal). The parallel sum over trees changes rounding at about 1e-16, and this can flip which bin or rule a value falls into. In CCER this created weight differences of up to 2.6e-2 between identical runs, and a "stability" of about 1.5e-7 instead of 0. The authors' script used the default `n_jobs` (single-threaded), so our main CCER row predicts with `n_jobs=1`.

8. **Two versions of the paper with different tables.** The arXiv preprint (v3) and the published Springer version give different Table 2/3 values (see the warning at the top). At first we read the arXiv version by mistake and wrongly thought David's PFCER paper row was a typo. Checked against the published PDF (Table 2, p. 29), David's row (2.7e-3 / 3.5e-2 / 0.066) **is correct**. Lesson: everyone must cite the published version.

9. **Dataset difference.** The authors read `data/reg/housing.csv` (the Kaggle version, with the categorical `ocean_proximity` column, 9 features). We and David use `sklearn.datasets.fetch_california_housing` (8 numeric features). This can change the exact numbers.

10. **Minor:** `team_project/requirements.txt` is saved in UTF-16 (pip still reads it). When CE is given a pandas pipeline, scikit-learn prints `UserWarning: X does not have valid feature names` (harmless: the scores were unaffected; the warning means some calls inside CE pass plain NumPy arrays to the pipeline).

---

## Results

### CCER reproduction (`repro_CCER.py`, California Housing, y in [0, 1])

We use `explore_alternatives(x)` with **no threshold** (a threshold would make it PCCER).

**Weights used for the metric.** Alternatives have a variable number of rules: 8 to 16 rules per instance in Part A, and up to two rules per feature ("lower" and "higher").
- `explanation.feature_weights["predict"]` still gives **one value per feature**: the prediction minus the mean prediction over that feature's alternative bins. We checked this: e.g. −(0.0188 + 0.1279)/2 = −0.0733.
- This is the same quantity the authors stored for `explain_counterfactual` in v0.4.0 (`core.py` line 629, `np.mean(average_predict[uncovered])`), and the metric code is the same as their `Regression_Analysis.ipynb`.
- So the paper's definition is used **without adaptation**.

**Part A – 3 seeds, 50 test instances, 500 calibration** (`ccer_results.csv`)

| seed | runtime / instance (s) | mean abs weight | rules / instance (min–max) | 90% interval coverage |
|---|---|---|---|---|
| 0 | 0.0416 | 0.0554 | 11.30 (9–14) | 0.92 |
| 1 | 0.0681 | 0.0505 | 13.88 (11–16) | 0.90 |
| 2 | 0.0685 | 0.0502 | 13.84 (8–16) | 0.92 |

The calibrated 90% intervals covered 90–92% of the true test values, which is what calibration promises.

**Part B – Table 2 protocol, 100 runs, 10 test, 500 calibration** (`ccer_table2_reproduction.csv`)

| | Stability | Robustness | Runtime (s / instance) |
|---|---|---|---|
| Paper Table 2, CCER (published, p. 29) | 0 | 2.1e-3 | 0.063 |
| Ours, authors' setup (RF predicts with `n_jobs=1`, explainer `seed=run`) | 7.6e-33 (weights identical in all 100 runs) | 3.71e-3 | 0.0900 |
| Ours, David-style (RF `n_jobs=-1`, `np.random.seed(run)` only) | 1.40e-7 | 3.73e-3 | 0.0984 |

- **Stability: reproduced.** In the authors' setup, all 100 runs gave exactly the same weights (largest difference 0). The 7.6e-33 is only rounding in `np.var`, which is below the paper's "0 = less than 1e−31". The David-style value (1.3e-7) comes only from the non-repeatable parallel Random Forest predictions (Section 8, point 7), not from CE.
- **Robustness: same order of magnitude, but about 1.8× higher** than the paper (3.7e-3 vs 2.1e-3). This is a documented mismatch. Possible reasons (hypotheses, not proven):
  - a different dataset version (sklearn's 8 numeric features vs the authors' `housing.csv` with `ocean_proximity`)
  - about two years of library changes since v0.4.0 (Aug 2024 → our 1.1.4.dev0); the discretizer and CPS code were refactored
  - different train/calibration draws
- **Runtime: same order as the paper, a bit slower** (0.090 vs 0.063 s per instance in the run saved in the CSV, about 1.4×). Runtime is very sensitive to the machine and its load: on the same laptop, an earlier full 100-run gave 0.072 s per instance and the 10-run trial gave 0.169 s. So we can say "same order of magnitude (hundredths of a second per instance)", not an exact match.
- The full 100-run Part B took 839.0 s (14 min) in the saved run (495.5 s in an earlier run on the same laptop).

### Model 2 (insurance data, first 50 test rows)

Runtimes (`model2_summary.csv`, final run): CE 0.38 s, SHAP 24.62 s, LIME 2.95 s for 50 rows. The first run of the same script gave CE 1.07 s, SHAP 25.21 s, LIME 3.00 s, so small timings vary between runs.
- CE time includes building the explainer, as in Model 1.
- SHAP is `PermutationExplainer` (model-agnostic, 100 background rows from `X_train`, seed 42), because TreeExplainer doesn't work on neural networks. It is **not comparable** with Model 1's TreeSHAP (1.03 s), which uses the tree structure.

The fitted model is saved as `outputs/model2_model.joblib` (for the evaluation script); reloaded, it gives the same RMSE 4655.72 and R² 0.8603.

Global importance = mean |weight| over the 50 rows:

| Feature | CE | SHAP | LIME |
|---|---|---|---|
| smoker_yes | 24902.3 | 8144.7 | 23296.7 |
| age | 6074.0 | 2838.4 | 3766.6 |
| bmi | 4928.4 | 2198.6 | 2714.1 |
| children | 2168.7 | 713.8 | 1026.0 |
| region_southwest | 2225.3 | 322.8 | 1040.9 |
| region_southeast | 1747.7 | 552.9 | 1093.2 |
| region_northwest | 1649.4 | 233.4 | 166.9 |
| sex_male | 1522.6 | 254.5 | 267.9 |

- **Agreement:** all three methods rank smoker > age > BMI. Spearman rank agreement over the 8 features: CE–SHAP 0.905, CE–LIME 0.905, SHAP–LIME 0.929. They differ only on the small features (children, sex, regions).
- **Same features as Model 1?** Yes. Model 1 has the same top 3 for all three methods. CE on Model 1 vs CE on Model 2: Spearman 0.857.
- **Size of the numbers:** CE and LIME values are on a different scale from SHAP. CE's weight compares the prediction with predictions when the feature takes *other* values. SHAP measures the contribution against the average prediction. So compare **rankings**, not raw sizes.

---

## Oral prep – 10 likely questions

1. **Factual vs counterfactual explanation?**
   - A factual explanation says why the model predicted *this* value, using the instance's actual feature values (e.g. "smoker = yes adds +X to the charge").
   - A counterfactual (in the library: *alternative*) explanation shows what the prediction *would be* if a feature took a different value (e.g. "if bmi < 30, the predicted charge would be Y, interval [a, b]").
   - In CCER, one feature can give several such rules (one "lower" and one "higher").

2. **What does calibration do here?**
   - CE fits a Conformal Predictive System (CPS) on the calibration residuals y − ŷ.
   - The median of the resulting distribution is the calibrated prediction (it corrects systematic bias of the model).
   - The 5th–95th percentiles give a 90% interval (low/high) for the prediction and for each feature rule.

3. **Why do we need a separate calibration set?**
   - The model's errors on its own training data are too optimistic.
   - Conformal methods need *fresh* data the model hasn't seen, so the interval coverage holds.
   - That's why we split 60/20/20 into train/cal/test and never train or tune on cal or test.

4. **SHAP vs LIME vs CE?**
   - SHAP: Shapley values from game theory; the contributions add up to prediction − average prediction.
   - LIME: fits a simple linear model on random perturbations around the instance.
   - CE: discretizes features into bins, asks the calibrated model for predictions when the feature value changes, and gives a weight *with an uncertainty interval*. LIME and SHAP don't give that uncertainty.

5. **What is the difference between stability and robustness?**
   - Stability: same model and data, only the random seed changes. Do we get the same explanation?
   - Robustness: a new model on a new train/calibration split each run. How much does the explanation move?
   - The paper measures both as the variance of the top feature's weight.

6. **Did CCER reproduce?**
   - Stability: yes, exactly 0, as in the paper.
   - Robustness: same order (3.7e-3 vs 2.1e-3), about 1.8× higher. This is documented, with hypotheses.
   - Runtime: same order, a bit slower (0.090 vs 0.063 s per instance), and it depends on the machine (0.072–0.169 s in our own runs).

7. **Why is CCER stability exactly 0?** For standard regression, CE is deterministic given the model and calibration set: the discretizer is a decision tree on the calibration data, and the seed doesn't change the weights. The paper itself reports 0. The only non-zero values we saw came from floating-point noise in a parallel Random Forest.

8. **Why did the neural network need a scaled target?** Charges are in the thousands. Without scaling, the gradients are badly sized and training didn't converge in 500 iterations (warnings in all 5 CV folds). With target scaling + early stopping, the CV RMSE fell from 5936.57 to 5105.50.

9. **Why is SHAP so much slower on Model 2?** TreeSHAP uses the tree structure and is exact and fast. For a neural network we must use a model-agnostic SHAP (PermutationExplainer), which calls the model many times per row. So runtimes across models aren't directly comparable.

10. **What does PCCER/PFCER add, and what is the "threshold"?**
    - With `threshold=t`, CE explains the probability P(y ≤ t) instead of the value itself.
    - It splits the calibration set in two: one half for the CPS, the other for Venn-Abers calibration of the probabilities.
    - This is why it depends on the random seed and is less stable (paper: 2.7e-3 for PFCER).

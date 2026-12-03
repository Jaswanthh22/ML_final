# ClaimGuard: Vehicle Insurance Claim Fraud Detection

**CSE305 Machine Learning Fundamentals · CA4 Final Project Report**

Student: _________________  Reg. no.: ______________  Faculty: _________________

## 1. Project Title

ClaimGuard: Vehicle Insurance Claim Fraud Detection and Investigator Prioritisation.

## 2. Abstract

ClaimGuard estimates the probability that a vehicle insurance claim is fraudulent, so that investigators can review the riskiest claims first. From 15,420 real claims (6% fraud) we built a leakage-safe scikit-learn pipeline, compared six algorithms and two combined ensembles, tuned two of them, and selected a Gradient Boosting model by a rule fixed in advance. On an untouched test set it reaches ROC-AUC 0.826 and PR-AUC 0.225 (no-skill 0.060), and finds 83% of fraud by reviewing 36.5% of claims. Two further experiments shape our conclusions: calendar columns inflate random cross-validation but fail on a later year, and oversampling before splitting produces a false PR-AUC of 0.9995. The complete pipeline is saved as one file, served by FastAPI and used by a browser interface.

## 3. Problem Statement

An insurer cannot investigate every claim. Missed fraud costs money, while a needless investigation delays an honest customer. The problem is to **rank** claims so that limited investigation time is spent where fraud is most likely.

## 4. Objectives

1. Predict `FraudFound_P` (1 = fraud) as a probability: binary classification.
2. Beat no-skill and a simple rule on PR-AUC, with cross-validation, validation and test scores that agree.
3. Work on a later year than the one trained on.
4. Make every decision without using the test set.
5. Deliver a working API and interface that explains each score.

## 5. Domain and Real-World Context

Stakeholders are investigators (users), fraud managers (capacity and cost), compliance (fairness), and policyholders (affected by false alarms). The system suggests a review. It never denies a claim.

## 6. Dataset Source and Description

*Vehicle Insurance Claim Fraud Detection*, Kaggle (Shivam Bansal), `fraud_oracle.csv`: 15,420 claims from 1994–1996, 33 columns, 923 frauds (5.99%). It suits the task because it has genuine insurance fields, a real rare event and mixed data types. Limitations: old, one source, no claim amounts, many values pre-binned, and labels that include only *discovered* fraud.

## 7. Feature Description

| Group | Columns | Use |
|---|---|---|
| Numeric | Age, Deductible, DriverRating | model input |
| Accident | Fault, AccidentArea, PoliceReportFiled, WitnessPresent | model input |
| Policy | BasePolicy, AgentType, Days_Policy_Accident, Days_Policy_Claim, NumberOfCars | model input |
| History | PastNumberOfClaims, NumberOfSuppliments, AddressChange_Claim | model input |
| Vehicle and holder | Make, VehicleCategory, VehiclePrice, AgeOfVehicle, AgeOfPolicyHolder | model input |
| Calendar | Month, WeekOfMonth, DayOfWeek, MonthClaimed, WeekOfMonthClaimed | only to derive features |
| Not used | PolicyNumber, RepNumber, Year, DayOfWeekClaimed, PolicyType, Sex, MaritalStatus | section 12 |

## 8. Data Quality Analysis

A standard check reports no missing cells and no duplicates. Looking for *impossible* values shows more:

| Finding | Action |
|---|---|
| 320 rows with Age = 0, all in holder band "16 to 17"; fraud rate 9.7% | treated as missing, median-imputed |
| 1 row with claim month and day "0" | removed (15,420 → 15,419 rows) |
| PolicyType's second half always equals BasePolicy; all 4,987 "Sedan - Liability" rows are category Sport | PolicyType removed as redundant |
| Misspelt makes (Accura, Mecedes, Nisson, Porche) | kept: consistent labels |

The test set (20%) was locked away at this point, before exploration.

## 9. Exploratory Data Analysis

![Target distribution](figures/01_target_distribution.png)

**Interpretation.** 6% fraud: predicting "never fraud" is 94% accurate and useless, so PR-AUC is the main metric.

![Feature distributions](figures/02_feature_distributions.png)

**Interpretation.** Age and driver rating barely differ between classes; a deductible of 500 is more common among fraud. No single numeric field separates the classes.

![Fraud rate by category](figures/03_fraud_rate_by_category.png)

**Interpretation.** The policyholder-at-fault rate is 7.9% against about 1% for third party. All Perils is near 10%, Liability 0.8%. An address change 2–3 years earlier is near 20%, but from 223 claims.

![Relationships](figures/04_relationships.png)

**Interpretation.** Numeric correlations with fraud are within 0.03; categorical associations reach only 0.16. Many weak signals must be combined.

![Outliers](figures/05_outliers.png)

**Interpretation.** Of 434 age outliers, 256 are the Age = 0 code. The rest are real older drivers and are kept.

![Domain view](figures/06_domain_fault_policy_delay.png)

**Interpretation (domain-specific).** Policyholder at fault with All Perils has 15.5% fraud; with Liability only 0.9%. The effect of the policy *depends on* fault, an interaction that trees handle well. Same-week claims have 4.4% fraud against 7–8% for later ones.

## 10. Preprocessing

Split: train 9,868 / validation 2,467 / test 3,084, stratified, `random_state=42`. Numeric: median imputation and standard scaling. Categorical: most-frequent imputation and one-hot encoding, with categories under 10 rows pooled. Every step is inside one `Pipeline`, so each cross-validation fold learns its own medians and categories. Genuine outliers are kept, because trees are insensitive to them.

## 11. Feature Engineering

| Feature | Meaning | Fraud rate |
|---|---|---|
| ClaimLagWeeks | weeks from accident to claim | 4.4% same week; 7–8% later |
| RecentAddressChange | address changed within 3 years | 15.0% vs 5.7% |
| NoIndependentEvidence | no police report and no witness | 6.1% vs 3.4% |
| WeekendAccident | accident on Sat/Sun | 6.7% vs 5.8% |

## 12. Feature Selection

Each feature set was tested two ways on development data: random 5-fold CV, and training on 1994–95 to predict 1996.

| Feature set | Columns | Random CV PR-AUC | 1996 PR-AUC |
|---|---|---|---|
| A. All raw columns | 31 | 0.2488 | 0.1420 |
| A2. A minus Sex, MaritalStatus | 29 | 0.2502 | 0.1420 |
| B. A minus Year | 30 | 0.2254 | 0.1439 |
| C. B minus IDs, Sex/Marital, PolicyType | 26 | 0.2192 | 0.1410 |
| D. C minus calendar columns | 20 | 0.2186 | 0.1595 |
| **E. D plus engineered (final)** | 24 | 0.2183 | **0.1611** |

![Temporal check](figures/07_feature_selection_temporal.png)

**Interpretation.** Year and calendar columns help only on periods already seen. Set E beats A on 1996 by 0.019 (bootstrap 95% CI 0.008 to 0.032). Sex and marital status add nothing, so they are excluded. Engineered features do not change the score measurably (D vs E); they are kept because ClaimLagWeeks replaces five calendar columns with one meaningful quantity. We accept a lower headline score for a model that works better on future claims.

## 13. Machine Learning Models

| Model | Strength | Limitation |
|---|---|---|
| Logistic Regression | simple, readable | additive effects only |
| Decision Tree | readable interactions | unstable |
| Random Forest | low variance | class weights distort probabilities |
| Extra Trees | fast, very random | underfits weak signals |
| AdaBoost | focuses on hard cases | stumps miss interactions |
| Gradient Boosting | learns interactions, well-scaled probabilities | needs tuning |

Baselines: majority class, and the rule "policyholder at fault".

## 14. Model Comparison

Validation results at the default 0.5 threshold:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| Random Forest | 0.917 | 0.261 | 0.210 | 0.232 | 0.820 | 0.240 | 0.070 |
| Gradient Boosting | 0.943 | 1.000 | 0.047 | 0.090 | 0.827 | 0.238 | 0.050 |
| Extra Trees | 0.868 | 0.179 | 0.338 | 0.234 | 0.806 | 0.222 | 0.090 |
| Decision Tree | 0.630 | 0.133 | 0.932 | 0.232 | 0.802 | 0.180 | 0.191 |
| Logistic Regression | 0.631 | 0.129 | 0.892 | 0.225 | 0.800 | 0.164 | 0.189 |
| AdaBoost | 0.939 | 0.286 | 0.014 | 0.026 | 0.804 | 0.162 | 0.115 |
| Rule baseline | 0.336 | 0.080 | 0.953 | 0.147 | 0.625 | 0.079 | 0.664 |
| Majority baseline | 0.940 | 0.000 | 0.000 | 0.000 | 0.500 | 0.060 | 0.056 |

![Model comparison](figures/08_model_comparison.png)

**Interpretation.** Random Forest and Gradient Boosting reach three times the best baseline's PR-AUC. Gradient Boosting's low recall reflects an unsuitable threshold, not a poor model. Class weighting harms probability quality (Brier).

## 15. Cross-Validation

Stratified 5-fold on training rows:

| Model | CV PR-AUC ± SD | CV ROC-AUC | Validation PR-AUC |
|---|---|---|---|
| Random Forest (tuned) | 0.2345 ± 0.041 | 0.823 | 0.2223 |
| **Gradient Boosting (tuned)** | 0.2259 ± 0.038 | 0.820 | 0.2488 |
| Soft Voting | 0.2238 ± 0.035 | 0.821 | 0.2688 |
| Stacking | 0.2231 ± 0.036 | 0.821 | 0.2661 |
| Random Forest | 0.2175 ± 0.048 | 0.808 | 0.2399 |
| Gradient Boosting | 0.2141 ± 0.031 | 0.818 | 0.2378 |
| Extra Trees | 0.1925 ± 0.039 | 0.794 | 0.2217 |
| Decision Tree | 0.1804 ± 0.024 | 0.802 | 0.1795 |
| Logistic Regression | 0.1558 ± 0.010 | 0.801 | 0.1642 |
| AdaBoost | 0.1525 ± 0.009 | 0.797 | 0.1618 |

Each fold has only about 118 frauds, so differences under about 0.02 are noise.

![Learning curve](figures/09_learning_curve.png)

**Interpretation.** Validation score is flat from about 4,700 claims: more rows of the same kind would probably not help; better information would.

**Leakage demonstration.** Random Forest, oversampled *before* splitting: PR-AUC **0.9995**. Oversampled *after* splitting: **0.2195**. Copies of validation frauds in the training data explain the difference, and may explain some very high scores published for this dataset.

## 16. Hyperparameter Tuning

`RandomizedSearchCV`, 5-fold, PR-AUC, training rows only.

| Model | Trials | Best parameters | CV before → after | Validation before → after |
|---|---|---|---|---|
| Gradient Boosting | 30 | 334 trees, depth 4, learning rate 0.032, min leaf 30, subsample 0.70, max features 0.80 | 0.214 → 0.226 | 0.238 → 0.249 |
| Random Forest | 25 | 232 trees, depth 6, min leaf 2, max features 0.47, balanced subsample | 0.218 → 0.235 | 0.240 → 0.222 |

Gains are small. On the test set (for the record, after selection) tuned Gradient Boosting scored 0.225 against 0.229 untuned, so tuning gave **no measurable test improvement**. The learning curve already indicated that the data is the limit.

## 17. Ensemble Learning

Bagging (Random Forest, Extra Trees), boosting (AdaBoost, Gradient Boosting), soft voting and stacking were compared (section 15). Voting and stacking had the best validation score but not the best CV score. With 148 validation frauds, we conclude that combining gives at most a small benefit.

## 18. Model Diversity

![Diversity](figures/10_model_diversity.png)

**Interpretation.** Members differ by algorithm, sampling and feature subsets. Overall rankings correlate at 0.83–0.93, but the 148 claims each flags differ by 45–76%. Individually they catch 27–36 frauds; together 60; only 7 are common to all. They do make different errors, but also different false alarms, which limits the ensemble gain.

## 19. Explainability and Feature Importance

![Importance](figures/12_feature_importance.png)

**Interpretation.** Policy type and fault dominate, then address change, deductible, age and claim delay. Permutation importance is preferred, because impurity importance favours columns with many values.

![SHAP](figures/13_shap_summary.png)

**Interpretation.** Liability cover and third-party fault push scores down; young age, All Perils and a deductible above 400 push up.

![SHAP for one claim](figures/14_shap_single_claim.png)

**Interpretation.** For this claim, deductible and recent address change move the score from the average to p = 0.76; it was fraud. Importance is association, **not cause**.

## 20. Error Analysis

![Threshold](figures/15_threshold_and_calibration.png)

**Interpretation.** Assuming one missed fraud costs 10 reviews, out-of-fold cost is lowest at 0.07 (theory 1/11 = 0.091), and flat around it. Probabilities are well calibrated except slight over-confidence at the top. Ratio 5:1 would review 9% of claims at 33% recall: a business choice.

![Error analysis](figures/18_error_analysis.png)

**Interpretation.** False positives share the caught-fraud profile (99% policyholder at fault, 45% All Perils): honest people in risky groups. All five Liability frauds in the test set are missed because no Liability claim is ever flagged: a blind spot. Consequence: keep the threshold low, audit some unflagged Liability claims at random, never automate denial.

**Fairness.** Women and men are flagged at similar rates (34% vs 37%). Honest rural claimants are flagged more than urban ones (45% vs 32%). Under-26 recall is 0.67, from only 12 frauds.

## 21. Final Model Selection

![Selection](figures/11_model_selection.png)

**Rule:** among models within one standard error of the best CV score (cut-off 0.2161), choose the simplest. **Selected: tuned Gradient Boosting.** It is one model with calibrated probabilities (Brier 0.050 vs 0.173 for tuned Random Forest) and the best 1996 PR-AUC of the four models checked (0.167, 0.163, 0.161, 0.158), though its hyperparameters were tuned on rows that include 1996. Tuned Random Forest scored higher on test (0.247 vs 0.225), within the confidence interval. We did not switch, because choosing by test score would invalidate the test.

## 22. ML Pipeline and Model Persistence

`models/model_pipeline.joblib` (v2.0.0, 624 KB) holds FeatureBuilder → imputation, scaling, one-hot → Gradient Boosting. Reloading reproduces all 3,084 test predictions. `models/metadata.json` stores threshold, metrics and allowed values.

## 23. Backend API Architecture

FastAPI loads the artifact once at start-up and never retrains. `GET /health`, `POST /predict`, plus `GET /schema`, `GET /model-info` and `GET /claim-map` for the UI. Every field is required and validated; errors return HTTP 422. Responses include probability, threshold, reasons, warnings for combinations not seen in training, and the claim's position on the 3D claim map.

## 24. Frontend UI

HTML, CSS and JavaScript with no external libraries, so the demo also runs offline. Three pages:

- **Dashboard:** headline test results, cumulative gains, permutation importance, an interactive 3D claim map and a colour-coded confusion matrix. Every number comes from `GET /model-info`; nothing is hard-coded.
- **Score a claim:** a form built from `/schema` (so its choices always match the model), four real test claims to load, and a result panel with a probability gauge marking the threshold, the recommendation, the claim's risk relative to average, and the per-field reasons. The scored claim also appears as a star on the 3D map.
- **About:** the five pipeline steps, the model card with confidence intervals, and the limits.

![Dashboard](figures/20_ui_dashboard.png)

![Scoring a claim](figures/21_ui_score_result.png)

**3D claim map.** Each test claim is passed through the saved pipeline without the classifier, so it is represented by exactly the columns the model sees. PCA, fitted on development rows only, reduces these to 3 dimensions. The projection is saved in `models/claim_map.json` and reused by the API, so a newly scored claim is placed on the same map. In the browser the map can be rotated, zoomed and filtered by outcome.

![3D claim map](figures/19_claim_map_3d.png)

**Interpretation.** Fraud claims sit inside the cloud of legitimate claims rather than in a separate region, which is why PR-AUC is about 0.22 and accuracy is misleading. The three axes keep 27% of the input variance and are driven mostly by numeric inputs. Policy type and fault, the two most important fields, are categorical and barely appear on them, so the map shows the data, not the reason for an individual decision.

## 25. Frontend–Backend–ML Integration

![Architecture](../architecture.png)

Verified in a real browser with four real test claims: caught fraud (27.0%, review), normal claim (0.7%, pass), false alarm (12.8%, review), missed fraud (5.9%, pass). An invalid age and an unreachable API both show clear messages. 22 automated tests pass, including checks that the 3D map's outcome counts equal the reported confusion matrix.

## 26. Deployment

Local: `bash run_app.sh`, then http://localhost:8000. Container: `docker compose up --build`. Hosted: `render.yaml` describes one Render web service. The deployable package was checked without Docker: exactly the files the Dockerfile copies, installed into a clean Python 3.14 environment from `backend/requirements.txt` only. `/health`, `/predict` (27.0% for the caught-fraud claim), `/claim-map`, the web page and a 422 for invalid input all worked. Steps to put it online are in the README (Render, free tier).

## 27. Results and Interpretation

| Test metric | Value | 95% CI |
|---|---|---|
| PR-AUC | 0.225 | 0.180–0.285 |
| ROC-AUC | 0.826 | 0.804–0.847 |
| Recall | 0.832 | 0.777–0.886 |
| Precision | 0.137 | 0.118–0.156 |
| F1 | 0.235 | 0.207–0.264 |
| Accuracy | 0.675 | 0.660–0.691 |

![Final evaluation](figures/16_final_evaluation.png)

**Interpretation.** 154 of 185 frauds are caught (31 missed) with 972 false alarms. About 1 in 7 reviews finds fraud against 1 in 17 at random. Accuracy is below the 94% of doing nothing: the intended trade for recall. CV 0.226, out-of-fold 0.229 and test 0.225 agree.

![Gains](figures/17_cumulative_gains.png)

**Interpretation.** Reviewing the riskiest 10% finds 33% of fraud, and 20% finds 56%. A score of 27% means that roughly 27 in 100 similar claims were labelled fraud: a reason to look, not proof.

## 28. Limitations

Data from 1994–96, and performance falls on a later year; labels only include discovered fraud; 86% of flags are legitimate; Liability blind spot and rural gap; assumed cost ratio; 185 test frauds give wide intervals. An earlier draft scored models on this same test split. No current choice used those scores, but the split is not completely fresh.

## 29. Future Improvements

Recent data with rolling time validation; claim amounts, adjuster text and network features; measured costs; random audits for unbiased labels; rural-gap investigation. Before production: authentication, encryption, audit logs, retention rules, drift monitoring, model approval and an appeal route.

## 30. Conclusion

ClaimGuard goes from a real problem to a tested application. Its ranking is useful, its limits are measured, and its scores are trustworthy: a reliable 0.22 is worth more than an unreliable 0.99.

## 31. References

1. Shivam Bansal, *Vehicle Insurance Claim Fraud Detection*, Kaggle, `fraud_oracle.csv`.
2. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *JMLR* 12, 2011.
3. Friedman, "Greedy Function Approximation: A Gradient Boosting Machine", *Annals of Statistics* 29(5), 2001.
4. Breiman, "Random Forests", *Machine Learning* 45, 2001.
5. Lundberg and Lee, "A Unified Approach to Interpreting Model Predictions", NeurIPS 2017.
6. Saito and Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot…", *PLOS ONE* 10(3), 2015.
7. Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed., 2009 (one-standard-error rule).
8. FastAPI documentation.

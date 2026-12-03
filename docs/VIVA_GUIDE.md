# Viva guide: how to explain ClaimGuard

Read this with the notebook open. Say things in your own words; the examiner is marking *understanding*.

## The 60-second pitch

> "My project ranks vehicle insurance claims by fraud risk so investigators know which to check first. Only 6% of claims are fraud, so accuracy is misleading and I used PR-AUC. I compared six algorithms and two combined ensembles and picked tuned Gradient Boosting using a rule I fixed beforehand. On unseen test data it finds 83% of fraud by reviewing 37% of claims. My most interesting finding was that calendar columns made cross-validation look better but made predictions on a later year worse, so I removed them. The model is saved as one pipeline, served by FastAPI, and used by a web page."

## Numbers to memorise

| What | Value |
|---|---|
| Claims / frauds | 15,420 / 923 (6%) |
| Train / validation / test | 64 / 16 / 20% |
| Test ROC-AUC / PR-AUC | 0.826 / 0.225 (no-skill 0.06) |
| Threshold | 0.07 |
| Caught / missed / false alarms | 154 / 31 / 972 |
| Recall / precision | 83% / 14% |
| Random CV vs 1996, all columns | 0.249 vs 0.142 |
| Random CV vs 1996, my columns | 0.218 vs 0.161 |
| Oversampling mistake | 0.9995 fake vs 0.22 real |

## 5-minute demo

1. Before the viva: `bash run_app.sh`, open http://localhost:8000.
2. **Dashboard.** "This is measured on test data. Reviewing the top 20% finds 56% of fraud."
3. **Score a claim → Fraud the model caught** (27%). Point at the reasons.
4. **Fraud the model missed** (5.9%). "I show this on purpose: it is just under the threshold."
5. Change a field (Fault → Third Party), score again: the number changes, so it is live.
6. Set Age to 5: validation error. Open `/docs` to show the API.
7. Notebook sections 11 (temporal) and 17b (leakage).

## Follow one claim through the system

1. The browser sends 25 fields as JSON to `POST /predict`.
2. Pydantic (`backend/main.py`) checks types, ranges and allowed categories. Bad input → 422.
3. `FeatureBuilder` (`ml_pipeline.py`) makes the 4 derived features, turns Age 0 into missing.
4. Median-impute and scale numbers; one-hot encode categories → 87 columns on training data.
5. 334 small trees (depth 4) each add a little to a log-odds score; a sigmoid makes it a probability.
6. Probability ≥ 0.07 → "Review recommended".
7. For the reasons, the API swaps one answer at a time for a typical one and measures the change.

## Concepts in plain words

- **Pipeline:** preprocessing and model glued together, so training and the app behave identically.
- **Data leakage:** training sees information it would not have in real life. Gives fake good scores.
- **Cross-validation:** split training data in 5; train on 4, test on 1, rotate, average. *Stratified* keeps 6% fraud in each.
- **Precision:** of claims I flag, how many are fraud? **Recall:** of all fraud, how much do I flag? **F1:** their harmonic mean.
- **ROC-AUC:** chance that a random fraud scores above a random honest claim.
- **PR-AUC:** average precision over all recall levels. Ignores the huge number of true negatives, so it suits rare events.
- **Brier score:** mean squared error of probabilities. Lower is better.
- **Calibrated:** when it says 20%, about 20% really are fraud.
- **Bagging** (Random Forest): many trees on random samples, averaged → less *variance*.
- **Boosting:** trees built one after another, each fixing the previous errors → less *bias*. AdaBoost re-weights hard examples; Gradient Boosting fits the gradient of the loss.
- **Voting:** average the models' probabilities. **Stacking:** a second model learns how to combine them, using out-of-fold predictions.
- **Permutation importance:** shuffle one column; how much does the score drop?
- **SHAP:** shares a prediction's difference from the average fairly among features (game theory).
- **Bootstrap CI:** resample the test set 1,000 times to see how much the score could vary.

## Questions they are likely to ask

**Why is accuracy only 67%? Saying "no fraud" gives 94%.**
That 94% catches zero fraud. I chose a low threshold because missing fraud is costlier than a review. I report accuracy but do not optimise it.

**Why is PR-AUC so low?**
Compare with 0.06, random. 0.225 is 3.7 times that. Five models are within one standard error, and the learning curve is flat, so the data is the limit: no amounts, no text, no network.

**Others get 99% on Kaggle.**
One common cause is SMOTE/oversampling before the split. I reproduced it: 0.9995 wrong, 0.22 right (section 17b).

**Why remove Year and months?**
A future claim is never 1994. Predicting 1996 from 1994–95, all columns score 0.142 and my set 0.161; the confidence interval of the gain excludes zero.

**Did your engineered features help?**
Not measurably overall (0.2186 vs 0.2183). I kept them because ClaimLagWeeks replaces five calendar columns and ranks high in importance. I report that honestly.

**Why Gradient Boosting when tuned Random Forest has a better CV and test score?**
0.235 vs 0.226 in CV is within one standard error, so it is noise. GB has calibrated probabilities (Brier 0.050 vs 0.173) and the best 1996 score. I saw the test score only after choosing; switching then would be using test data for selection.

**Did tuning help?**
Slightly in CV (0.214 → 0.226), not on test (0.229 → 0.225). More tries cannot add information that is not in the data.

**Why threshold 0.07?**
I assumed one missed fraud = 10 reviews, and minimised cost on out-of-fold predictions. Theory for calibrated scores gives 1/(1+10) = 0.09. The curve is flat nearby. 10:1 is an assumption a real insurer would replace.

**Why out-of-fold predictions?**
Each claim is scored by a model that did not train on it, so the threshold is not over-optimistic, and I use all 738 development frauds rather than 148.

**How do you know there is no leakage?**
Test locked before EDA; preprocessing inside the pipeline; tuning and selection by CV on training; CV 0.226, OOF 0.229 and test 0.225 agree; the saved model reproduces the reported score in an automated test.

**How did you handle imbalance?**
Stratified splits, PR-AUC, class weights in some models, and threshold choice. I did not use SMOTE in the final model: it invents points between one-hot categories and distorts probabilities.

**Why scale if trees do not need it?**
Logistic Regression does. Sharing one preprocessor makes the comparison fair and costs nothing for trees.

**Why one-hot and not label encoding?**
Label encoding invents an order (Honda < Toyota). One-hot does not.

**Missing values? The data has none.**
320 rows have Age 0, all in one age band: hidden missing values.

**Are ensemble members diverse?**
Their flagged claims differ by 45–76%; together they catch 60 frauds, alone 27–36. But they bring different false alarms too, so voting gains little.

**Does Fault *cause* fraud?**
No. It is association. Fraud can only be staged easily when you control the accident, which might explain it, but the model cannot prove that.

**Is it fair?**
Sex and marital status are excluded and removing them cost nothing. Flag rates by sex are similar (34% vs 37%). Rural honest claimants are flagged more (45% vs 32%): a real gap I report.

**Biggest weakness?**
It never flags Liability claims, so Liability fraud is missed. And it is 1990s data.

**Why FastAPI? Why not retrain per request?**
Automatic validation and docs. Retraining would be slow and would change the model unpredictably.

**Why not XGBoost?**
The brief needs two boosting methods; AdaBoost and Gradient Boosting cover it without another dependency. With a data ceiling I would not expect a large gain, but I did not test it.

**Is the test set completely fresh?**
Almost: an earlier draft scored models on this split. No current decision used those scores, and I state it under limitations.

**How did you get help?**
Answer truthfully about tools and people you used, and follow your course's policy on AI assistance.

## If you get stuck

Say what you know, then open the notebook section. "Let me show you the evidence" is a good answer.

## Practise before the viva

1. Draw the architecture from memory.
2. Work out precision and recall by hand: 154/(154+972) and 154/(154+31).
3. Explain `FeatureBuilder.transform` line by line.
4. Explain the one-standard-error rule with the selection chart.
5. Give three limitations without looking.

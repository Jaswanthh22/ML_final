"""Shared feature, preprocessing and model definitions for ClaimGuard.

The notebook (training), the API (inference) and the tests all import from this
one file, so a claim is transformed in exactly the same way everywhere.  That
is how the project avoids training/serving skew.

Raw claim -> FeatureBuilder -> ColumnTransformer -> classifier
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "fraud_oracle.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"
TARGET = "FraudFound_P"
RANDOM_STATE = 42

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WEEKS_PER_MONTH = 52 / 12

# --- Raw columns the pipeline receives -------------------------------------
RAW_NUMERIC = ["Age", "Deductible", "DriverRating"]
RAW_CATEGORICAL = [
    "Make", "AccidentArea", "Fault", "VehicleCategory", "VehiclePrice",
    "BasePolicy", "AgeOfVehicle", "AgeOfPolicyHolder", "Days_Policy_Accident",
    "Days_Policy_Claim", "PastNumberOfClaims", "PoliceReportFiled",
    "WitnessPresent", "AgentType", "NumberOfSuppliments",
    "AddressChange_Claim", "NumberOfCars",
]
# Used only to derive features; never given to the model directly.
RAW_CALENDAR = ["Month", "WeekOfMonth", "DayOfWeek", "MonthClaimed", "WeekOfMonthClaimed"]
RAW_FEATURES = RAW_NUMERIC + RAW_CATEGORICAL + RAW_CALENDAR

# --- Derived columns -------------------------------------------------------
DERIVED_FEATURES = ["ClaimLagWeeks", "WeekendAccident", "RecentAddressChange", "NoIndependentEvidence"]
MODEL_NUMERIC = RAW_NUMERIC + DERIVED_FEATURES
MODEL_CATEGORICAL = RAW_CATEGORICAL

# Why each source column is not a direct model input (shown in the notebook).
REMOVED_FEATURES = {
    "PolicyNumber": "Unique row identifier; carries no reusable information.",
    "RepNumber": "Arbitrary employee ID, not a quantity.",
    "Year": "Cannot generalise: future claims are never 1994-1996.",
    "Month / WeekOfMonth / DayOfWeek": "Memorises past periods; hurts 1996 prediction. Kept only to derive features.",
    "MonthClaimed / WeekOfMonthClaimed": "Same reason. Kept only to derive ClaimLagWeeks.",
    "DayOfWeekClaimed": "Same reason; also contains one invalid '0'.",
    "PolicyType": "Near-duplicate of VehicleCategory + BasePolicy.",
    "Sex / MaritalStatus": "Sensitive attributes with no measurable predictive benefit.",
}


def load_raw(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Read the source CSV and fail loudly if its schema is not as expected."""
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = sorted(set(RAW_FEATURES + [TARGET]) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    if not set(frame[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"{TARGET} must contain only 0 and 1")
    return frame


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates and the single row with an invalid '0' claim date."""
    out = frame.drop_duplicates()
    return out[out["MonthClaimed"].isin(MONTHS)].reset_index(drop=True)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Turn raw claim columns into model columns.

    Stateless: it learns nothing from the data, so it cannot leak.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "FeatureBuilder":
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[RAW_NUMERIC + RAW_CATEGORICAL].copy()

        # Age 0 is a hidden missing value (all 320 such rows), imputed later.
        out["Age"] = out["Age"].astype(float).where(out["Age"] >= 16)

        # Weeks between accident and claim.  The modulo handles a claim filed
        # in January for a December accident.
        month_no = {m: i for i, m in enumerate(MONTHS)}
        accident = X["Month"].map(month_no) * WEEKS_PER_MONTH + X["WeekOfMonth"]
        claimed = X["MonthClaimed"].map(month_no) * WEEKS_PER_MONTH + X["WeekOfMonthClaimed"]
        lag = ((claimed - accident) % 52).astype(float)
        # A few same-week claims wrap to ~51 because week 5 of one month
        # overlaps week 1 of the next; those are really zero-week lags.
        out["ClaimLagWeeks"] = lag.where(lag <= 48, 0.0)

        out["WeekendAccident"] = X["DayOfWeek"].isin(["Saturday", "Sunday"]).astype(float)
        out["RecentAddressChange"] = (
            X["AddressChange_Claim"].isin(["under 6 months", "1 year", "2 to 3 years"]).astype(float)
        )
        out["NoIndependentEvidence"] = (
            (X["PoliceReportFiled"] == "No") & (X["WitnessPresent"] == "No")
        ).astype(float)
        return out


def make_preprocessor(numeric=None, categorical=None) -> ColumnTransformer:
    numeric = MODEL_NUMERIC if numeric is None else numeric
    categorical = MODEL_CATEGORICAL if categorical is None else categorical
    return ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            # Categories seen fewer than 10 times share one column, so the
            # model cannot memorise a handful of claims.
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False)),
        ]), categorical),
    ])


def build_pipeline(model) -> Pipeline:
    """Complete raw-claim-to-probability pipeline."""
    return Pipeline([
        ("features", FeatureBuilder()),
        ("preprocess", make_preprocessor()),
        ("model", model),
    ])


def base_estimators() -> dict:
    """Individual algorithms compared in the notebook."""
    rs = RANDOM_STATE
    return {
        "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=2000, random_state=rs),
        "decision_tree": DecisionTreeClassifier(class_weight="balanced", max_depth=6, min_samples_leaf=20, random_state=rs),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=4, max_features=0.3,
            class_weight="balanced_subsample", n_jobs=-1, random_state=rs),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=4, max_features=0.3,
            class_weight="balanced", n_jobs=-1, random_state=rs),
        "adaboost": AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=rs),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3, min_samples_leaf=10, random_state=rs),
    }


def combined_estimators() -> dict:
    """Ensembles that combine different algorithms (no class weights in RF/LR
    here, so that members output probabilities on a comparable scale)."""
    rs = RANDOM_STATE

    def members():
        return [
            ("lr", LogisticRegression(max_iter=2000, random_state=rs)),
            ("rf", RandomForestClassifier(n_estimators=300, min_samples_leaf=4, max_features=0.3, n_jobs=-1, random_state=rs)),
            ("gb", base_estimators()["gradient_boosting"]),
        ]

    return {
        "soft_voting": VotingClassifier(members(), voting="soft"),
        "stacking": StackingClassifier(
            members(), final_estimator=LogisticRegression(max_iter=2000, random_state=rs),
            stack_method="predict_proba", cv=5),
    }


def score_claims(pipeline: Pipeline, rows: pd.DataFrame) -> np.ndarray:
    """Fraud probability for each raw claim row."""
    return pipeline.predict_proba(rows[RAW_FEATURES])[:, 1]


# Explanation groups: calendar fields only make sense when swapped together.
EXPLANATION_GROUPS = {f: [f] for f in RAW_NUMERIC + RAW_CATEGORICAL}
EXPLANATION_GROUPS["Accident and claim dates"] = list(RAW_CALENDAR)


def explain_claim(pipeline: Pipeline, claim: dict, reference: dict, top: int = 6) -> list[dict]:
    """What-if explanation: swap one answer at a time for the typical answer.

    ``effect`` is how much the fraud probability falls when only that answer is
    replaced.  Positive = this answer raised the score.  It describes the
    model; it is not a statement about cause.
    """
    groups = {g: cols for g, cols in EXPLANATION_GROUPS.items()
              if any(claim[c] != reference[c] for c in cols)}
    if not groups:
        return []
    variants = [dict(claim)] + [{**claim, **{c: reference[c] for c in cols}} for cols in groups.values()]
    probs = score_claims(pipeline, pd.DataFrame(variants))
    effects = []
    for (name, cols), prob in zip(groups.items(), probs[1:]):
        single = len(cols) == 1
        effects.append({
            "feature": name,
            "value": claim[cols[0]] if single else "as entered",
            "typical": reference[cols[0]] if single else "typical dates",
            "effect": round(float(probs[0] - prob), 4),
        })
    effects.sort(key=lambda e: abs(e["effect"]), reverse=True)
    return [e for e in effects if abs(e["effect"]) >= 0.0005][:top]

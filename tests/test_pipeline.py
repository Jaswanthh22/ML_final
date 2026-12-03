"""Feature and artifact tests."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

import ml_pipeline as mp


def one(**changes):
    claim = json.loads(mp.METADATA_PATH.read_text())["reference"]
    return pd.DataFrame([{**claim, **changes}])


def build(**changes):
    return mp.FeatureBuilder().fit(None).transform(one(**changes)).iloc[0]


def test_age_zero_becomes_missing():
    assert np.isnan(build(Age=0)["Age"])


def test_claim_lag_crosses_new_year():
    lag = build(Month="Dec", WeekOfMonth=4, MonthClaimed="Jan", WeekOfMonthClaimed=1)["ClaimLagWeeks"]
    assert 0 < lag < 3


def test_evidence_and_weekend_flags():
    assert build(PoliceReportFiled="No", WitnessPresent="No")["NoIndependentEvidence"] == 1
    assert build(PoliceReportFiled="Yes", WitnessPresent="No")["NoIndependentEvidence"] == 0
    assert build(DayOfWeek="Sunday")["WeekendAccident"] == 1


def test_sensitive_and_id_columns_are_not_inputs():
    assert not {"Sex", "MaritalStatus", "PolicyNumber", "Year", "RepNumber", mp.TARGET} & set(mp.RAW_FEATURES)


def test_cleaning_removes_only_the_invalid_row():
    raw = mp.load_raw()
    assert len(raw) - len(mp.clean(raw)) == 1


def test_saved_model_reproduces_reported_test_score():
    df = mp.clean(mp.load_raw())
    _, test = train_test_split(df, test_size=0.20, stratify=df[mp.TARGET], random_state=mp.RANDOM_STATE)
    scores = mp.score_claims(joblib.load(mp.MODEL_PATH), test)
    reported = json.loads(mp.METADATA_PATH.read_text())["metrics"]["roc_auc"]
    assert abs(roc_auc_score(test[mp.TARGET], scores) - reported) < 0.001

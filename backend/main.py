"""ClaimGuard API: loads the saved pipeline once and serves predictions.

No preprocessing is repeated here.  The .joblib file already contains feature
engineering, imputation, scaling, encoding and the classifier.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from ml_pipeline import METADATA_PATH, MODEL_PATH, RAW_CATEGORICAL, RAW_FEATURES, explain_claim, score_claims

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
log = logging.getLogger("claimguard")
CLAIM_MAP_PATH = METADATA_PATH.parent / "claim_map.json"
state: dict[str, Any] = {"pipeline": None, "metadata": {}, "claim_map": None}

Month = Literal["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
Day = Literal["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the artifact once per process; a request never retrains anything."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise RuntimeError("Model artifact not found. Run: python train_model.py")
    state["pipeline"] = joblib.load(MODEL_PATH)
    state["metadata"] = json.loads(METADATA_PATH.read_text())
    # Optional: the 3D claim map (scripts/create_claim_map.py). The API works without it.
    if CLAIM_MAP_PATH.exists():
        state["claim_map"] = json.loads(CLAIM_MAP_PATH.read_text())
    yield
    state["pipeline"] = None


app = FastAPI(title="ClaimGuard API", version="2.0.0", lifespan=lifespan,
              description="Fraud-risk scoring for vehicle insurance claims. Decision support only.")


class Claim(BaseModel):
    """One claim. Every field is required: a missing answer should be an error,
    not a silently invented default."""

    model_config = ConfigDict(extra="forbid")

    Age: int = Field(ge=16, le=100)
    Deductible: int = Field(ge=300, le=700, description="Range seen in training")
    DriverRating: int = Field(ge=1, le=4)
    Make: str
    AccidentArea: str
    Fault: str
    VehicleCategory: str
    VehiclePrice: str
    BasePolicy: str
    AgeOfVehicle: str
    AgeOfPolicyHolder: str
    Days_Policy_Accident: str
    Days_Policy_Claim: str
    PastNumberOfClaims: str
    PoliceReportFiled: str
    WitnessPresent: str
    AgentType: str
    NumberOfSuppliments: str
    AddressChange_Claim: str
    NumberOfCars: str
    Month: Month
    WeekOfMonth: int = Field(ge=1, le=5)
    DayOfWeek: Day
    MonthClaimed: Month
    WeekOfMonthClaimed: int = Field(ge=1, le=5)

    @field_validator(*RAW_CATEGORICAL)
    @classmethod
    def known_category(cls, value: str, info: ValidationInfo) -> str:
        allowed = state["metadata"].get("choices", {}).get(info.field_name)
        if allowed and value not in allowed:
            raise ValueError(f"'{value}' is not valid. Allowed: {', '.join(allowed)}")
        return value


@app.exception_handler(Exception)
async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
    log.exception("Unhandled error", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal error while scoring the claim."})


@app.get("/health")
def health() -> dict[str, Any]:
    meta = state["metadata"]
    return {"status": "ok", "model_loaded": state["pipeline"] is not None,
            "model": meta.get("model"), "version": meta.get("version"), "threshold": meta.get("threshold")}


@app.get("/schema")
def schema() -> dict[str, Any]:
    """Allowed values, typical values and example claims; the UI builds its form from this."""
    meta = state["metadata"]
    return {"choices": meta["choices"], "reference": meta["reference"], "demo_claims": meta["demo_claims"]}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    hidden = {"choices", "reference", "demo_claims", "seen_category_policy"}
    return {k: v for k, v in state["metadata"].items() if k not in hidden}


@app.get("/claim-map")
def claim_map() -> dict[str, Any]:
    """Test claims projected to 3D (PCA of the model's encoded inputs) for the 3D view."""
    if state["claim_map"] is None:
        raise HTTPException(status_code=404, detail="Claim map not built. Run: python scripts/create_claim_map.py")
    return {k: v for k, v in state["claim_map"].items() if k != "projection"}


def map_position(pipeline: Any, frame: pd.DataFrame) -> list[float] | None:
    """Place a claim on the 3D map with the saved PCA projection."""
    if state["claim_map"] is None:
        return None
    projection = state["claim_map"]["projection"]
    encoded = np.asarray(pipeline[:-1].transform(frame), dtype=float)[0]
    point = (encoded - np.asarray(projection["mean"])) @ np.asarray(projection["components"]).T
    return [round(float(v), 3) for v in point]


@app.post("/predict")
def predict(claim: Claim) -> dict[str, Any]:
    pipeline, meta = state["pipeline"], state["metadata"]
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    data = claim.model_dump()
    frame = pd.DataFrame([data])[RAW_FEATURES]
    probability = float(score_claims(pipeline, frame)[0])
    threshold = float(meta["threshold"])
    flagged = probability >= threshold

    warnings = []
    if f"{claim.VehicleCategory}|{claim.BasePolicy}" not in meta["seen_category_policy"]:
        warnings.append(f"No training claim combined {claim.VehicleCategory} with {claim.BasePolicy}; treat this score with extra caution.")
    if (claim.AgeOfPolicyHolder == "16 to 17"):
        warnings.append("In the training data the '16 to 17' band only appears where driver age is unknown.")

    return {
        "prediction": int(flagged),
        "label": "Review recommended" if flagged else "No review needed",
        "fraud_probability": round(probability, 4),
        "threshold": threshold,
        "relative_risk": round(probability / meta["fraud_rate"], 2),
        "reasons": explain_claim(pipeline, data, meta["reference"]),
        "warnings": warnings,
        "map_position": map_position(pipeline, frame),
        "model": meta["model"],
        "version": meta["version"],
        "disclaimer": "Decision support only. A person must review every flagged claim.",
    }


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="assets")

# ClaimGuard: Vehicle Insurance Claim Fraud Detection

CSE305 Machine Learning Fundamentals, CA4 final project. ClaimGuard ranks vehicle insurance claims by fraud risk so investigators know which to check first. It never denies a claim.

| Test result (3,084 unseen claims) | |
|---|---|
| Fraud found | 83% (154 of 185) by reviewing 36.5% of claims |
| PR-AUC | 0.225 (95% CI 0.180-0.285; no-skill 0.060) |
| ROC-AUC | 0.826 (95% CI 0.804-0.847) |
| Model | tuned Gradient Boosting, threshold 0.07 |

## Run

Needs Python 3.14 (the version the model was saved with).

```bash
bash run_app.sh        # http://localhost:8000  (API docs at /docs)
```

Manually: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && uvicorn backend.main:app`

Rebuild everything (about 5 minutes): `python train_model.py`
Tests: `python -m pytest`
3D claim map only: `python scripts/create_claim_map.py` (writes `models/claim_map.json` and `reports/figures/19_claim_map_3d.png`)
Report PDF: `python scripts/create_report_pdf.py` (needs Google Chrome)

## Contents

| Path | What |
|---|---|
| `notebooks/final_ml_project.ipynb` | Complete executed notebook, 33 required sections |
| `reports/project_report.pdf` | Technical report |
| `ml_pipeline.py` | Shared features, preprocessing, models |
| `models/` | Saved pipeline, metadata and 3D claim map (`claim_map.json`) |
| `backend/`, `frontend/` | FastAPI service and web page |
| `docs/architecture.md` | Architecture and deployment |
| `tests/` | API, feature and reproducibility tests |

## 3D claim map

The dashboard has an interactive 3D view of the 3,084 test claims, placed by the model's encoded inputs and compressed to 3 dimensions with PCA (fitted on development rows only). Colours match the confusion matrix: correctly passed, false alarm, fraud caught, fraud missed. Drag to rotate, scroll to zoom, click the legend to filter. After you score a claim, it appears as a blue star on the same map. The view is plain canvas JavaScript with no library, so it works offline.

## API

```bash
curl http://localhost:8000/health
curl -s http://localhost:8000/claim-map | head -c 300   # 3D map data
# Score one of the bundled example claims:
curl -s http://localhost:8000/schema | python3 -c "import json,sys; print(json.dumps(json.load(sys.stdin)['demo_claims']['False alarm']['claim']))" \
  | curl -s -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d @-
```

Every field is required. Invalid values return HTTP 422 with the reason.

## Deploy

**Docker (local):** `docker compose up --build`, then http://localhost:8000.

**Render (free hosting):**
1. Push this folder to a GitHub repository (see below).
2. On https://render.com choose **New → Blueprint** and select the repository. Render reads `render.yaml`, builds `backend/Dockerfile` and checks `/health`.
3. When the deploy is live, open the URL Render gives (`https://<name>.onrender.com`), score an example claim, and add the URL to this README and to section 26 of the report.

The image contains only `ml_pipeline.py`, `backend/`, `frontend/` and `models/`; it serves the saved pipeline and never retrains.

**GitHub:**
```bash
git remote add origin https://github.com/<your-username>/claimguard.git
git push -u origin main
```

## Reproducibility

Fixed `random_state=42`, pinned versions, no absolute paths. The test set is separated before exploration and used once. A test checks that the saved model reproduces the reported score.

Data: *Vehicle Insurance Claim Fraud Detection*, Kaggle (Shivam Bansal).

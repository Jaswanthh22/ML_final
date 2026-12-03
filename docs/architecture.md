# Architecture

![architecture](../architecture.png)

| File | Role |
|---|---|
| `ml_pipeline.py` | Features, preprocessing and model definitions, shared by training and serving |
| `notebooks/final_ml_project.ipynb` | All experiments; writes the model, metadata and figures |
| `models/model_pipeline.joblib` | Complete fitted pipeline |
| `models/metadata.json` | Threshold, metrics, allowed values, example claims |
| `backend/main.py` | `/health`, `/schema`, `/model-info`, `/predict`; also serves the web page |
| `frontend/` | Browser UI that calls the API |

## Deployment

- **Local:** `bash run_app.sh`, http://localhost:8000
- **Docker:** `docker compose up --build`
- **Render:** push the project to its own GitHub repository, then New > Blueprint, choose the repository (it reads `render.yaml`). Afterwards open `/health` and score one claim.

Docker and Render settings are provided but have not been run yet.

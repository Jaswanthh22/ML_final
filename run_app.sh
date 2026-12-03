#!/usr/bin/env bash
# Starts the API, which also serves the web page. One process, one port.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[ -d .venv ] || python3 -m venv .venv
if ! .venv/bin/python -c "import fastapi, sklearn, uvicorn" 2>/dev/null; then
  .venv/bin/pip install -q -r requirements.txt
fi
[ -f models/model_pipeline.joblib ] || .venv/bin/python train_model.py
PORT="${PORT:-8000}"
echo "ClaimGuard: http://localhost:${PORT}   (API docs: /docs)   Ctrl+C to stop"
exec .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port "$PORT"

# Python version matches the one the model was saved with.
FROM python:3.14-slim
WORKDIR /app
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY ml_pipeline.py ./
COPY backend ./backend
COPY frontend ./frontend
COPY models ./models
EXPOSE 8000
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

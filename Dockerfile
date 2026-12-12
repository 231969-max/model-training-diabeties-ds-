# Flask API: RF/LR prediction endpoints plus missingness-aware triage.
# Python and library versions match the environment that pickled the models.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt
COPY app.py triage_api.py triage_core.py triage_artifact.json ./
COPY random_forest_diabetes_model.pkl logistic_regression_diabetes_model.pkl ./
COPY templates ./templates
COPY static ./static
RUN useradd --create-home appuser
USER appuser
EXPOSE 5000
# Healthy only if the real models loaded, not app.py's hand-written fallback formula.
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=6 \
  CMD ["python", "-c", "import json,urllib.request as u; d=json.load(u.urlopen('http://127.0.0.1:5000/api/health')); raise SystemExit(d['using_fallback_models'])"]
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "app:app"]
